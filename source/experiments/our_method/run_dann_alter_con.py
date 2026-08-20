"""
run_intersite_dann_con.py
==========================
Config E — DANN-ALTER + ContrALTER combines.
CE + GRL adversarial + SupCon contrastive loss simultanement.

Loss totale: total = CE + lambda * adv_loss + alpha * con_loss

Usage:
    python run_intersite_dann_con.py \
        --source_sites NYU UM_1 USM UCLA_1 PITT YALE MAX_MUN \
        --val_site TRINITY \
        --lambda_max 0.2 --gamma 5.0 --alpha 0.5 \
        --lr 1e-4 --epochs 200 \
        --output_dir results/ablation/dann_con
"""

import argparse
import logging
import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.data as utils
from pathlib import Path
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score

from alter.models import model_factory
from alter.components import optimizers_factory, lr_scheduler_factory
from alter.utils.dann import GradientReversalLayer, SiteDiscriminator, get_lambda
from alter.utils.supcon import SupConLoss, ProjectionHead, get_alpha
from alter.training.training import set_seed
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).parent
EVAL_SEEDS   = [43, 44, 45, 46, 47]


def build_logger(path):
    path.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("dann_con")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.addHandler(logging.StreamHandler())
    logger.addHandler(logging.FileHandler(path / "run.log"))
    for h in logger.handlers:
        h.setFormatter(logging.Formatter("[%(asctime)s] %(message)s"))
    return logger


def load_abide(path):
    data = np.load(path, allow_pickle=True).item()
    return (data["timeseires"].astype(np.float32),
            data["corr"].astype(np.float32),
            data["label"].astype(np.int64),
            data["site"])


def build_source_loaders(ts, pe, lb, si, source_sites, seed, batch_size=16):
    src_mask = np.isin(si, source_sites)
    ts_s, pe_s, lb_s, si_s = ts[src_mask], pe[src_mask], lb[src_mask], si[src_mask]
    n = len(ts_s)
    val_size = max(2, int(n * 0.10))
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    for tr_idx, va_idx in sss.split(ts_s, lb_s):
        si_encoded = torch.from_numpy(
            LabelEncoder().fit_transform(si_s[tr_idx])).long()
        train_ds = utils.TensorDataset(
            torch.from_numpy(ts_s[tr_idx]),
            torch.from_numpy(pe_s[tr_idx]),
            F.one_hot(torch.from_numpy(lb_s[tr_idx]).long(), num_classes=2).float(),
            si_encoded)
    train_loader = utils.DataLoader(train_ds, batch_size=batch_size,
                                    shuffle=True, drop_last=True)
    return train_loader, len(tr_idx)


def build_site_loader(ts, pe, lb, si, site, batch_size=16):
    mask = si == site
    if mask.sum() == 0:
        return None, 0
    ds = utils.TensorDataset(
        torch.from_numpy(ts[mask]),
        torch.from_numpy(pe[mask]),
        F.one_hot(torch.from_numpy(lb[mask]).long(), num_classes=2).float())
    return utils.DataLoader(ds, batch_size=batch_size, shuffle=False), int(mask.sum())


def build_cfg(args, n_train, node_sz):
    steps_per_epoch = max(1, (n_train - 1) // 16 + 1)
    return OmegaConf.create({
        "dataset": {"name": "abide", "node_sz": node_sz,
                    "node_feature_sz": node_sz, "timeseries_sz": 200,
                    "batch_size": 16, "train_set": 0.7, "val_set": 0.1,
                    "path": args.data_path, "stratified": True, "drop_last": True},
        "model": {"name": "BrainNetworkTransformer", "sizes": [360, 100],
                  "pooling": [False, True], "pos_encoding": "rrwp",
                  "pos_embed_dim": 32, "orthogonal": True,
                  "freeze_center": True, "project_assignment": True},
        "optimizer": [{"name": "Adam", "lr": args.lr, "weight_decay": 1e-4,
                       "no_weight_decay": False, "match_rule": None,
                       "except_rule": None,
                       "lr_scheduler": {"mode": "cos", "base_lr": args.lr,
                                        "target_lr": args.lr * 0.1,
                                        "warm_up_from": 0.0, "warm_up_steps": 0,
                                        "decay_factor": 0.1,
                                        "milestones": [0.3, 0.6, 0.9],
                                        "poly_power": 2.0, "lr_decay": 0.98}}],
        "training": {"name": "Train", "epochs": args.epochs},
        "contrastive": {"alpha": args.alpha, "temperature": args.temperature,
                        "proj_dim": 128, "warmup_epochs": 0, "ramp_epochs": 5,
                        "beta": 0.0, "gamma": 0.0},
        "preprocess": {"continus": False, "name": "non_mixup"},
        "datasz": {"percentage": 1.0},
        "steps_per_epoch": steps_per_epoch,
        "total_steps": steps_per_epoch * args.epochs,
        "log_path": args.output_dir, "save_learnable_graph": False,
        "unique_id": "dann_con", "current_seed": 43,
    })


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--source_sites", nargs="+",
                   default=["NYU", "UM_1", "UCLA_1", "USM"])
    p.add_argument("--val_site",    type=str,   default="TRINITY")
    p.add_argument("--lambda_max",  type=float, default=0.2)
    p.add_argument("--gamma",       type=float, default=5.0)
    p.add_argument("--alpha",       type=float, default=0.5)
    p.add_argument("--temperature", type=float, default=0.10)
    p.add_argument("--lr",          type=float, default=1e-4)
    p.add_argument("--epochs",      type=int,   default=200)
    p.add_argument("--data_path",   default=str(PROJECT_ROOT / "abide.npy"))
    p.add_argument("--output_dir",  default=str(PROJECT_ROOT / "results/ablation/dann_con"))
    return p.parse_args()


def train_epoch(model, discriminator, proj_head, grl, loader,
                optimizer, lr_sched, loss_fn, site_loss_fn,
                supcon_fn, lambda_, alpha, step):
    model.train(); discriminator.train(); proj_head.train()
    total_loss = 0.0; total_correct = 0; total_samples = 0

    for batch in loader:
        ts   = batch[0].cuda()
        nf   = batch[1].cuda()
        lbl  = batch[2].float().cuda()
        site = batch[3].cuda()
        step += 1
        lr_sched.update(optimizer=optimizer, step=step)
        hard = (lbl[:, 1] > 0.5).long()

        pred, hG = model(ts, nf, return_embedding=True)

        # CE loss
        ce_loss = loss_fn(pred, lbl.argmax(dim=1))

        # Adversarial loss via GRL
        hG_rev    = grl(hG, lambda_)
        site_pred = discriminator(hG_rev)
        adv_loss  = site_loss_fn(site_pred, site)

        # Contrastive loss
        z       = proj_head(hG)
        con_loss = supcon_fn(z, hard)

        # Combined loss
        total = ce_loss + lambda_ * adv_loss + alpha * con_loss

        optimizer.zero_grad(); total.backward(); optimizer.step()

        total_loss += total.item() * lbl.shape[0]
        preds_h = (torch.softmax(pred, dim=1)[:, 1] > 0.5).long()
        total_correct += (preds_h == (lbl[:, 1] > 0.5).long()).sum().item()
        total_samples += lbl.shape[0]

    return step, total_loss / max(total_samples, 1), \
           100.0 * total_correct / max(total_samples, 1)


def evaluate(model, loader, loss_fn):
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            ts  = batch[0].cuda(); nf = batch[1].cuda()
            lbl = batch[2].float().cuda()
            pred = model(ts, nf)
            all_probs.append(torch.softmax(pred, dim=1)[:, 1].cpu())
            all_labels.append((lbl[:, 1] > 0.5).long().cpu())
    probs  = torch.cat(all_probs).numpy()
    labels = torch.cat(all_labels).numpy()
    try:
        auc = roc_auc_score(labels, probs)
    except Exception:
        auc = float("nan")
    from sklearn.metrics import accuracy_score
    preds = (probs > 0.5).astype(int)
    acc = accuracy_score(labels, preds)
    asd = labels == 1; td = labels == 0
    sen = accuracy_score(labels[asd], preds[asd]) if asd.sum() > 0 else float("nan")
    spe = accuracy_score(labels[td],  preds[td])  if td.sum()  > 0 else float("nan")
    return {"auc": auc, "acc": acc, "sen": sen, "spe": spe}


def main():
    args         = parse_args()
    source_sites = args.source_sites
    val_site     = args.val_site
    n_src        = len(source_sites)
    outdir       = Path(args.output_dir) / "dann_con"
    outdir.mkdir(parents=True, exist_ok=True)
    logger = build_logger(outdir)

    logger.info("Method: DANN-ALTER + ContrALTER — Config E ablation")
    logger.info(f"Source ({n_src}): {source_sites} | Val: {val_site}")
    logger.info(f"lambda_max={args.lambda_max} | gamma={args.gamma} | alpha={args.alpha}")

    ts, pe, lb, si = load_abide(args.data_path)
    node_sz = pe.shape[1]
    exclude = list(source_sites) + [val_site]
    target_sites = [s for s in np.unique(si) if s not in exclude]
    logger.info(f"Target ({len(target_sites)}): {target_sites}")

    grl          = GradientReversalLayer()
    site_loss_fn = torch.nn.CrossEntropyLoss(reduction='sum')
    all_seed_results = []

    for seed in EVAL_SEEDS:
        set_seed(seed)
        logger.info(f"\n{'='*50}\nSeed {seed}\n{'='*50}")

        train_loader, n_train = build_source_loaders(
            ts, pe, lb, si, source_sites, seed)
        val_loader, n_val = build_site_loader(ts, pe, lb, si, val_site)

        cfg   = build_cfg(args, n_train, node_sz)
        model = model_factory(cfg)
        in_dim = int(cfg.model.sizes[-1]) * 8

        discriminator = SiteDiscriminator(in_dim=in_dim, n_sites=n_src).cuda()
        proj_head     = ProjectionHead(in_dim=in_dim, proj_dim=128).cuda()
        supcon_fn     = SupConLoss(temperature=args.temperature,
                                   base_temperature=args.temperature)

        opts   = optimizers_factory(model=model, optimizer_configs=cfg.optimizer)
        scheds = lr_scheduler_factory(lr_configs=cfg.optimizer, cfg=cfg)
        opt    = opts[0]; sched = scheds[0]
        opt.add_param_group({'params': list(discriminator.parameters()),
                             'lr': args.lr, 'weight_decay': 1e-4})
        opt.add_param_group({'params': list(proj_head.parameters()),
                             'lr': 0.0, 'weight_decay': 1e-4})
        loss_fn = torch.nn.CrossEntropyLoss(reduction='sum')

        best_val_auc = -1.0; best_state = None; step = 0

        for epoch in range(args.epochs):
            lambda_ = get_lambda(epoch, args.epochs, args.gamma) * args.lambda_max
            alpha   = get_alpha(epoch, args.alpha, 0, 5)

            step, train_loss, train_acc = train_epoch(
                model, discriminator, proj_head, grl, train_loader,
                opt, sched, loss_fn, site_loss_fn, supcon_fn,
                lambda_, alpha, step)

            val_m = evaluate(model, val_loader, loss_fn)

            if not np.isnan(val_m["auc"]) and val_m["auc"] > best_val_auc:
                best_val_auc = val_m["auc"]
                best_state   = {k: v.cpu().clone()
                                for k, v in model.state_dict().items()}
                torch.save(best_state, outdir / f"best_model_seed{seed}.pth")

            logger.info(
                f"  Ep {epoch:3d}/{args.epochs} | "
                f"TrainLoss={train_loss:.3f} | TrainAcc={train_acc:.2f}% | "
                f"ValAUC({val_site})={val_m['auc']:.4f} | "
                f"lambda={lambda_:.3f} | alpha={alpha:.3f} | Best={best_val_auc:.4f}")

        model.load_state_dict({k: v.cuda() for k, v in best_state.items()})
        seed_results = []
        for site in target_sites:
            loader, n_test = build_site_loader(ts, pe, lb, si, site)
            if loader is None:
                continue
            m = evaluate(model, loader, loss_fn)
            seed_results.append({"seed": seed, "site": site, "n": n_test,
                                  "auc": m["auc"], "acc": m["acc"],
                                  "sen": m["sen"], "spe": m["spe"]})
            logger.info(f"  {site:20s} n={n_test:4d} AUC={m['auc']:.4f}")

        all_seed_results.extend(seed_results)
        import csv
        with open(outdir / f"seed{seed}_results.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["seed","site","n","auc","acc","sen","spe"])
            w.writeheader(); w.writerows(seed_results)

    aucs = [r["auc"] for r in all_seed_results if not np.isnan(r["auc"])]
    accs = [r["acc"] for r in all_seed_results if not np.isnan(r["acc"])]
    sens = [r["sen"] for r in all_seed_results if not np.isnan(r["sen"])]
    spes = [r["spe"] for r in all_seed_results if not np.isnan(r["spe"])]

    summary = (
        f"\n{'='*60}\n"
        f"  DANN-ALTER+ContrALTER — Inter-site Results (ABIDE)\n"
        f"  Source ({n_src}): {source_sites}\n"
        f"  Val: {val_site} | Target: {len(target_sites)} sites\n"
        f"  lambda_max={args.lambda_max} | gamma={args.gamma} | alpha={args.alpha}\n"
        f"{'='*60}\n\n"
        f"Metric              Mean      Std\n"
        f"-----------------------------------\n"
        f"AUC (%)           {np.mean(aucs):.4f}   {np.std(aucs):.4f}\n"
        f"ACC (%)          {np.mean(accs)*100:.4f}   {np.std(accs)*100:.4f}\n"
        f"SEN (%)           {np.mean(sens):.4f}   {np.std(sens):.4f}\n"
        f"SPE (%)           {np.mean(spes):.4f}   {np.std(spes):.4f}\n\n"
        f"LaTeX row:\n"
        f"DANN-ALTER+ContrALTER & {np.mean(aucs):.4f}$\\pm${np.std(aucs):.4f} & "
        f"{np.mean(accs)*100:.4f}$\\pm${np.std(accs)*100:.4f} & "
        f"{np.mean(sens):.4f}$\\pm${np.std(sens):.4f} & "
        f"{np.mean(spes):.4f}$\\pm${np.std(spes):.4f} \\\\\n"
        f"{'='*60}\n"
    )
    logger.info(summary)
    (outdir / "summary.txt").write_text(summary)
    import csv
    with open(outdir / "all_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["seed","site","n","auc","acc","sen","spe"])
        w.writeheader(); w.writerows(all_seed_results)
    print(summary)


if __name__ == "__main__":
    main()
