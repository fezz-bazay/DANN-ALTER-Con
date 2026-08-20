"""
run_intersite_bnt_valsite.py
=============================
BrainNetworkTransformer (BNT) baseline avec protocole inter-site honnete.
7 sites source, val_site=TRINITY, 11 sites target.

BNT = InterpretableTransformerEncoder + DEC clustering
Identique au code source/models/BNT/bnt.py de l'ancien projet.

Usage:
    python run_intersite_bnt_valsite.py \
        --source_sites NYU UM_1 USM UCLA_1 PITT YALE MAX_MUN \
        --val_site TRINITY \
        --lr 1e-4 --epochs 200 \
        --output_dir results/baselines/bnt_valsite
"""

import argparse
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as utils
from torch.nn import TransformerEncoderLayer, Parameter
from torch.nn.functional import softmax
from pathlib import Path
from typing import Optional, Tuple
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import roc_auc_score

from alter.training.training import set_seed

PROJECT_ROOT = Path(__file__).parent
EVAL_SEEDS   = [43, 44, 45, 46, 47]
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── BNT Components ────────────────────────────────────────────────────────────

class InterpretableTransformerEncoder(TransformerEncoderLayer):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 batch_first=False):
        super().__init__(d_model, nhead, dim_feedforward, dropout,
                         batch_first=batch_first)
        self.attention_weights: Optional[torch.Tensor] = None

    def _sa_block(self, x, attn_mask, key_padding_mask, is_causal=False):
        x, weights = self.self_attn(x, x, x,
                                    attn_mask=attn_mask,
                                    key_padding_mask=key_padding_mask,
                                    need_weights=True)
        self.attention_weights = weights
        return self.dropout1(x)

    def get_attention_weights(self):
        return self.attention_weights


class ClusterAssignment(nn.Module):
    def __init__(self, cluster_number, embedding_dimension, alpha=1.0,
                 cluster_centers=None, orthogonal=True,
                 freeze_center=True, project_assignment=True):
        super().__init__()
        self.embedding_dimension = embedding_dimension
        self.cluster_number      = cluster_number
        self.alpha               = alpha
        self.project_assignment  = project_assignment

        if cluster_centers is None:
            initial = torch.zeros(cluster_number, embedding_dimension)
            nn.init.xavier_uniform_(initial)
        else:
            initial = cluster_centers

        if orthogonal:
            orth = torch.zeros_like(initial)
            orth[0] = initial[0]
            for i in range(1, cluster_number):
                proj = sum(
                    (torch.dot(initial[j], initial[i]) /
                     torch.dot(initial[j], initial[j])) * initial[j]
                    for j in range(i))
                initial[i] -= proj
                orth[i] = initial[i] / torch.norm(initial[i], p=2)
            initial = orth

        self.cluster_centers = Parameter(initial,
                                         requires_grad=(not freeze_center))

    def forward(self, batch):
        if self.project_assignment:
            assignment = batch @ self.cluster_centers.T
            assignment = torch.pow(assignment, 2)
            norm = torch.norm(self.cluster_centers, p=2, dim=-1)
            return softmax(assignment / norm, dim=-1)
        else:
            norm_sq = torch.sum(
                (batch.unsqueeze(1) - self.cluster_centers) ** 2, 2)
            numerator = (1.0 / (1.0 + norm_sq / self.alpha)) ** (
                (self.alpha + 1) / 2)
            return numerator / torch.sum(numerator, dim=1, keepdim=True)

    def get_cluster_centers(self):
        return self.cluster_centers


class DEC(nn.Module):
    def __init__(self, cluster_number, hidden_dimension, encoder,
                 alpha=1.0, orthogonal=True,
                 freeze_center=True, project_assignment=True):
        super().__init__()
        self.encoder        = encoder
        self.hidden_dimension = hidden_dimension
        self.cluster_number = cluster_number
        self.alpha          = alpha
        self.assignment     = ClusterAssignment(
            cluster_number, hidden_dimension, alpha,
            orthogonal=orthogonal, freeze_center=freeze_center,
            project_assignment=project_assignment)
        self.loss_fn = nn.KLDivLoss(size_average=False)

    def forward(self, batch) -> Tuple[torch.Tensor, torch.Tensor]:
        node_num   = batch.size(1)
        batch_size = batch.size(0)
        flattened  = batch.view(batch_size * node_num, -1)
        encoded    = self.encoder(flattened)
        encoded    = encoded.view(batch_size * node_num, -1)
        assignment = self.assignment(encoded)
        assignment = assignment.view(batch_size, node_num, -1)
        encoded    = encoded.view(batch_size, node_num, -1)
        node_repr  = torch.bmm(assignment.transpose(1, 2), encoded)
        return node_repr, assignment

    def loss(self, assignment):
        flat   = assignment.view(-1, assignment.size(-1))
        target = self._target_distribution(flat).detach()
        return self.loss_fn(flat.log(), target) / flat.size(0)

    def _target_distribution(self, batch):
        weight = (batch ** 2) / torch.sum(batch, 0)
        return (weight.t() / torch.sum(weight, 1)).t()

    def get_cluster_centers(self):
        return self.assignment.get_cluster_centers()


class BrainNetworkTransformer(nn.Module):
    """
    BNT — Brain Network Transformer (Kan et al., NeurIPS 2022).
    Exact replica from source/models/BNT/bnt.py.
    """
    def __init__(self, node_sz, node_feature_sz,
                 sizes=(360, 100), nhead=4,
                 dim_feedforward=1024, dropout=0.5,
                 n_classes=2):
        super().__init__()
        self.attention_list = nn.ModuleList()

        # Transformer encoders
        for _ in range(len(sizes) - 1):
            self.attention_list.append(
                InterpretableTransformerEncoder(
                    d_model=node_feature_sz, nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout, batch_first=True))

        # DEC pooling
        encoder  = nn.Sequential(
            nn.Linear(node_feature_sz, node_feature_sz),
            nn.LeakyReLU())
        self.dec = DEC(
            cluster_number=sizes[-1],
            hidden_dimension=node_feature_sz,
            encoder=encoder,
            orthogonal=True,
            freeze_center=True,
            project_assignment=True)

        # Dim reduction + classifier
        self.dim_reduction = nn.Sequential(
            nn.Linear(node_feature_sz, 8),
            nn.LeakyReLU())
        final_dim = 8 * sizes[-1]
        self.fc = nn.Sequential(
            nn.Linear(final_dim, 256),
            nn.LeakyReLU(),
            nn.Linear(256, n_classes))

    def forward(self, time_series, node_feature):
        bz = node_feature.shape[0]
        for atten in self.attention_list:
            node_feature = atten(node_feature)
        node_repr, _ = self.dec(node_feature)
        node_repr = self.dim_reduction(node_repr)
        node_repr = node_repr.reshape(bz, -1)
        return self.fc(node_repr)


# ── Utilities ──────────────────────────────────────────────────────────────────

def build_logger(path):
    path.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("bnt_valsite")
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
    ts_s, pe_s, lb_s = ts[src_mask], pe[src_mask], lb[src_mask]
    n = len(ts_s)
    val_size = max(2, int(n * 0.10))
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    for tr_idx, _ in sss.split(ts_s, lb_s):
        train_ds = utils.TensorDataset(
            torch.from_numpy(ts_s[tr_idx]),
            torch.from_numpy(pe_s[tr_idx]),
            F.one_hot(torch.from_numpy(lb_s[tr_idx]).long(), num_classes=2).float())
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


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--source_sites", nargs="+",
                   default=["NYU", "UM_1", "UCLA_1", "USM"])
    p.add_argument("--val_site",   type=str,   default="TRINITY")
    p.add_argument("--lr",         type=float, default=1e-4)
    p.add_argument("--epochs",     type=int,   default=200)
    p.add_argument("--data_path",  default=str(PROJECT_ROOT / "abide.npy"))
    p.add_argument("--output_dir", default=str(PROJECT_ROOT / "results/baselines/bnt_valsite"))
    return p.parse_args()


def train_epoch(model, loader, optimizer, loss_fn, step):
    model.train()
    total_loss = 0.0; total_correct = 0; total_samples = 0
    for batch in loader:
        ts  = batch[0].to(DEVICE)
        nf  = batch[1].to(DEVICE)
        lbl = batch[2].float().to(DEVICE)
        step += 1
        pred  = model(ts, nf)
        total = loss_fn(pred, lbl.argmax(dim=1))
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
            ts  = batch[0].to(DEVICE)
            nf  = batch[1].to(DEVICE)
            lbl = batch[2].float().to(DEVICE)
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
    outdir       = Path(args.output_dir) / "bnt"
    outdir.mkdir(parents=True, exist_ok=True)
    logger = build_logger(outdir)

    logger.info("Method: BNT baseline (inter-site val)")
    logger.info(f"Source ({len(source_sites)}): {source_sites} | Val: {val_site}")
    logger.info(f"Device: {DEVICE}")

    ts, pe, lb, si = load_abide(args.data_path)
    node_sz         = pe.shape[1]
    node_feature_sz = node_sz
    logger.info(f"Loaded {len(lb)} subjects | node_sz={node_sz}")

    exclude      = list(source_sites) + [val_site]
    target_sites = [s for s in np.unique(si) if s not in exclude]
    logger.info(f"Target ({len(target_sites)}): {target_sites}")

    loss_fn = torch.nn.CrossEntropyLoss(reduction='sum')
    all_seed_results = []

    for seed in EVAL_SEEDS:
        set_seed(seed)
        logger.info(f"\n{'='*50}\nSeed {seed}\n{'='*50}")

        train_loader, n_train = build_source_loaders(
            ts, pe, lb, si, source_sites, seed)
        val_loader, n_val = build_site_loader(ts, pe, lb, si, val_site)
        logger.info(f"  Val {val_site}: n={n_val}")

        model = BrainNetworkTransformer(
            node_sz=node_sz,
            node_feature_sz=node_feature_sz,
            sizes=(node_sz, 100),
            nhead=4,
            dim_feedforward=1024,
            dropout=0.5).to(DEVICE)

        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=args.lr * 0.1)

        best_val_auc = -1.0; best_state = None; step = 0

        for epoch in range(args.epochs):
            step, train_loss, train_acc = train_epoch(
                model, train_loader, optimizer, loss_fn, step)
            scheduler.step()
            val_m = evaluate(model, val_loader, loss_fn)

            if not np.isnan(val_m["auc"]) and val_m["auc"] > best_val_auc:
                best_val_auc = val_m["auc"]
                best_state   = {k: v.cpu().clone()
                                for k, v in model.state_dict().items()}
                torch.save(best_state, outdir / f"best_model_seed{seed}.pth")

            logger.info(
                f"  Ep {epoch:3d}/{args.epochs} | "
                f"TrainLoss={train_loss:.3f} | TrainAcc={train_acc:.2f}% | "
                f"ValAUC({val_site})={val_m['auc']:.4f} | Best={best_val_auc:.4f}")

        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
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
        f"  BNT — Inter-site Results (ABIDE)\n"
        f"  Source ({len(source_sites)}): {source_sites}\n"
        f"  Val: {val_site} | Target: {len(target_sites)} sites\n"
        f"  Seeds: {EVAL_SEEDS}\n"
        f"{'='*60}\n\n"
        f"Metric              Mean      Std\n"
        f"-----------------------------------\n"
        f"AUC (%)           {np.mean(aucs):.4f}   {np.std(aucs):.4f}\n"
        f"ACC (%)          {np.mean(accs)*100:.4f}   {np.std(accs)*100:.4f}\n"
        f"SEN (%)           {np.mean(sens):.4f}   {np.std(sens):.4f}\n"
        f"SPE (%)           {np.mean(spes):.4f}   {np.std(spes):.4f}\n\n"
        f"LaTeX row:\n"
        f"BNT & {np.mean(aucs):.4f}$\\pm${np.std(aucs):.4f} & "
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
