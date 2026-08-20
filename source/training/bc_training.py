"""
alter/training/bc_training.py
==============================
BC-ALTER (Biologically Constrained ALTER) training class.

Total loss:
  L = L_CE
    + alpha * L_SupCon_graph     (graph-level SupCon)
    + beta  * L_rsn_contrast     (RSN-level contrastive)
    + gamma * L_cluster_bio      (biological DEC anchoring via dec.bio_cluster_loss)

CHANGES vs previous version:
  - bio_cluster_loss now calls dec_module.bio_cluster_loss() directly
    so gradients flow correctly through DEC cluster centers
  - save_path includes hyperparameter values in folder name:
    results/<unique_id>/BCAlter_a06_b010_g005_seed43/
  - every metric saved per seed in its own subfolder
"""

import torch
import wandb
import logging
import numpy as np
from omegaconf import DictConfig
from typing import List, Dict
import torch.utils.data as utils
import torch.nn.functional as F
from pathlib import Path

from .training import Train, set_seed
from alter.utils.supcon import SupConLoss, ProjectionHead, get_alpha
from alter.utils.rsn_utils import (
    get_rsn_mask,
    compute_rsn_prototypes,
    rsn_contrastive_loss,
    N_ROI,
)
from alter.utils import accuracy, continus_mixup_data


class BCAlterTrain(Train):
    """
    BC-ALTER: Biologically Constrained ALTER.

    Adds RSN-level contrastive loss and biological cluster anchoring
    on top of graph-level SupCon loss.

    Hyperparameters (in conf/contrastive/default.yaml):
      alpha : weight for graph-level SupCon loss     (default 0.6)
      beta  : weight for RSN-level contrastive loss  (default 0.1)
      gamma : weight for biological DEC anchoring    (default 0.05)
    """

    def __init__(
        self,
        cfg: DictConfig,
        model: torch.nn.Module,
        optimizers: List[torch.optim.Optimizer],
        lr_schedulers,
        dataloaders: List[utils.DataLoader],
        logger: logging.Logger,
    ) -> None:

        super().__init__(cfg, model, optimizers, lr_schedulers,
                         dataloaders, logger)

        con = cfg.contrastive

        # ── Hyperparameters ────────────────────────────────────────────────────
        self.target_alpha  = float(con.alpha)
        self.beta          = float(getattr(con, 'beta',  0.1))
        self.gamma         = float(getattr(con, 'gamma', 0.05))
        self.warmup_epochs = int(con.warmup_epochs)
        self.ramp_epochs   = int(con.ramp_epochs)
        self.current_epoch = 0
        self.current_alpha = 0.0

        # ── Projection head (graph-level SupCon) ──────────────────────────────
        in_dim = int(cfg.model.sizes[-1]) * 8   # 100 * 8 = 800 for CC200
        self.proj_head = ProjectionHead(
            in_dim=in_dim, proj_dim=int(con.proj_dim)).cuda()

        self.supcon_loss_fn = SupConLoss(
            temperature=float(con.temperature),
            base_temperature=float(con.temperature))

        # ── RSN mask (computed once) ───────────────────────────────────────────
        node_sz = int(cfg.dataset.node_sz)
        self._rsn_mask = get_rsn_mask(n_roi=node_sz).cuda()  # [n_roi, n_rsn]

        # ── Add proj_head params to existing optimizer ─────────────────────────
        self.optimizers[0].add_param_group({
            'params':       list(self.proj_head.parameters()),
            'lr':           0.0,
            'weight_decay': float(cfg.optimizer[0].weight_decay),
        })

        # ── Named save path: includes all hyperparams ─────────────────────────
        # Format: BCAlter_a<alpha>_b<beta>_g<gamma>_seed<N>
        # Example: BCAlter_a06_b010_g005_seed43
        self.save_path = self._build_save_path(cfg)

        self.logger.info(
            f'[BC-ALTER] in_dim={in_dim} proj_dim={con.proj_dim} '
            f'alpha={self.target_alpha} beta={self.beta} gamma={self.gamma} '
            f'temp={con.temperature} warmup={self.warmup_epochs}ep | '
            f'save_path={self.save_path}'
        )

        # ── Loss accumulators ──────────────────────────────────────────────────
        self._last_ce_loss  = 0.0
        self._last_con_loss = 0.0
        self._last_rsn_loss = 0.0
        self._last_bio_loss = 0.0

    # ── Named folder builder ───────────────────────────────────────────────────

    def _build_save_path(self, cfg: DictConfig) -> Path:
        """
        Build a results folder name that encodes all hyperparameters.

        Format: <log_path>/<unique_id>/BCAlter_a<A>_b<B>_g<G>_seed<S>
        Example: results/05-06-12-00/BCAlter_a06_b010_g005_seed43

        This ensures every (alpha, beta, gamma, seed) combination
        has its own folder — never overwritten, always identifiable.
        """
        con  = cfg.contrastive
        seed = self.current_seed

        a_tag = f"a{int(float(con.alpha) * 10):02d}"
        b_tag = f"b{int(float(getattr(con,'beta',0.1)) * 100):03d}"
        g_tag = f"g{int(float(getattr(con,'gamma',0.05)) * 100):03d}"
        s_tag = f"seed{seed}"

        folder_name = f"BCAlter_{a_tag}_{b_tag}_{g_tag}_{s_tag}"
        return Path(cfg.log_path) / cfg.unique_id / folder_name

    def _model_filename(self) -> str:
        """
        Model filename encodes method, atlas, and seed.
        Example: BCAlter_CC200_seed43.pt
        """
        return f"BCAlter_{self.atlas_name}_seed{self.current_seed}.pt"

    # ── Train one epoch ────────────────────────────────────────────────────────

    def train_per_epoch(self, optimizer, lr_scheduler):
        self.model.train()
        self.proj_head.train()

        alpha = get_alpha(
            epoch=self.current_epoch,
            target_alpha=self.target_alpha,
            warmup_epochs=self.warmup_epochs,
            ramp_epochs=self.ramp_epochs,
        )
        self.current_alpha = alpha

        ce_accum  = 0.0
        con_accum = 0.0
        rsn_accum = 0.0
        bio_accum = 0.0
        n_batches = 0

        for batch in self.train_dataloader:
            time_series  = batch[0].cuda()
            node_feature = batch[1].cuda()
            label        = batch[2].float().cuda()

            self.current_step += 1
            lr_scheduler.update(optimizer=optimizer, step=self.current_step)

            # Hard label captured BEFORE mixup
            diag_label_hard = (label[:, 1] > 0.5).long()

            if self.config.preprocess.continus:
                time_series, node_feature, label = continus_mixup_data(
                    time_series, node_feature, y=label)

            # ── Forward pass ───────────────────────────────────────────────────
            # predict : [B, 2]       — classification logits
            # h_G     : [B, 800]     — graph-level embedding
            # Z_G     : [B, 100, 232]— node-level embeddings before dim_reduction
            predict, h_G, Z_G = self.model(
                time_series, node_feature,
                return_embedding=True,
                return_nodes=True,
            )

            # ── CE loss (always active) ────────────────────────────────────────
            ce_loss = self.loss_fn(predict, label)
            total   = ce_loss
            ce_accum += ce_loss.item()

            if alpha > 0.0:

                # ── Graph-level SupCon ─────────────────────────────────────────
                z_graph  = self.proj_head(h_G)                   # [B, proj_dim]
                con_loss = self.supcon_loss_fn(z_graph, diag_label_hard)
                total    = total + alpha * con_loss
                con_accum += con_loss.item()

                # ── RSN-level contrastive ──────────────────────────────────────
                # rsn_protos: [B, n_rsn, feature_dim]
                rsn_protos = compute_rsn_prototypes(Z_G, self._rsn_mask)
                rsn_loss   = rsn_contrastive_loss(
                    rsn_protos, diag_label_hard,
                    temperature=float(self.config.contrastive.temperature))
                total = total + self.beta * rsn_loss
                rsn_accum += rsn_loss.item()

                # ── Biological DEC anchoring ───────────────────────────────────
                # Use dec.bio_cluster_loss() so gradients flow through
                # DEC cluster centers correctly.
                # rsn_proto_mean: [n_rsn, feature_dim] — batch mean of RSN embeddings
                dec_module    = self.model.attention_list[-1].dec
                rsn_proto_mean = rsn_protos.mean(dim=0)          # [n_rsn, feat_dim]
                bio_loss      = dec_module.bio_cluster_loss(
                    rsn_proto_mean, gamma=self.gamma)
                total = total + bio_loss
                bio_accum += bio_loss.item()

            # ── Backward ──────────────────────────────────────────────────────
            self.train_loss.update_with_weight(total.item(), label.shape[0])
            optimizer.zero_grad()
            total.backward()
            optimizer.step()

            top1 = accuracy(predict, label[:, 1])[0]
            self.train_accuracy.update_with_weight(top1, label.shape[0])
            n_batches += 1

        n = max(n_batches, 1)
        self._last_ce_loss  = ce_accum  / n
        self._last_con_loss = con_accum / n
        self._last_rsn_loss = rsn_accum / n
        self._last_bio_loss = bio_accum / n

    # ── Main training loop ─────────────────────────────────────────────────────

    def train(self):
        set_seed(self.current_seed)
        self.logger.info(
            f'[BC-ALTER] Seed={self.current_seed} | '
            f'Atlas={self.atlas_name} | Epochs={self.epochs} | '
            f'α={self.target_alpha} β={self.beta} γ={self.gamma}'
        )

        training_process = []
        self.current_step = 0
        self.current_epoch = 0
        best_val_auc   = -1.0
        best_metrics: Dict = {}

        for epoch in range(self.epochs):
            self.current_epoch = epoch
            self.reset_meters()
            self.train_per_epoch(self.optimizers[0], self.lr_schedulers[0])

            val_result  = self.test_per_epoch(
                self.val_dataloader,  self.val_loss,  self.val_accuracy)
            test_result = self.test_per_epoch(
                self.test_dataloader, self.test_loss, self.test_accuracy)

            # ── Best epoch selection by Val AUC ───────────────────────────────
            if val_result[0] > best_val_auc:
                best_val_auc = val_result[0]
                best_metrics = {
                    'epoch':    epoch,
                    'seed':     self.current_seed,
                    'alpha':    self.target_alpha,
                    'beta':     self.beta,
                    'gamma':    self.gamma,
                    'val_auc':  val_result[0],
                    'test_auc': test_result[0],
                    'test_acc': self.test_accuracy.avg,
                    'test_f1':  test_result[3],
                    'test_sen': test_result[-1],
                    'test_spe': test_result[-2],
                }
                # Save best model checkpoint in named folder
                self.save_path.mkdir(exist_ok=True, parents=True)
                torch.save(self.model.state_dict(),
                           self.save_path / self._model_filename())

            self.logger.info(" | ".join([
                f'Epoch[{epoch}/{self.epochs}]',
                f'α={self.current_alpha:.3f}',
                f'CE={self._last_ce_loss:.4f}',
                f'Con={self._last_con_loss:.4f}',
                f'RSN={self._last_rsn_loss:.4f}',
                f'Bio={self._last_bio_loss:.4f}',
                f'ValAUC:{val_result[0]:.4f}',
                f'TestAUC:{test_result[0]:.4f}',
                f'BestVal:{best_val_auc:.4f}',
                f'LR:{self.lr_schedulers[0].lr:.6f}',
            ]))

            wandb.log({
                "Train Loss":       self.train_loss.avg,
                "Train Accuracy":   self.train_accuracy.avg,
                "Test Loss":        self.test_loss.avg,
                "Test Accuracy":    self.test_accuracy.avg,
                "Val AUC":          val_result[0],
                "Test AUC":         test_result[0],
                "Test Sensitivity": test_result[-1],
                "Test Specificity": test_result[-2],
                "micro F1":         test_result[3],
                "Best Val AUC":     best_val_auc,
                "CE Loss":          self._last_ce_loss,
                "Graph Con Loss":   self._last_con_loss,
                "RSN Con Loss":     self._last_rsn_loss,
                "Bio Cluster Loss": self._last_bio_loss,
                "Alpha":            self.current_alpha,
                "Beta":             self.beta,
                "Gamma":            self.gamma,
            })

            training_process.append({
                "Epoch":          epoch,
                "Seed":           self.current_seed,
                "Alpha":          self.target_alpha,
                "Beta":           self.beta,
                "Gamma":          self.gamma,
                "Val AUC":        val_result[0],
                "Test AUC":       test_result[0],
                "Test Accuracy":  self.test_accuracy.avg,
                "Test F1":        test_result[3],
                "Test SEN":       test_result[-1],
                "Test SPE":       test_result[-2],
                "Best Val AUC":   best_val_auc,
                "CE Loss":        self._last_ce_loss,
                "Con Loss":       self._last_con_loss,
                "RSN Loss":       self._last_rsn_loss,
                "Bio Loss":       self._last_bio_loss,
            })

        # ── Save all artifacts to named folder ─────────────────────────────────
        self.save_path.mkdir(exist_ok=True, parents=True)

        # Full training curve
        np.save(self.save_path / "training_process.npy",
                training_process, allow_pickle=True)

        # Best metrics for this seed
        np.save(self.save_path / f"best_metrics_seed{self.current_seed}.npy",
                best_metrics, allow_pickle=True)

        # Human-readable summary
        summary_lines = [
            f"BC-ALTER Results",
            f"================",
            f"Seed:   {self.current_seed}",
            f"Alpha:  {self.target_alpha}",
            f"Beta:   {self.beta}",
            f"Gamma:  {self.gamma}",
            f"Atlas:  {self.atlas_name}",
            f"",
            f"Best Epoch: {best_metrics.get('epoch', '?')}",
            f"Val  AUC:   {best_metrics.get('val_auc',  0):.4f}",
            f"Test AUC:   {best_metrics.get('test_auc', 0):.4f}",
            f"Test ACC:   {best_metrics.get('test_acc', 0):.3f}%",
            f"Test F1:    {best_metrics.get('test_f1',  0):.4f}",
            f"Test SEN:   {best_metrics.get('test_sen', 0):.4f}",
            f"Test SPE:   {best_metrics.get('test_spe', 0):.4f}",
        ]
        (self.save_path / "summary.txt").write_text("\n".join(summary_lines))

        self.logger.info(
            f'[BEST ep={best_metrics.get("epoch","?")}] '
            f'ValAUC:{best_metrics.get("val_auc",0):.4f} | '
            f'TestAUC:{best_metrics.get("test_auc",0):.4f} | '
            f'ACC:{best_metrics.get("test_acc",0):.3f}% | '
            f'F1:{best_metrics.get("test_f1",0):.4f} | '
            f'SEN:{best_metrics.get("test_sen",0):.4f} | '
            f'SPE:{best_metrics.get("test_spe",0):.4f}'
        )
        self.logger.info(f'Saved to: {self.save_path}')

        return best_metrics
