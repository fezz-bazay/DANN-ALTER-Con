"""
alter/training/contraining.py
==============================
ContrALTER training class — subclasses Train.

Inherits automatically from the updated training.py:
  - Fixed seed management (set_seed called in Train.train())
  - Best epoch tracking by Val AUC
  - summary_all_runs.txt generation
  - Model saved as ContrALTER_CC200_seed<N>.pt

Overrides only:
  - __init__   : adds ProjectionHead + SupConLoss
  - train_per_epoch : adds contrastive loss branch
  - train      : adds alpha annealing + contrastive wandb keys,
                 then calls super().train() logic via _train_loop()

NOTE: ContraTrain.train() fully reimplements the loop (not super().train())
because it needs to inject alpha into train_per_epoch each epoch.
The best epoch tracking and summary logic are duplicated here deliberately
so ContraTrain is self-contained and readable.
"""

import torch
import wandb
import logging
import numpy as np
from omegaconf import DictConfig
from typing import List, Dict
import torch.utils.data as utils
import torch.nn.functional as F

from .training import Train, set_seed
from alter.utils.supcon import SupConLoss, ProjectionHead, get_alpha
from alter.utils import accuracy, continus_mixup_data
from pathlib import Path


class ContraTrain(Train):
    """
    ContrALTER: BrainNetworkTransformer + Supervised Contrastive regularisation.

    Total loss:
        L = L_CE(predict, label_soft) + α(epoch) · L_SupCon(z, label_hard)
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

        super().__init__(cfg, model, optimizers, lr_schedulers, dataloaders, logger)

        con = cfg.contrastive
        self.target_alpha  = float(con.alpha)
        self.warmup_epochs = int(con.warmup_epochs)
        self.ramp_epochs   = int(con.ramp_epochs)
        self.current_epoch = 0
        self.current_alpha = 0.0

        in_dim = int(cfg.model.sizes[-1]) * 8  # 100 * 8 = 800 for CC200

        self.proj_head = ProjectionHead(
            in_dim=in_dim,
            proj_dim=int(con.proj_dim),
        ).cuda()

        self.supcon_loss_fn = SupConLoss(
            temperature=float(con.temperature),
            base_temperature=float(con.temperature),
        )

        self.optimizers[0].add_param_group({
            'params': list(self.proj_head.parameters()),
            'lr': 0.0,
            'weight_decay': float(cfg.optimizer[0].weight_decay),
        })

        self.logger.info(
            f'[ContrALTER] in_dim={in_dim} proj_dim={con.proj_dim} '
            f'alpha={self.target_alpha} temp={con.temperature} '
            f'warmup={self.warmup_epochs}ep ramp={self.ramp_epochs}ep'
        )

        self._last_ce_loss  = 0.0
        self._last_con_loss = 0.0

    # ── Override train_per_epoch ──────────────────────────────────────────────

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
        n_batches = 0

        for batch in self.train_dataloader:
            # train loader yields 4-tuple (ts, nf, label, site_id)
            time_series  = batch[0].cuda()
            node_feature = batch[1].cuda()
            label        = batch[2].float().cuda()

            self.current_step += 1
            lr_scheduler.update(optimizer=optimizer, step=self.current_step)

            # Capture hard label BEFORE mixup
            diag_label_hard = (label[:, 1] > 0.5).long()

            if self.config.preprocess.continus:
                time_series, node_feature, label = continus_mixup_data(
                    time_series, node_feature, y=label)

            predict, h_G = self.model(
                time_series, node_feature, return_embedding=True)

            ce_loss = self.loss_fn(predict, label)

            if alpha > 0.0:
                z = self.proj_head(h_G)
                con_loss = self.supcon_loss_fn(z, diag_label_hard)
                total_loss = ce_loss + alpha * con_loss
                con_accum += con_loss.item()
            else:
                total_loss = ce_loss

            ce_accum  += ce_loss.item()
            n_batches += 1

            self.train_loss.update_with_weight(total_loss.item(), label.shape[0])
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            top1 = accuracy(predict, label[:, 1])[0]
            self.train_accuracy.update_with_weight(top1, label.shape[0])

        n = max(n_batches, 1)
        self._last_ce_loss  = ce_accum  / n
        self._last_con_loss = con_accum / n

    # ── Override train — full loop with best epoch tracking ──────────────────

    def train(self):
        # Set all RNG states (same as Train.train())
        set_seed(self.current_seed)
        self.logger.info(
            f'[ContrALTER] Seed={self.current_seed} | '
            f'Atlas={self.atlas_name} | Epochs={self.epochs}'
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

            # Best epoch by Val AUC
            if val_result[0] > best_val_auc:
                best_val_auc = val_result[0]
                best_metrics = {
                    'epoch':    epoch,
                    'seed':     self.current_seed,
                    'val_auc':  val_result[0],
                    'test_auc': test_result[0],
                    'test_acc': self.test_accuracy.avg,
                    'test_f1':  test_result[3],
                    'test_sen': test_result[-1],
                    'test_spe': test_result[-2],
                }
                self.save_path.mkdir(exist_ok=True, parents=True)
                torch.save(self.model.state_dict(),
                           self.save_path / self._model_filename())

            self.logger.info(" | ".join([
                f'Epoch[{epoch}/{self.epochs}]',
                f'α={self.current_alpha:.3f}',
                f'CE={self._last_ce_loss:.4f}',
                f'Con={self._last_con_loss:.4f}',
                f'Train Acc:{self.train_accuracy.avg:.3f}%',
                f'Test Acc:{self.test_accuracy.avg:.3f}%',
                f'Val AUC:{val_result[0]:.4f}',
                f'Test AUC:{test_result[0]:.4f}',
                f'Best Val AUC:{best_val_auc:.4f}',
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
                "micro recall":     test_result[-5],
                "micro precision":  test_result[-6],
                "Best Val AUC":     best_val_auc,
                "CE Loss":          self._last_ce_loss,
                "Contrastive Loss": self._last_con_loss,
                "Alpha":            self.current_alpha,
            })

            training_process.append({
                "Epoch":            epoch,
                "Seed":             self.current_seed,
                "Train Loss":       self.train_loss.avg,
                "Train Accuracy":   self.train_accuracy.avg,
                "Test Loss":        self.test_loss.avg,
                "Test Accuracy":    self.test_accuracy.avg,
                "Test AUC":         test_result[0],
                "Test Sensitivity": test_result[-1],
                "Test Specificity": test_result[-2],
                "micro F1":         test_result[3],
                "Val AUC":          val_result[0],
                "Val Loss":         self.val_loss.avg,
                "Best Val AUC":     best_val_auc,
                "CE Loss":          self._last_ce_loss,
                "Contrastive Loss": self._last_con_loss,
                "Alpha":            self.current_alpha,
            })

        # Save training curve and best metrics
        self.save_path.mkdir(exist_ok=True, parents=True)
        np.save(self.save_path / "training_process.npy",
                training_process, allow_pickle=True)
        np.save(self.save_path / f"best_metrics_seed{self.current_seed}.npy",
                best_metrics, allow_pickle=True)

        self.logger.info(
            f'[BEST EPOCH {best_metrics["epoch"]}] '
            f'Val AUC:{best_metrics["val_auc"]:.4f} | '
            f'Test AUC:{best_metrics["test_auc"]:.4f} | '
            f'ACC:{best_metrics["test_acc"]:.3f}% | '
            f'F1:{best_metrics["test_f1"]:.4f} | '
            f'SEN:{best_metrics["test_sen"]:.4f} | '
            f'SPE:{best_metrics["test_spe"]:.4f}'
        )

        return best_metrics
