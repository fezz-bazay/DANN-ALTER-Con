"""
alter/training/training.py
===========================
Professional training engine for MICCAI paper reporting.

CORRECTED VERSION: 
- Supports 4-item unpacking (site_label) from DataLoader.
- Includes ALL logging, WandB metrics, and .npy saving from original version.
"""

from alter.utils import accuracy, TotalMeter, count_params, isfloat
import torch
import numpy as np
from pathlib import Path
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.metrics import precision_recall_fscore_support, classification_report
from alter.utils import continus_mixup_data
import wandb
from omegaconf import DictConfig
from typing import List, Dict
import torch.utils.data as utils
from alter.components import LRScheduler
import logging


# ── Fixed seed list ────────────────────────────────────────────────────────────
FIXED_SEEDS = [43, 44, 45, 46, 47, 48, 49, 50, 51, 52]


def set_seed(seed: int):
    """Set all RNG states for full reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class Train:

    def __init__(self, cfg: DictConfig,
                 model: torch.nn.Module,
                 optimizers: List[torch.optim.Optimizer],
                 lr_schedulers: List[LRScheduler],
                 dataloaders: List[utils.DataLoader],
                 logger: logging.Logger) -> None:

        self.config = cfg
        self.logger = logger
        self.model = model
        self.logger.info(f'#model params: {count_params(self.model)}')
        self.train_dataloader, self.val_dataloader, self.test_dataloader = dataloaders
        self.epochs = cfg.training.epochs
        self.total_steps = cfg.total_steps
        self.optimizers = optimizers
        self.lr_schedulers = lr_schedulers
        self.loss_fn = torch.nn.CrossEntropyLoss(reduction='sum')
        self.save_path = Path(cfg.log_path) / cfg.unique_id
        self.save_learnable_graph = cfg.save_learnable_graph

        # ── Seed for this run (set by __main__.py) ─────────────────────────────
        self.current_seed = getattr(cfg, 'current_seed', 42)

        # ── Model naming for saved files ───────────────────────────────────────
        self.method_name = self._get_method_name()
        self.atlas_name  = self._get_atlas_name()

        self.init_meters()

    # ── Naming helpers ─────────────────────────────────────────────────────────

    def _get_method_name(self) -> str:
        """Returns 'ContrALTER' or 'ALTER' based on training class name."""
        return 'ContrALTER' if 'Contra' in type(self).__name__ else 'ALTER'

    def _get_atlas_name(self) -> str:
        """Infer atlas from node size: 200 → CC200, 116 → AAL116."""
        node_sz = getattr(self.config.dataset, 'node_sz', 0)
        atlas_map = {200: 'CC200', 116: 'AAL116', 90: 'AAL90', 264: 'Power264'}
        return atlas_map.get(node_sz, f'atlas{node_sz}')

    def _model_filename(self) -> str:
        return f"{self.method_name}_{self.atlas_name}_seed{self.current_seed}.pt"

    # ── Meters ─────────────────────────────────────────────────────────────────

    def init_meters(self):
        self.train_loss, self.val_loss, \
            self.test_loss, self.train_accuracy, \
            self.val_accuracy, self.test_accuracy = [
                TotalMeter() for _ in range(6)]

    def reset_meters(self):
        for meter in [self.train_accuracy, self.val_accuracy,
                      self.test_accuracy, self.train_loss,
                      self.val_loss, self.test_loss]:
            meter.reset()

    # ── Training (Corrected Unpacking) ─────────────────────────────────────────

    def train_per_epoch(self, optimizer, lr_scheduler):
        self.model.train()

        for batch in self.train_dataloader:
            # Gestion adaptative du déballage (3 ou 4 éléments)
            if len(batch) == 4:
                time_series, node_feature, label, site = batch
            else:
                time_series, node_feature, label = batch
            
            label = label.float()
            self.current_step += 1
            lr_scheduler.update(optimizer=optimizer, step=self.current_step)

            time_series, node_feature, label = (
                time_series.cuda(), node_feature.cuda(), label.cuda())

            if self.config.preprocess.continus:
                time_series, node_feature, label = continus_mixup_data(
                    time_series, node_feature, y=label)

            predict = self.model(time_series, node_feature)
            loss = self.loss_fn(predict, label)

            self.train_loss.update_with_weight(loss.item(), label.shape[0])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            top1 = accuracy(predict, label[:, 1])[0]
            self.train_accuracy.update_with_weight(top1, label.shape[0])

    # ── Evaluation (Corrected Unpacking) ───────────────────────────────────────

    def test_per_epoch(self, dataloader, loss_meter, acc_meter):
        labels = []
        result = []
        self.model.eval()

        for batch in dataloader:
            # Gestion adaptative ici aussi pour éviter le crash
            if len(batch) == 4:
                time_series, node_feature, label, site = batch
            else:
                time_series, node_feature, label = batch

            time_series, node_feature, label = (
                time_series.cuda(), node_feature.cuda(), label.cuda())

            output = self.model(time_series, node_feature)
            label = label.float()

            loss = self.loss_fn(output, label)
            loss_meter.update_with_weight(loss.item(), label.shape[0])
            top1 = accuracy(output, label[:, 1])[0]
            acc_meter.update_with_weight(top1, label.shape[0])
            result += F.softmax(output, dim=1)[:, 1].tolist()
            labels += label[:, 1].tolist()

        auc = roc_auc_score(labels, result)
        result_arr, labels_arr = np.array(result), np.array(labels)
        result_arr[result_arr > 0.5] = 1
        result_arr[result_arr <= 0.5] = 0

        metric = precision_recall_fscore_support(
            labels_arr, result_arr, average='micro', zero_division=0)
        report = classification_report(
            labels_arr, result_arr, output_dict=True, zero_division=0)

        recall = [0, 0]
        for k in report:
            if isfloat(k):
                recall[int(float(k))] = report[k]['recall']

        return [auc] + list(metric) + recall

    # ── Save helpers ───────────────────────────────────────────────────────────

    def save_result(self, results):
        self.save_path.mkdir(exist_ok=True, parents=True)
        np.save(self.save_path / "training_process.npy",
                results, allow_pickle=True)
        torch.save(self.model.state_dict(),
                   self.save_path / self._model_filename())
        self.logger.info(f'Model saved: {self._model_filename()}')

    # ── Main training loop ────────────────────────────────────────────────────

    def train(self):
        set_seed(self.current_seed)
        self.logger.info(
            f'[{self.method_name}] Seed={self.current_seed} | '
            f'Atlas={self.atlas_name} | Epochs={self.epochs}'
        )

        training_process = []
        self.current_step = 0
        best_val_auc   = -1.0
        best_metrics: Dict = {}

        for epoch in range(self.epochs):
            self.reset_meters()
            self.train_per_epoch(self.optimizers[0], self.lr_schedulers[0])

            val_result  = self.test_per_epoch(
                self.val_dataloader,  self.val_loss,  self.val_accuracy)
            test_result = self.test_per_epoch(
                self.test_dataloader, self.test_loss, self.test_accuracy)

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

            # Full Detailed Logger
            self.logger.info(" | ".join([
                f'Epoch[{epoch}/{self.epochs}]',
                f'Train Loss:{self.train_loss.avg:.3f}',
                f'Train Acc:{self.train_accuracy.avg:.3f}%',
                f'Test Loss:{self.test_loss.avg:.3f}',
                f'Test Acc:{self.test_accuracy.avg:.3f}%',
                f'Val AUC:{val_result[0]:.4f}',
                f'Test AUC:{test_result[0]:.4f}',
                f'Test Sen:{test_result[-1]:.4f}',
                f'Best Val AUC:{best_val_auc:.4f}',
                f'LR:{self.lr_schedulers[0].lr:.6f}',
            ]))

            # Full WandB Log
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
            })

            # Full Training Process Dictionary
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
                "micro recall":     test_result[-5],
                "micro precision":  test_result[-6],
                "Val AUC":          val_result[0],
                "Val Loss":         self.val_loss.avg,
                "Best Val AUC":     best_val_auc,
            })

        # Save files at the end of all epochs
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