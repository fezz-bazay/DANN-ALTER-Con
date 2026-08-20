"""
alter/utils/supcon.py
=====================
Supervised Contrastive Loss and Projection Head for ContrALTER.

DESTINATION: /scratch/project_2019360/MICCAI_UK/ALTER-main/alter/utils/supcon.py

h_G dimension for BrainNetworkTransformer on ABIDE CC200:
  100 pooled nodes × 8 (dim_reduction Linear output) = 800
  forward_dim = node_sz(200) + pos_embed_dim(32) = 232
  After pooling → [B, 100, 232] → dim_reduction → [B, 100, 8] → reshape → [B, 800]

  ProjectionHead(in_dim=800, proj_dim=128)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SupConLoss(nn.Module):
    """
    Supervised Contrastive Loss — Khosla et al., NeurIPS 2020.

    Adapted for single-view brain graph embeddings:
    - No augmentation pairs needed
    - Positive pairs defined by shared HARD diagnosis label
    - Uses numerically stable logsumexp (no NaN with B=16)
    - Handles degenerate batches (all-same-label) via valid mask

    IMPORTANT: Always pass the HARD binary label (0/1), not mixup-softened labels.
    Use diag_label_hard = (label[:, 1] > 0.5).long() when mixup is active.
    """

    def __init__(
        self,
        temperature: float = 0.10,
        base_temperature: float = 0.10,
    ):
        super().__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature

    def forward(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        features : Tensor [B, proj_dim]
            L2-normalised projections. MUST be normalised before passing in.
            ProjectionHead.forward() returns normalised tensors automatically.
        labels : Tensor [B], dtype=torch.long
            Hard binary diagnosis labels: 0 = TD, 1 = ASD.
            Use label[:, 1].long() from the one-hot batch BEFORE mixup.

        Returns
        -------
        loss : scalar Tensor (0.0 if no valid positive pairs in batch)
        """
        device = features.device
        B = features.shape[0]

        labels = labels.contiguous().view(-1, 1)               # [B, 1]
        pos_mask = torch.eq(labels, labels.T).float().to(device)  # [B, B]

        # Cosine similarity (features are L2-normalised → dot product = cosine)
        sim = torch.matmul(features, features.T) / self.temperature  # [B, B]

        # Numerically stable denominator: mask self with large negative, NOT -inf
        # -inf causes NaN in logsumexp when all other entries are also -inf
        self_mask = torch.eye(B, dtype=torch.bool, device=device)
        sim_no_self = sim.masked_fill(self_mask, -1e9)

        log_denom = torch.logsumexp(sim_no_self, dim=1, keepdim=True)  # [B, 1]
        log_prob = sim_no_self - log_denom                              # [B, B]

        # Remove self from positive mask
        pos_mask = pos_mask.masked_fill(self_mask, 0.0)  # [B, B]
        n_positives = pos_mask.sum(dim=1)                # [B]

        # Anchors with no positive in the batch (e.g. batch accidentally all-ASD)
        valid = n_positives > 0

        mean_log_prob_pos = (pos_mask * log_prob).sum(dim=1)           # [B]
        mean_log_prob_pos = mean_log_prob_pos / n_positives.clamp(min=1)

        loss = -(self.temperature / self.base_temperature) * mean_log_prob_pos

        if valid.any():
            return loss[valid].mean()
        else:
            # All samples same label — no valid contrast possible this batch
            return torch.tensor(0.0, device=device, requires_grad=False)


class ProjectionHead(nn.Module):
    """
    Two-layer MLP projector: h_G → L2-normalised contrastive hypersphere.
    Used ONLY during training. Discarded at inference (not saved in model.pt).

    Architecture: Linear(in→in) → BN → ReLU → Linear(in→proj_dim) → L2-norm
    BatchNorm between layers prevents projection collapse with small batches (B=16).

    Parameters
    ----------
    in_dim   : int — dimension of h_G from BrainNetworkTransformer.
               For ABIDE CC200 with default lrbgt config: 800
    proj_dim : int — contrastive projection space dimension. 128 is standard.
    """

    def __init__(self, in_dim: int = 800, proj_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.BatchNorm1d(in_dim),
            nn.ReLU(inplace=True),
            nn.Linear(in_dim, proj_dim),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        h : Tensor [B, in_dim]  — h_G embedding from BrainNetworkTransformer

        Returns
        -------
        z : Tensor [B, proj_dim] — L2-normalised projection (ready for SupConLoss)
        """
        return F.normalize(self.net(h), dim=-1)


def get_alpha(
    epoch: int,
    target_alpha: float = 0.5,
    warmup_epochs: int = 10,
    ramp_epochs: int = 20,
) -> float:
    """
    Annealed contrastive loss weight α for epoch.

    Schedule (default warmup=10, ramp=20, target=0.5):
      Epochs  0–9:   α = 0.0  (CE only — let classifier stabilise first)
      Epochs 10–29:  α ramps linearly 0.0 → 0.5
      Epochs 30–199: α = 0.5  (constant)

    With ALTER's 200 epochs, contrastive loss is active for 170 of 200 epochs.
    """
    if epoch < warmup_epochs:
        return 0.0
    progress = min(1.0, (epoch - warmup_epochs) / max(ramp_epochs, 1))
    return float(target_alpha * progress)
