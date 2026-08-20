"""
alter/utils/supcon_site.py
==========================
Site-Aware Supervised Contrastive Loss for ContrALTER inter-site generalization.

Key difference from standard SupConLoss (supcon.py):
  - Positive pairs = same diagnosis label AND different acquisition site
  - This forces the model to learn site-invariant ASD/TD representations
  - Standard SupCon: positives = same label regardless of site

Usage:
    from alter.utils.supcon_site import SiteAwareSupConLoss, ProjectionHead
    supcon_fn = SiteAwareSupConLoss(temperature=0.10)
    loss = supcon_fn(z, diag_labels, site_labels)

To reproduce standard ContrALTER results, use supcon.py instead.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SiteAwareSupConLoss(nn.Module):
    """
    Site-Aware Supervised Contrastive Loss.

    Positive pairs: same diagnosis (ASD/TD) AND different acquisition site.
    Forces site-invariant representations — key for inter-site generalization.

    Parameters
    ----------
    temperature : float
        Softmax temperature (default 0.10, same as SupConLoss).
    """

    def __init__(self, temperature: float = 0.10):
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        sites: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        features : Tensor [B, proj_dim]
            L2-normalised projections (from ProjectionHead).
        labels : Tensor [B], dtype=torch.long
            Hard binary diagnosis labels: 0=TD, 1=ASD.
        sites : Tensor [B], dtype=torch.long
            Site index per subject (from LabelEncoder in build_source_loaders).

        Returns
        -------
        loss : scalar Tensor (0.0 if no valid cross-site positive pairs in batch)
        """
        device = features.device
        B = features.shape[0]

        labels = labels.contiguous().view(-1, 1)   # [B, 1]
        sites  = sites.contiguous().view(-1, 1)    # [B, 1]

        same_label = torch.eq(labels, labels.T).float().to(device)   # [B, B]
        diff_site  = (~torch.eq(sites, sites.T)).float().to(device)  # [B, B]

        # Positive = same diagnosis AND different site
        pos_mask = same_label * diff_site  # [B, B]

        # Cosine similarity (features are L2-normalised)
        sim = torch.matmul(features, features.T) / self.temperature  # [B, B]

        self_mask = torch.eye(B, dtype=torch.bool, device=device)
        sim_no_self = sim.masked_fill(self_mask, -1e9)

        log_denom = torch.logsumexp(sim_no_self, dim=1, keepdim=True)
        log_prob  = sim_no_self - log_denom

        pos_mask = pos_mask.masked_fill(self_mask, 0.0)
        n_pos = pos_mask.sum(dim=1)
        valid = n_pos > 0

        mean_log_prob = (pos_mask * log_prob).sum(dim=1) / n_pos.clamp(min=1)
        loss = -mean_log_prob

        if valid.any():
            return loss[valid].mean()
        else:
            # Batch has no cross-site positive pairs (e.g. batch_size too small)
            return torch.tensor(0.0, device=device, requires_grad=False)


class ProjectionHead(nn.Module):
    """
    Same ProjectionHead as supcon.py — copied here for self-contained import.
    Two-layer MLP: h_G → L2-normalised contrastive hypersphere.

    Parameters
    ----------
    in_dim   : int — dimension of h_G (800 for ABIDE CC200 default config)
    proj_dim : int — contrastive projection dimension (128 standard)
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
        return F.normalize(self.net(h), dim=-1)
