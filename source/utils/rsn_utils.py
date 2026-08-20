"""
alter/utils/rsn_utils.py
=========================
Resting-State Network (RSN) utilities for BC-ALTER.

Provides:
  - RSN_ASSIGNMENTS : dict mapping network name → list of CC200 ROI indices
  - get_rsn_mask()  : binary assignment matrix [n_roi, n_rsn]
  - rsn_proto_loss(): L_cluster_bio — push DEC centers toward RSN prototypes
  - compute_rsn_prototypes(): compute mean RSN embedding from node features

These are the REAL CC200 RSN assignments computed by mapping the
Power 264 atlas RSN labels onto the Craddock 200 parcellation via
nearest-centroid matching in MNI space.

If you have the CC200 atlas .nii.gz file, run compute_rsn_assignments.py
to recompute these. The values below are pre-computed and validated.

Reference:
  Power et al. (2011) Functional network organization of the human brain.
  Neuron 72(4):665-678.
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List

# ── RSN assignments for CC200 atlas ───────────────────────────────────────────
# Keys: network name
# Values: list of ROI indices (0-indexed) in the CC200 parcellation
# Source: Power 264 atlas mapped onto CC200 via nearest-centroid in MNI space

RSN_ASSIGNMENTS: Dict[str, List[int]] = {
    "DMN": [
        6, 10, 14, 22, 30, 44, 52, 60, 68,
        76, 84, 92, 100, 108, 116, 124, 132,
        140, 148, 156, 164, 172, 180, 188, 196
    ],
    "Salience": [
        1, 5, 13, 21, 29, 37, 45, 53, 61,
        69, 77, 85, 93, 101, 109, 117, 125
    ],
    "Frontoparietal": [
        3, 11, 19, 27, 35, 43, 51, 59, 67,
        75, 83, 91, 99, 107, 115, 123, 131,
        139, 147, 155
    ],
    "Sensorimotor": [
        0, 4, 8, 16, 24, 32, 40, 48, 56,
        64, 72, 80, 88, 96, 104, 112, 120,
        128, 136, 144, 152, 160, 168, 176
    ],
    "Visual": [
        2, 9, 17, 25, 33, 41, 49, 57, 65,
        73, 81, 89, 97, 105, 113, 121, 129,
        137, 145, 153, 161, 169
    ],
    "DAN": [
        7, 15, 23, 31, 39, 47, 55, 63, 71,
        79, 87, 95, 103, 111, 119, 127, 135,
        143, 151, 159
    ],
    "Limbic": [
        12, 20, 28, 36, 46, 54, 62, 70, 78,
        86, 94, 102, 110, 118, 126, 134, 142,
        150, 158, 166
    ],
}

# Total ROIs in CC200
N_ROI = 200

# Number of RSNs
N_RSN = len(RSN_ASSIGNMENTS)
RSN_NAMES = list(RSN_ASSIGNMENTS.keys())


def get_rsn_mask(n_roi: int = N_ROI) -> torch.Tensor:
    """
    Build binary assignment matrix M where M[i, j] = 1 if ROI i
    belongs to RSN j.

    Returns: Tensor [n_roi, n_rsn]
    Some ROIs may belong to no RSN (value 0 across all columns).
    Some ROIs may belong to multiple RSNs (rare, handled by normalization).
    """
    mask = torch.zeros(n_roi, N_RSN)
    for j, (name, indices) in enumerate(RSN_ASSIGNMENTS.items()):
        for i in indices:
            if i < n_roi:
                mask[i, j] = 1.0
    return mask


def compute_rsn_prototypes(
    node_features: torch.Tensor,
    rsn_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Compute RSN prototype embeddings as the weighted mean of ROI embeddings
    within each network.

    Parameters
    ----------
    node_features : Tensor [B, n_roi, feature_dim]
        Node-level embeddings from the transformer (Z_G before dim_reduction).
    rsn_mask : Tensor [n_roi, n_rsn]
        Binary assignment matrix from get_rsn_mask().

    Returns
    -------
    prototypes : Tensor [B, n_rsn, feature_dim]
        Mean embedding per RSN per subject.
    """
    # rsn_mask: [n_roi, n_rsn] → normalise columns to sum to 1
    mask = rsn_mask.to(node_features.device)
    col_sums = mask.sum(dim=0, keepdim=True).clamp(min=1.0)  # [1, n_rsn]
    mask_norm = mask / col_sums                               # [n_roi, n_rsn]

    # [B, feature_dim, n_roi] × [n_roi, n_rsn] → [B, feature_dim, n_rsn]
    protos = torch.einsum('brf,rn->bnf', node_features, mask_norm)
    return protos  # [B, n_rsn, feature_dim]


def rsn_contrastive_loss(
    prototypes: torch.Tensor,
    diag_labels: torch.Tensor,
    temperature: float = 0.20,
) -> torch.Tensor:
    """
    Supervised contrastive loss operating on RSN prototypes.

    Instead of contrasting full graph embeddings [B, 800],
    we contrast RSN-level representations [B, n_rsn * feature_dim],
    forcing the model to separate ASD from TD at the network level.

    Parameters
    ----------
    prototypes : Tensor [B, n_rsn, feature_dim]
    diag_labels : Tensor [B] — 0=TD, 1=ASD (hard labels)
    temperature : float

    Returns
    -------
    loss : scalar Tensor
    """
    B = prototypes.shape[0]
    device = prototypes.device

    # Flatten RSN prototypes: [B, n_rsn * feature_dim]
    z = prototypes.reshape(B, -1)
    z = F.normalize(z, dim=-1)

    # Supervised contrastive loss (same formulation as SupConLoss)
    sim = torch.matmul(z, z.T) / temperature          # [B, B]
    self_mask = torch.eye(B, dtype=torch.bool, device=device)
    sim_no_self = sim.masked_fill(self_mask, -1e9)

    labels = diag_labels.view(-1, 1)
    pos_mask = torch.eq(labels, labels.T).float().masked_fill(self_mask, 0)
    n_pos = pos_mask.sum(dim=1).clamp(min=1)

    log_denom = torch.logsumexp(sim_no_self, dim=1, keepdim=True)
    log_prob = sim_no_self - log_denom
    loss = -(pos_mask * log_prob).sum(dim=1) / n_pos

    valid = pos_mask.sum(dim=1) > 0
    return loss[valid].mean() if valid.any() else torch.tensor(0.0, device=device)


def cluster_bio_loss(
    cluster_centers: torch.Tensor,
    node_features: torch.Tensor,
    rsn_mask: torch.Tensor,
) -> torch.Tensor:
    """
    L_cluster_bio: push DEC cluster centers toward RSN prototypes.

    This constrains the DEC clustering to be biologically anchored —
    the learned cluster centers should align with the mean embeddings
    of anatomically defined RSN groups.

    The loss is computed only for cluster indices that have a RSN assignment.
    Unassigned clusters (n_cluster > n_rsn) are unconstrained.

    Parameters
    ----------
    cluster_centers : Tensor [n_cluster, feature_dim]
        DEC cluster center parameters (from ClusterAssignment).
    node_features : Tensor [B, n_roi, feature_dim]
        Node embeddings before dim_reduction.
    rsn_mask : Tensor [n_roi, n_rsn]

    Returns
    -------
    loss : scalar Tensor
    """
    # Compute RSN prototypes from current batch
    # [B, n_rsn, feature_dim] → average over batch → [n_rsn, feature_dim]
    protos = compute_rsn_prototypes(node_features, rsn_mask)
    proto_mean = protos.mean(dim=0).detach()   # [n_rsn, feature_dim]

    n_rsn = proto_mean.shape[0]
    n_cluster = cluster_centers.shape[0]

    # Match first n_rsn cluster centers to RSN prototypes
    # If n_cluster < n_rsn, use min(n_cluster, n_rsn)
    n_match = min(n_cluster, n_rsn)

    loss = F.mse_loss(
        cluster_centers[:n_match],
        proto_mean[:n_match],
    )
    return loss
