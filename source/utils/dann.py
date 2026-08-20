"""
alter/utils/dann.py
===================
Domain Adversarial Neural Network components for ALTER inter-site generalization.

Reference: Ganin et al., "Domain-Adversarial Training of Neural Networks", JMLR 2016.

Components:
    - GradientReversalLayer : reverses gradients during backprop
    - SiteDiscriminator     : MLP that predicts acquisition site from h_G
    - DANNLoss              : combined classification + adversarial loss

Usage in training loop:
    from alter.utils.dann import GradientReversalLayer, SiteDiscriminator, get_lambda

    discriminator = SiteDiscriminator(in_dim=800, n_sites=4).cuda()
    grl = GradientReversalLayer()

    # Forward
    pred, hG = model(ts, nf, return_embedding=True)
    ce_loss  = loss_fn(pred, labels)

    hG_rev   = grl(hG, lambda_)          # reversed gradients
    site_pred = discriminator(hG_rev)
    adv_loss  = site_loss_fn(site_pred, site_labels)

    total = ce_loss + lambda_ * adv_loss  # lambda_ controls adversarial strength

    # Lambda schedule: increases from 0 to 1 over training
    lambda_ = get_lambda(epoch, total_epochs, gamma=10.0)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GradientReversalFunction(torch.autograd.Function):
    """
    Gradient Reversal Layer (Ganin et al., 2016).
    Forward pass: identity
    Backward pass: multiply gradient by -lambda_
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, lambda_: float) -> torch.Tensor:
        ctx.lambda_ = lambda_
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambda_ * grad_output, None


class GradientReversalLayer(nn.Module):
    """
    Wrapper module for GradientReversalFunction.

    Usage:
        grl = GradientReversalLayer()
        h_reversed = grl(h_G, lambda_=0.5)
    """

    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, lambda_: float = 1.0) -> torch.Tensor:
        return GradientReversalFunction.apply(x, lambda_)


class SiteDiscriminator(nn.Module):
    """
    MLP site discriminator: h_G → site label prediction.

    Predicts which acquisition site a subject comes from.
    When trained with GRL, forces h_G to be site-invariant.

    Architecture: Linear(in→256) → BN → ReLU → Dropout → Linear(256→n_sites)

    Parameters
    ----------
    in_dim  : int — dimension of h_G (800 for ABIDE CC200 default)
    n_sites : int — number of source sites (4: NYU, UM_1, UCLA_1, USM)
    dropout : float — dropout rate (default 0.3)
    """

    def __init__(self, in_dim: int = 800, n_sites: int = 4, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, n_sites),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        h : Tensor [B, in_dim] — h_G embedding (after GRL)

        Returns
        -------
        logits : Tensor [B, n_sites] — site prediction logits
        """
        return self.net(h)


def get_lambda(epoch: int, total_epochs: int, gamma: float = 10.0) -> float:
    """
    Progressive lambda schedule from DANN paper.
    lambda increases from 0 to 1 over training.

    Schedule: lambda = 2 / (1 + exp(-gamma * progress)) - 1
    where progress = epoch / total_epochs in [0, 1]

    Parameters
    ----------
    epoch        : current epoch (0-indexed)
    total_epochs : total number of training epochs
    gamma        : controls speed of increase (default 10.0)

    Returns
    -------
    lambda_ : float in [0, 1]

    Example with 200 epochs:
        epoch=0   → lambda=0.000
        epoch=20  → lambda=0.462
        epoch=50  → lambda=0.761
        epoch=100 → lambda=0.905
        epoch=200 → lambda=0.999
    """
    progress = epoch / max(total_epochs - 1, 1)
    import math
    return float(2.0 / (1.0 + math.exp(-gamma * progress)) - 1.0)
