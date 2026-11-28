"""Loss for soft (fractional) land-cover labels.

At 10 m most urban pixels are mixed (part tree, part road), so each label pixel
is a vector of class fractions that sums to 1, not a single class.

  soft CE : -sum_k y_k log p_k    (cross-entropy against the fractions)
  Dice    : 1 - 2 sum(p*y) / (sum p + sum y), per class, then averaged

Dice is computed per class and averaged, so a small class (street trees)
counts as much as a big one (impervious), which stops it being ignored.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def soft_ce_dice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor | None = None,
    ce_weight: float = 0.5,
    dice_weight: float = 0.5,
    eps: float = 1.0,
) -> torch.Tensor:
    """logits (B,K,h,w) at any resolution; target (B,K,H,W) fractions; valid (B,H,W) bool."""
    if logits.shape[-2:] != target.shape[-2:]:
        # SegFormer predicts at 1/4 resolution; upsample to label size
        logits = F.interpolate(logits, size=target.shape[-2:], mode="bilinear", align_corners=False)
    logp = F.log_softmax(logits.float(), dim=1)
    p = logp.exp()
    target = target.float()
    if valid is None:
        valid = torch.ones(
            target.shape[0], *target.shape[2:], dtype=torch.bool, device=target.device
        )
    m = valid.unsqueeze(1).float()
    n_valid = m.sum().clamp_min(1.0)
    ce = -(target * logp * m).sum() / n_valid
    inter = (p * target * m).sum(dim=(0, 2, 3))
    denom = (p * m).sum(dim=(0, 2, 3)) + (target * m).sum(dim=(0, 2, 3))
    dice = 1.0 - ((2 * inter + eps) / (denom + eps)).mean()
    return ce_weight * ce + dice_weight * dice
