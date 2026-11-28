"""Segmentation metrics from a confusion matrix (hard labels = argmax of fractions)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def update_confusion(
    conf: torch.Tensor, logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor
) -> torch.Tensor:
    """Add one batch to conf (K, K), rows = true class, cols = predicted class."""
    k = conf.shape[0]
    if logits.shape[-2:] != target.shape[-2:]:
        logits = F.interpolate(logits, size=target.shape[-2:], mode="bilinear", align_corners=False)
    pred = logits.argmax(1)[valid]
    true = target.argmax(1)[valid]
    conf += torch.bincount(true * k + pred, minlength=k * k).reshape(k, k).to(conf.dtype)
    return conf


def iou_from_confusion(conf: torch.Tensor) -> dict[str, object]:
    conf = conf.double()
    tp = conf.diag()
    denom = conf.sum(0) + conf.sum(1) - tp
    iou = torch.where(denom > 0, tp / denom.clamp_min(1), torch.full_like(tp, float("nan")))
    return {"per_class_iou": iou.tolist(), "miou": float(torch.nanmean(iou))}
