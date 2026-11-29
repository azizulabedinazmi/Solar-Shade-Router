"""Apply trained segmentation checkpoints to a whole area (e.g. a routing zone)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from .models import build_model


def load_checkpoint_model(run_dir: Path, ckpt_roots: list[Path], device) -> torch.nn.Module:
    """Model of a training run (results/<name>/<run_id>) with its best.pt weights."""
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    hits = [r / cfg["name"] / run_dir.name / "best.pt" for r in ckpt_roots]
    hits = [h for h in hits if h.exists()]
    if len(hits) != 1:
        raise FileNotFoundError(f"expected one best.pt for {run_dir.name}, found {hits}")
    state = torch.load(hits[0], map_location="cpu", weights_only=False)
    model = build_model(cfg["model"], load_weights=False)
    model.load_state_dict(state["model"])
    return model.to(device).eval()


@torch.no_grad()
def ensemble_probs(
    models: list[torch.nn.Module], image: np.ndarray, norm_stats: Path, device
) -> np.ndarray:
    """Mean softmax over models for an (11, H, W) image prepared like the training tiles:
    NaN -> 0, then per-channel normalisation (train stats), invalid pixels -> 0.
    The image is zero-padded to a multiple of 32 and the result cropped back."""
    st = json.loads(Path(norm_stats).read_text())
    mean = torch.tensor(st["mean"], dtype=torch.float32)[:, None, None]
    std = torch.tensor(st["std"], dtype=torch.float32)[:, None, None]
    valid = torch.from_numpy(np.isfinite(image).all(0))
    x = torch.from_numpy(np.nan_to_num(image, nan=0.0).astype(np.float32))
    x = ((x - mean) / std) * valid
    h, w = x.shape[-2:]
    ph, pw = (-h) % 32, (-w) % 32
    x = F.pad(x, (0, pw, 0, ph)).unsqueeze(0).to(device)
    probs = 0
    for m in models:
        logits = m(pixel_values=x).logits
        if logits.shape[-2:] != x.shape[-2:]:
            logits = F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
        probs = probs + torch.softmax(logits, 1)
    probs = (probs / len(models))[0, :, :h, :w].cpu().numpy()
    probs[:, ~valid.numpy()] = np.nan
    return probs
