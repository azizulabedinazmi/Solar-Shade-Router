"""SegFormer (Xie et al. 2021, arXiv:2105.15203) for multispectral Sentinel-2 input.

Pretrained SegFormer expects 3 RGB channels; we feed 11 (10 bands + NDVI).
widen_input_channels() swaps the first convolution for one with more input
channels. Its weights for every channel start as the mean of the pretrained
RGB weights, scaled by 3/C so the layer's output size stays about the same.
That keeps the pretrained features useful instead of starting from scratch.
"""

from __future__ import annotations

import torch
from torch import nn
from transformers import SegformerConfig, SegformerForSemanticSegmentation


def _find_input_conv(model: nn.Module) -> tuple[nn.Module, str, nn.Conv2d]:
    """Return (parent, attribute name, conv) for the first conv that reads the image.

    Found by search rather than a fixed path because the module layout differs
    between transformers versions (e.g. 'encoder.patch_embeddings.0.proj' in 4.x
    and 'stages.0.patch_embeddings.proj' in 5.x).
    """
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Conv2d) and mod.in_channels == 3:
            parent_name, _, attr = name.rpartition(".")
            return model.get_submodule(parent_name), attr, mod
    raise RuntimeError("No 3-channel input convolution found")


def widen_input_channels(model: SegformerForSemanticSegmentation, channels: int) -> None:
    parent, attr, old = _find_input_conv(model)
    new = nn.Conv2d(
        channels,
        old.out_channels,
        kernel_size=old.kernel_size,
        stride=old.stride,
        padding=old.padding,
        bias=old.bias is not None,
    )
    with torch.no_grad():
        mean_w = old.weight.mean(dim=1, keepdim=True)  # (out, 1, kh, kw)
        new.weight.copy_(mean_w.repeat(1, channels, 1, 1) * (3.0 / channels))
        if old.bias is not None:
            new.bias.copy_(old.bias)
    setattr(parent, attr, new)
    model.config.num_channels = channels


def build_segformer(
    num_channels: int,
    num_labels: int,
    pretrained: str | None = "nvidia/mit-b2",
    config_overrides: dict | None = None,
) -> SegformerForSemanticSegmentation:
    """pretrained=None builds a randomly initialised model (used in offline tests)."""
    if pretrained:
        model = SegformerForSemanticSegmentation.from_pretrained(
            pretrained, num_labels=num_labels, ignore_mismatched_sizes=True
        )
    else:
        cfg = SegformerConfig(num_labels=num_labels, **(config_overrides or {}))
        model = SegformerForSemanticSegmentation(cfg)
    if num_channels != 3:
        widen_input_channels(model, num_channels)
    return model
