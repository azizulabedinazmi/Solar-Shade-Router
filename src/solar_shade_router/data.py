"""Training tiles.

Real tiles (built in Phase 4) are .npz files with:
  image  float32 (C, H, W)  Sentinel-2 bands + NDVI, normalised
  target float32 (K, H, W)  class fractions, sum to 1 where valid
  valid  bool    (H, W)     False for clouds / no-data
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class TileDataset(Dataset):
    def __init__(self, tile_dir: str | Path, split_file: str | Path | None = None) -> None:
        tile_dir = Path(tile_dir)
        if split_file is not None:
            names = Path(split_file).read_text().split()
            self.files = [tile_dir / n for n in names]
        else:
            self.files = sorted(tile_dir.glob("*.npz"))
        if not self.files:
            raise FileNotFoundError(f"No tiles found in {tile_dir}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int):
        z = np.load(self.files[i])
        return (
            torch.from_numpy(z["image"]),
            torch.from_numpy(z["target"]),
            torch.from_numpy(z["valid"]),
        )


class SyntheticTiles(Dataset):
    """Random but learnable tiles for testing the training loop and multi-GPU setup.

    The target class depends on the first image channel, so loss should fall.
    Never used for any reported result.
    """

    def __init__(self, n: int, channels: int, classes: int, size: int, seed: int = 0) -> None:
        self.n, self.c, self.k, self.size, self.seed = n, channels, classes, size, seed

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int):
        g = torch.Generator().manual_seed(self.seed * 100_003 + i)
        image = torch.randn(self.c, self.size, self.size, generator=g)
        bins = torch.bucketize(image[0], torch.linspace(-1, 1, self.k - 1))
        target = torch.nn.functional.one_hot(bins, self.k).permute(2, 0, 1).float()
        valid = torch.ones(self.size, self.size, dtype=torch.bool)
        return image, target, valid
