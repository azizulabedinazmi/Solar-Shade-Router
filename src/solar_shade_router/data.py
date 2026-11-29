"""Training tiles.

Real tiles (built in Phase 4) are .npz files with:
  image  float32 (C, H, W)  Sentinel-2 bands + NDVI, normalised
  target float32 (K, H, W)  class fractions, sum to 1 where valid
  valid  bool    (H, W)     False for clouds / no-data
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class TileDataset(Dataset):
    """Tiles from build_tiles.py.

    norm_stats: json with per-channel mean/std computed on TRAIN tiles only.
    augment: random flips and 90-degree rotations (land cover has no preferred
    orientation at 10 m), used for training only.
    """

    def __init__(
        self,
        tile_dir: str | Path,
        split_file: str | Path | None = None,
        norm_stats: str | Path | None = None,
        augment: bool = False,
    ) -> None:
        tile_dir = Path(tile_dir)
        if split_file is not None:
            names = Path(split_file).read_text().split()
            self.files = [tile_dir / n for n in names]
        else:
            self.files = sorted(tile_dir.glob("*.npz"))
        if not self.files:
            raise FileNotFoundError(f"No tiles found in {tile_dir}")
        self.mean = self.std = None
        if norm_stats is not None:
            st = json.loads(Path(norm_stats).read_text())
            self.mean = torch.tensor(st["mean"], dtype=torch.float32)[:, None, None]
            self.std = torch.tensor(st["std"], dtype=torch.float32)[:, None, None]
        self.augment = augment

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int):
        z = np.load(self.files[i])
        image = torch.from_numpy(z["image"].astype(np.float32))
        target = torch.from_numpy(z["target"].astype(np.float32))
        valid = torch.from_numpy(z["valid"])
        if self.mean is not None:
            image = (image - self.mean) / self.std
        image = image * valid  # invalid pixels -> 0 after normalisation
        if self.augment:
            # torch RNG: seeded differently per DataLoader worker and per DDP rank
            k = int(torch.randint(4, (1,)))
            image, target, valid = (
                torch.rot90(t, k, dims=(-2, -1)) for t in (image, target, valid)
            )
            if bool(torch.rand(1) < 0.5):
                image, target, valid = (torch.flip(t, dims=(-1,)) for t in (image, target, valid))
        return image.contiguous(), target.contiguous(), valid.contiguous()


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


class DistributedWeightedSampler(torch.utils.data.Sampler):
    """Weighted sampling with replacement that works with DDP (several GPUs).

    Every rank draws the SAME weighted sequence for a given epoch (same seed), then
    takes every world_size-th index starting at its rank, so the GPUs see different
    samples and together see the whole draw once. Call set_epoch() each epoch, like
    DistributedSampler.
    """

    def __init__(
        self,
        weights,
        num_replicas: int = 1,
        rank: int = 0,
        num_samples: int | None = None,
        seed: int = 0,
    ) -> None:
        self.weights = torch.as_tensor(weights, dtype=torch.double)
        if (self.weights < 0).any() or self.weights.sum() <= 0:
            raise ValueError("weights must be non-negative with a positive sum")
        self.num_replicas, self.rank, self.seed = num_replicas, rank, seed
        total = num_samples or len(self.weights)
        self.per_rank = -(-total // num_replicas)  # ceil
        self.total = self.per_rank * num_replicas
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        idx = torch.multinomial(self.weights, self.total, replacement=True, generator=g)
        return iter(idx[self.rank : self.total : self.num_replicas].tolist())

    def __len__(self) -> int:
        return self.per_rank


def load_sample_weights(csv_path: str | Path, files: list[Path]) -> list[float]:
    """Weights for `files` (in order) from a csv with columns tile, sample_weight."""
    import csv

    with open(csv_path, newline="") as f:
        w = {row["tile"]: float(row["sample_weight"]) for row in csv.DictReader(f)}
    missing = [p.name for p in files if p.name not in w]
    if missing:
        raise KeyError(f"no sample weight for {len(missing)} tiles, e.g. {missing[:3]}")
    return [w[p.name] for p in files]
