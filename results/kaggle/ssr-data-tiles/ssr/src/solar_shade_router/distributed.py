"""Multi-GPU helpers for Kaggle 2x T4 (PyTorch DistributedDataParallel).

Launch with:  torchrun --standalone --nproc_per_node=2 scripts/train.py ...
torchrun starts one process per GPU and sets RANK, LOCAL_RANK and WORLD_SIZE.
Each process drives one GPU, gets a different slice of the data
(DistributedSampler), and DDP averages gradients across GPUs after every
backward pass, so both GPUs train the same model together.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass
class DistInfo:
    rank: int
    local_rank: int
    world_size: int
    device: torch.device

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def require_gpus(n: int) -> None:
    """Fail fast if fewer than n GPUs are visible (e.g. Kaggle accelerator not set to T4 x2)."""
    found = torch.cuda.device_count()
    if found < n:
        raise RuntimeError(
            f"Expected {n} GPUs but found {found}. On Kaggle set Accelerator to "
            "'GPU T4 x2', or pass --allow-fewer-gpus for a CPU/single-GPU test."
        )


def init_distributed() -> DistInfo:
    """Initialise the process group if launched by torchrun, else run single-process."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        backend = "nccl"
    else:
        device = torch.device("cpu")
        backend = "gloo"
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend=backend)
    return DistInfo(rank, local_rank, world_size, device)


def all_reduce_sum(value: float, info: DistInfo) -> float:
    t = torch.tensor([value], dtype=torch.float64, device=info.device)
    if info.world_size > 1:
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return float(t.item())


def gather_per_rank(value: float, info: DistInfo) -> list[float]:
    """Every rank's value, in rank order. Used to prove each GPU did its share."""
    t = torch.tensor([value], dtype=torch.float64, device=info.device)
    if info.world_size == 1:
        return [float(t.item())]
    out = [torch.zeros_like(t) for _ in range(info.world_size)]
    dist.all_gather(out, t)
    return [float(x.item()) for x in out]


def cleanup() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()
