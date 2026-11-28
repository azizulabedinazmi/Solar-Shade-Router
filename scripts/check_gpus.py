"""Two-minute check that both Kaggle GPUs work together before any long run.

    torchrun --standalone --nproc_per_node=2 scripts/check_gpus.py

Each process does a matrix-multiply workload on its own GPU, then the processes
exchange results over NCCL. Passes only if 2 ranks ran on 2 different GPUs
and both did their work.
"""

from __future__ import annotations

import time

import torch

from solar_shade_router import distributed as D


def main() -> None:
    D.require_gpus(2)
    info = D.init_distributed()
    if info.world_size != 2:
        raise SystemExit(
            f"world_size={info.world_size}. Launch with torchrun --nproc_per_node=2, not python."
        )
    name = torch.cuda.get_device_name(info.device)
    x = torch.randn(4096, 4096, device=info.device, dtype=torch.float16)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(50):
        x = (x @ x).clamp_(-1, 1)
    torch.cuda.synchronize()
    seconds = time.time() - t0
    tflops = 50 * 2 * 4096**3 / seconds / 1e12

    devices = D.gather_per_rank(float(info.device.index), info)
    speeds = D.gather_per_rank(tflops, info)
    total = D.all_reduce_sum(1.0, info)
    if info.is_main:
        print(f"ranks={int(total)} devices={devices} fp16 TFLOPS per GPU={speeds}")
        assert sorted(devices) == [0.0, 1.0], "both ranks must be on different GPUs"
        assert all(s > 0 for s in speeds)
        print(f"OK: both GPUs ({name}) computed and communicated over NCCL.")
    D.cleanup()


if __name__ == "__main__":
    main()
