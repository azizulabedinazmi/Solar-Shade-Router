"""Train SegFormer on land-cover tiles with both Kaggle T4 GPUs.

Kaggle (Accelerator = GPU T4 x2):
    torchrun --standalone --nproc_per_node=2 scripts/train.py --config \
        configs/train/segformer_b2.yaml

Resume after a session ended (same run folder, continues from last epoch):
    torchrun --standalone --nproc_per_node=2 scripts/train.py --config ... --resume RUN_ID

Local CPU test (no GPU):
    python scripts/train.py --config configs/train/smoke.yaml --allow-fewer-gpus

How both GPUs share the work: torchrun starts 2 processes, one per GPU.
DistributedSampler gives each process a different half of every epoch, and DDP
averages gradients after each backward pass so both copies of the model stay
identical. At the end of each epoch every rank reports how many samples it
processed; training aborts if any GPU processed none.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from solar_shade_router import distributed as D
from solar_shade_router.data import (
    DistributedWeightedSampler,
    SyntheticTiles,
    TileDataset,
    load_sample_weights,
)
from solar_shade_router.losses import soft_ce_dice_loss
from solar_shade_router.metrics import iou_from_confusion, update_confusion
from solar_shade_router.models import build_segformer
from solar_shade_router.runlog import RunLogger
from solar_shade_router.utils import set_seed


def make_datasets(cfg: dict):
    d = cfg["data"]
    if d.get("synthetic"):
        s, m = d["synthetic"], cfg["model"]
        return (
            SyntheticTiles(s["n_train"], m["channels"], m["classes"], s["size"], seed=1),
            SyntheticTiles(s["n_val"], m["channels"], m["classes"], s["size"], seed=2),
        )
    stats = d.get("norm_stats")
    return (
        TileDataset(d["tile_dir"], d["train_split"], stats, augment=True),
        TileDataset(d["tile_dir"], d["val_split"], stats, augment=False),
    )


def stop_requested(start: float, max_hours: float, info: D.DistInfo) -> bool:
    """True on every rank if any rank is past the wall-clock limit (ranks must agree)."""
    over = 1.0 if (time.time() - start) / 3600.0 > max_hours else 0.0
    return D.all_reduce_sum(over, info) > 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", default=None, help="run id to resume")
    ap.add_argument("--allow-fewer-gpus", action="store_true")
    ap.add_argument("--max-wall-hours", type=float, default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    tc = cfg["train"]
    max_hours = (
        args.max_wall_hours if args.max_wall_hours is not None else tc.get("max_wall_hours", 10.0)
    )
    start = time.time()

    if not args.allow_fewer_gpus:
        D.require_gpus(cfg.get("expected_gpus", 2))
    info = D.init_distributed()
    set_seed(cfg["seed"] + info.rank)  # different augmentation stream per rank

    logger = RunLogger(
        cfg.get("results_dir", "results"),
        cfg["name"],
        cfg,
        cfg["seed"],
        run_id=args.resume,
        enabled=info.is_main,
    )
    ckpt_dir = Path(cfg.get("checkpoint_dir", "checkpoints")) / cfg["name"] / logger.run_id
    if info.is_main:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    m = cfg["model"]
    model = build_segformer(
        m["channels"], m["classes"], m.get("pretrained"), m.get("config_overrides")
    ).to(info.device)
    if info.world_size > 1:
        model = DDP(model, device_ids=[info.local_rank] if info.device.type == "cuda" else None)
    core = model.module if isinstance(model, DDP) else model

    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    use_amp = info.device.type == "cuda" and tc.get("amp", True)  # T4: fp16 (no bf16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    train_ds, val_ds = make_datasets(cfg)
    weights_csv = cfg["data"].get("sample_weights")
    if weights_csv:
        # Oversampling (e.g. dense-city tiles x3), same draw on every GPU, split by rank
        train_sampler = DistributedWeightedSampler(
            load_sample_weights(weights_csv, train_ds.files),
            num_replicas=info.world_size,
            rank=info.rank,
            seed=cfg["seed"],
        )
    else:
        train_sampler = DistributedSampler(
            train_ds, num_replicas=info.world_size, rank=info.rank, shuffle=True, seed=cfg["seed"]
        )
    val_sampler = DistributedSampler(
        val_ds, num_replicas=info.world_size, rank=info.rank, shuffle=False
    )
    loader_kw = dict(
        batch_size=tc["batch_size_per_gpu"],
        num_workers=tc.get("num_workers", 2),
        pin_memory=info.device.type == "cuda",
    )
    train_dl = DataLoader(train_ds, sampler=train_sampler, drop_last=True, **loader_kw)
    val_dl = DataLoader(val_ds, sampler=val_sampler, **loader_kw)
    # "poly" LR schedule with factor 1.0, as in SegFormer (Xie et al. 2021, section 4.1):
    # lr_t = lr_0 * (1 - t / T) ** power, T = total optimizer steps
    total_steps = max(1, tc["epochs"] * len(train_dl))
    power = tc.get("poly_power", 1.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda step: max(0.0, 1.0 - step / total_steps) ** power
    )

    start_epoch, best_miou = 0, -1.0
    last = ckpt_dir / "last.pt"
    if args.resume:
        if not last.exists():
            raise FileNotFoundError(f"No checkpoint to resume at {last}")
        state = torch.load(last, map_location=info.device, weights_only=False)
        core.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        sched.load_state_dict(state["scheduler"])
        start_epoch, best_miou = state["epoch"] + 1, state["best_miou"]

    k = m["classes"]
    stopped_early = False
    epoch = start_epoch - 1
    for epoch in range(start_epoch, tc["epochs"]):
        train_sampler.set_epoch(epoch)
        model.train()
        seen, loss_sum = 0, 0.0
        for image, target, valid in train_dl:
            image = image.to(info.device, non_blocking=True)
            target = target.to(info.device, non_blocking=True)
            valid = valid.to(info.device, non_blocking=True)
            with torch.autocast(info.device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(pixel_values=image).logits
            loss = soft_ce_dice_loss(logits, target, valid)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            seen += image.shape[0]
            loss_sum += float(loss.detach()) * image.shape[0]
            if stop_requested(start, max_hours, info):
                stopped_early = True
                break

        # Proof that every GPU did its share of this epoch
        per_rank_samples = D.gather_per_rank(float(seen), info)
        if min(per_rank_samples) == 0 and not stopped_early:
            raise RuntimeError(f"A GPU processed no samples this epoch: {per_rank_samples}")
        train_loss = D.all_reduce_sum(loss_sum, info) / max(1.0, sum(per_rank_samples))

        model.eval()
        conf = torch.zeros(k, k, dtype=torch.float64, device=info.device)
        with torch.no_grad():
            for image, target, valid in val_dl:
                image, target = image.to(info.device), target.to(info.device)
                valid = valid.to(info.device)
                with torch.autocast(info.device.type, dtype=torch.float16, enabled=use_amp):
                    logits = model(pixel_values=image).logits
                update_confusion(conf, logits.float(), target, valid)
        if info.world_size > 1:
            torch.distributed.all_reduce(conf)
        val = iou_from_confusion(conf)

        if info.is_main:
            mem = (
                torch.cuda.max_memory_allocated(info.device) / 2**30
                if info.device.type == "cuda"
                else 0.0
            )
            logger.log(
                epoch=epoch,
                train_loss=train_loss,
                lr=sched.get_last_lr()[0],
                val_miou=val["miou"],
                val_per_class_iou=val["per_class_iou"],
                samples_per_rank=per_rank_samples,
                world_size=info.world_size,
                rank0_peak_mem_gib=round(mem, 3),
                elapsed_h=round((time.time() - start) / 3600, 4),
            )
            print(
                f"epoch {epoch} loss {train_loss:.4f} val mIoU {val['miou']:.4f} "
                f"samples per GPU {per_rank_samples}",
                flush=True,
            )
            state = {
                "model": core.state_dict(),
                "optimizer": opt.state_dict(),
                "scaler": scaler.state_dict(),
                "scheduler": sched.state_dict(),
                # An epoch cut short by the wall clock is not complete, so resume redoes it
                "epoch": epoch - 1 if stopped_early else epoch,
                "best_miou": max(best_miou, val["miou"]),
                "config": cfg,
            }
            torch.save(state, last)
            if val["miou"] > best_miou:
                torch.save(state, ckpt_dir / "best.pt")
        best_miou = max(best_miou, val["miou"])
        if stopped_early:
            break

    if info.is_main:
        logger.finish(
            {
                "best_val_miou": best_miou,
                "last_epoch": epoch,
                "finished": not stopped_early and epoch == tc["epochs"] - 1,
                "stopped_at_wall_limit": stopped_early,
                "checkpoint_dir": str(ckpt_dir),
            }
        )
        if stopped_early:
            print(f"Wall-clock limit reached. Resume with --resume {logger.run_id}", flush=True)
    D.cleanup()


if __name__ == "__main__":
    main()
