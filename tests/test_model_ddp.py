"""Model, loss and two-process DDP tests. Run on CPU with the gloo backend, so the
multi-GPU code path (sampler split, gradient averaging, per-rank counts) is
checked without a GPU. The NCCL/GPU path is checked on Kaggle by check_gpus.py."""

import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from solar_shade_router.losses import soft_ce_dice_loss  # noqa: E402
from solar_shade_router.metrics import iou_from_confusion, update_confusion  # noqa: E402
from solar_shade_router.models import build_segformer  # noqa: E402

TINY = {"hidden_sizes": [16, 32, 64, 128], "depths": [1, 1, 1, 1], "decoder_hidden_size": 64}
ROOT = Path(__file__).resolve().parents[1]


def test_widened_segformer_forward_and_backward():
    model = build_segformer(11, 4, pretrained=None, config_overrides=TINY)
    x = torch.randn(2, 11, 64, 64)
    logits = model(pixel_values=x).logits
    assert logits.shape == (2, 4, 16, 16)  # SegFormer predicts at 1/4 resolution
    target = torch.softmax(torch.randn(2, 4, 64, 64), 1)
    loss = soft_ce_dice_loss(logits, target)
    loss.backward()
    assert torch.isfinite(loss)


def test_widening_keeps_rgb_mean_response():
    """With a constant input, the widened conv should give the same output as the
    original 3-channel conv, because weights are mean-initialised and rescaled."""
    m3 = build_segformer(3, 4, pretrained=None, config_overrides=TINY)
    conv3 = next(c for c in m3.modules() if isinstance(c, torch.nn.Conv2d))
    m11 = build_segformer(3, 4, pretrained=None, config_overrides=TINY)
    m11.load_state_dict(m3.state_dict())
    from solar_shade_router.models import widen_input_channels

    widen_input_channels(m11, 11)
    conv11 = next(c for c in m11.modules() if isinstance(c, torch.nn.Conv2d))
    assert conv11.in_channels == 11
    y3 = conv3(torch.ones(1, 3, 16, 16))
    y11 = conv11(torch.ones(1, 11, 16, 16))
    w = conv3.weight
    # Equal only if the 3 RGB filters are identical; in general compare to the mean filter
    mean_conv = torch.nn.functional.conv2d(
        torch.ones(1, 3, 16, 16),
        w.mean(1, keepdim=True).repeat(1, 3, 1, 1),
        conv3.bias,
        stride=conv3.stride,
        padding=conv3.padding,
    )
    assert torch.allclose(y11, mean_conv, atol=1e-5)
    assert y3.shape == y11.shape


def test_iou_perfect_prediction():
    t = torch.nn.functional.one_hot(torch.randint(0, 4, (2, 8, 8)), 4).permute(0, 3, 1, 2).float()
    conf = update_confusion(
        torch.zeros(4, 4, dtype=torch.float64), t * 10, t, torch.ones(2, 8, 8, dtype=torch.bool)
    )
    assert iou_from_confusion(conf)["miou"] == pytest.approx(1.0)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_two_process_training_splits_work(tmp_path):
    """Launch train.py with torchrun --nproc_per_node=2 on CPU and check that both
    ranks processed samples in every epoch."""
    import json

    cfg = (ROOT / "configs" / "train" / "smoke.yaml").read_text()
    cfg = cfg.replace("results_dir: results", f"results_dir: {tmp_path.as_posix()}/results")
    cfg = cfg.replace("checkpoint_dir: checkpoints", f"checkpoint_dir: {tmp_path.as_posix()}/ckpt")
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(cfg)
    # Start the 2 ranks directly with the same env vars torchrun would set.
    # (torchrun's own launcher is unreliable on Windows; on Kaggle we use torchrun.)
    base = dict(
        os.environ,
        PYTHONPATH=str(ROOT / "src"),
        USE_LIBUV="0",
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(_free_port()),
        WORLD_SIZE="2",
    )
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "train.py"),
        "--config",
        str(cfg_path),
        "--allow-fewer-gpus",
    ]
    procs = [
        subprocess.Popen(
            cmd,
            env=dict(base, RANK=str(r), LOCAL_RANK=str(r)),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for r in range(2)
    ]
    outs = [p.communicate(timeout=300)[0] for p in procs]
    assert all(p.returncode == 0 for p in procs), "\n".join(o[-3000:] for o in outs)
    events = list((tmp_path / "results" / "smoke_train").glob("*/events.jsonl"))
    assert len(events) == 1
    rows = [json.loads(line) for line in events[0].read_text().splitlines()]
    assert len(rows) == 2  # 2 epochs
    for row in rows:
        assert row["world_size"] == 2
        assert len(row["samples_per_rank"]) == 2 and min(row["samples_per_rank"]) > 0


def test_wall_limit_stop_then_resume_redoes_epoch(tmp_path):
    import json

    cfg = (ROOT / "configs" / "train" / "smoke.yaml").read_text()
    cfg = cfg.replace("results_dir: results", f"results_dir: {tmp_path.as_posix()}/results")
    cfg = cfg.replace("checkpoint_dir: checkpoints", f"checkpoint_dir: {tmp_path.as_posix()}/ckpt")
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(cfg)
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    base = [
        sys.executable,
        str(ROOT / "scripts" / "train.py"),
        "--config",
        str(cfg_path),
        "--allow-fewer-gpus",
    ]
    r = subprocess.run(base + ["--max-wall-hours", "0"], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    (run_dir,) = (tmp_path / "results" / "smoke_train").iterdir()
    assert json.loads((run_dir / "metrics.json").read_text())["stopped_at_wall_limit"] is True
    r = subprocess.run(base + ["--resume", run_dir.name], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    epochs = [json.loads(x)["epoch"] for x in (run_dir / "events.jsonl").read_text().splitlines()]
    assert epochs == [0, 0, 1]  # interrupted epoch 0 is redone, then epoch 1
    assert json.loads((run_dir / "metrics.json").read_text())["finished"] is True


@pytest.mark.parametrize("arch,encoder", [("unet", "resnet18"), ("deeplabv3plus", "resnet18")])
def test_baselines_build_widen_and_train_step(arch, encoder):
    pytest.importorskip("segmentation_models_pytorch")
    from solar_shade_router.models import build_model

    m = build_model(
        {"arch": arch, "encoder": encoder, "channels": 11, "classes": 4, "pretrained": None}
    )
    first = next(c for c in m.modules() if isinstance(c, torch.nn.Conv2d))
    assert first.in_channels == 11
    # same initialisation rule as SegFormer: every input channel gets the same filter
    assert torch.allclose(first.weight[:, 0], first.weight[:, 10])
    x = torch.randn(2, 11, 64, 64)
    logits = m(pixel_values=x).logits
    assert logits.shape == (2, 4, 64, 64)
    loss = soft_ce_dice_loss(logits, torch.softmax(torch.randn(2, 4, 64, 64), 1))
    loss.backward()
    assert torch.isfinite(loss)


def test_unknown_arch_is_rejected():
    from solar_shade_router.models import build_model

    with pytest.raises(ValueError):
        build_model({"arch": "nope", "channels": 11, "classes": 4})


def test_segformer_without_weights_matches_b2_architecture():
    """Evaluation builds the trained architecture without downloading weights."""
    from solar_shade_router.models import build_model

    cfg = {"arch": "segformer", "channels": 11, "classes": 4, "pretrained": "nvidia/mit-b2"}
    try:
        m = build_model(cfg, load_weights=False)
    except OSError:
        pytest.skip("no network for the config file")
    assert m.config.hidden_sizes == [64, 128, 320, 512]  # B2 sizes, not the B0 default
    assert m.config.num_channels == 11
