"""Offline checks of the Kaggle staging tool (nothing is sent to Kaggle)."""

import importlib.util
import json
import py_compile
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def kr(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("kaggle_run", ROOT / "scripts" / "kaggle_run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "UP", tmp_path)
    return mod


def test_train_notebook_targets_both_t4_gpus(kr):
    d = kr.stage_notebook("train", "configs/train/segformer_b2_pilot.yaml", None)
    meta = json.loads((d / "kernel-metadata.json").read_text())
    assert meta["id"].endswith("/ssr-train-segformer-b2-pilot")
    assert meta["enable_gpu"] is True and meta["machine_shape"] == "NvidiaTeslaT4"
    assert meta["is_private"] is True
    assert meta["kernel_sources"] == [f"{kr.USER}/ssr-data-tiles"]
    script = d / meta["code_file"]
    py_compile.compile(str(script), doraise=True)
    text = script.read_text()
    assert '"config": "configs/train/segformer_b2_pilot.yaml"' in text
    assert "--nproc_per_node=2" in text and "check_gpus.py" in text


def test_data_notebook_is_cpu_only(kr):
    d = kr.stage_notebook("data_tiles", None, None)
    meta = json.loads((d / "kernel-metadata.json").read_text())
    assert meta["enable_gpu"] is False and "machine_shape" not in meta
    assert f"{kr.USER}/ssr-osm-bangladesh-261127" in meta["dataset_sources"]
    py_compile.compile(str(d / meta["code_file"]), doraise=True)


def test_code_snapshot_contains_package_and_version(kr):
    d = kr.stage_code()
    with tarfile.open(d / "ssr_code.tar") as tf:
        names = set(tf.getnames())
    for must in [
        "ssr/pyproject.toml",
        "ssr/CODE_VERSION.txt",
        "ssr/src/solar_shade_router/shadow.py",
        "ssr/scripts/train.py",
        "ssr/configs/train/segformer_b2_pilot.yaml",
        "ssr/resources/boundaries/geoBoundaries-BGD-ADM1.geojson",
    ]:
        assert must in names
    assert not any("__pycache__" in n for n in names)
    meta = json.loads((d / "dataset-metadata.json").read_text())
    assert meta["licenses"] == [{"name": "other"}]
