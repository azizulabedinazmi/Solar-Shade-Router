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
    assert meta["kernel_sources"] == [
        f"{kr.USER}/ssr-data-tiles",
        f"{kr.USER}/ssr-data-splits",
    ]
    assert "\"data_prefix\", \"strat_\"" in (d / meta["code_file"]).read_text()
    script = d / meta["code_file"]
    py_compile.compile(str(script), doraise=True)
    text = script.read_text()
    assert "configs/train/segformer_b2_pilot.yaml" in text
    assert "--nproc_per_node=2" in text and "check_gpus.py" in text


def test_data_notebook_is_cpu_only(kr):
    d = kr.stage_notebook("data_tiles", None, None)
    meta = json.loads((d / "kernel-metadata.json").read_text())
    assert meta["enable_gpu"] is False and "machine_shape" not in meta
    assert f"{kr.USER}/ssr-osm-bangladesh-261127" in meta["dataset_sources"]
    py_compile.compile(str(d / meta["code_file"]), doraise=True)


@pytest.mark.parametrize("resume", [None, "20260101T000000Z_seed0"])
def test_spec_line_executes_as_python(kr, resume):
    """Compiling is not enough: v2 on Kaggle failed with NameError 'null'."""
    d = kr.stage_notebook("train", "configs/train/segformer_b2_pilot.yaml", resume)
    text = (d / "ssr-train-segformer-b2-pilot.py").read_text()
    (line,) = [ln for ln in text.splitlines() if ln.startswith("SPEC = ")]
    ns: dict = {}
    exec(line, {}, ns)
    assert ns["SPEC"]["resume"] == resume
    assert ns["SPEC"]["config"] == "configs/train/segformer_b2_pilot.yaml"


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


def test_splits_notebook_is_cpu_and_reads_tiles_output(kr):
    d = kr.stage_notebook("data_splits", None, None)
    meta = json.loads((d / "kernel-metadata.json").read_text())
    assert meta["enable_gpu"] is False
    assert meta["kernel_sources"] == [f"{kr.USER}/ssr-data-tiles"]
    py_compile.compile(str(d / meta["code_file"]), doraise=True)


def test_train_notebook_runs_several_configs(kr):
    cfgs = [
        "configs/train/segformer_b2.yaml",
        "configs/train/unet_r34.yaml",
        "configs/train/deeplabv3plus_r50.yaml",
    ]
    d = kr.stage_notebook("train", cfgs, None, "convergence")
    meta = json.loads((d / "kernel-metadata.json").read_text())
    assert meta["id"].endswith("/ssr-train-convergence")
    text = (d / meta["code_file"]).read_text()
    (line,) = [ln for ln in text.splitlines() if ln.startswith("SPEC = ")]
    ns: dict = {}
    exec(line, {}, ns)
    assert ns["SPEC"]["configs"] == cfgs
    assert "segmentation-models-pytorch==0.6.0" in text
    with pytest.raises(ValueError):
        kr.stage_notebook("train", cfgs, None, None)  # name required for several


def test_all_train_configs_load_and_name_unique():
    import yaml

    names = []
    for f in sorted((ROOT / "configs" / "train").glob("*.yaml")):
        c = yaml.safe_load(f.read_text())
        assert {"name", "seed", "model", "train"} <= set(c), f.name
        names.append(c["name"])
    assert len(names) == len(set(names))


def test_seeds_expand_to_one_run_per_config_and_seed(kr):
    cfgs = ["configs/train/segformer_b2.yaml", "configs/train/unet_r34.yaml"]
    d = kr.stage_notebook("train", cfgs, None, "seeds", [1, 2])
    text = next(d.glob("*.py")).read_text()
    (line,) = [ln for ln in text.splitlines() if ln.startswith("SPEC = ")]
    ns: dict = {}
    exec(line, {}, ns)
    runs = ns["SPEC"]["runs"]
    assert [(r["config"].split("/")[-1], r["seed"]) for r in runs] == [
        ("segformer_b2.yaml", 1),
        ("segformer_b2.yaml", 2),
        ("unet_r34.yaml", 1),
        ("unet_r34.yaml", 2),
    ]
    assert 'cfg["seed"] = r["seed"]' in text


def test_eval_notebook_reads_all_training_outputs(kr):
    d = kr.stage_notebook("eval_h1", None, None)
    meta = json.loads((d / "kernel-metadata.json").read_text())
    assert meta["enable_gpu"] is False
    assert meta["kernel_sources"] == [
        f"{kr.USER}/ssr-data-tiles",
        f"{kr.USER}/ssr-data-splits",
        f"{kr.USER}/ssr-train-convergence",
        f"{kr.USER}/ssr-train-seeds-1-2",
    ]
    text = (d / meta["code_file"]).read_text()
    py_compile.compile(str(d / meta["code_file"]), doraise=True)
    assert "configs/eval/h1_test.yaml" in text and "len(runs) != 9" in text


@pytest.mark.parametrize(
    "nb,kernels,datasets",
    [
        ("zones_data", [], ["ssr-code", "ssr-osm-bangladesh-261127"]),
        (
            "routing",
            ["ssr-zones-data", "ssr-data-splits", "ssr-train-convergence", "ssr-train-seeds-1-2"],
            ["ssr-code"],
        ),
    ],
)
def test_routing_notebooks_are_cpu_with_right_inputs(kr, nb, kernels, datasets):
    d = kr.stage_notebook(nb, None, None)
    meta = json.loads((d / "kernel-metadata.json").read_text())
    assert meta["enable_gpu"] is False
    assert meta["kernel_sources"] == [f"{kr.USER}/{k}" for k in kernels]
    assert meta["dataset_sources"] == [f"{kr.USER}/{k}" for k in datasets]
    py_compile.compile(str(d / meta["code_file"]), doraise=True)


def test_h8_runs_as_its_own_notebook(kr):
    d = kr.stage_notebook("routing", "configs/routing/h8.yaml", None, "h8")
    meta = json.loads((d / "kernel-metadata.json").read_text())
    assert meta["id"].endswith("/ssr-routing-h8")
    text = (d / meta["code_file"]).read_text()
    assert "configs/routing/h8.yaml" in text and "analysis_script" in text


def test_h8_config_matches_preregistration():
    import yaml

    h8 = yaml.safe_load((ROOT / "configs/routing/h8.yaml").read_text())
    main = yaml.safe_load((ROOT / "configs/routing/experiment.yaml").read_text())
    assert h8["od"]["seed"] == 2027 and main["od"]["seed"] == 2026
    assert h8["hours"] == ["17:30"] and h8["variants"] == ["full"]
    assert h8["shadow"] == main["shadow"]  # same shade model as H3 to H6
    assert {k: v for k, v in h8["od"].items() if k != "seed"} == {
        k: v for k, v in main["od"].items() if k != "seed"
    }


def test_h2_training_notebook_uses_h2_data_only(kr):
    d = kr.stage_notebook("train", "configs/train/unet_r34_h2.yaml", None, None, [0, 1, 2])
    meta = json.loads((d / "kernel-metadata.json").read_text())
    assert meta["id"].endswith("/ssr-train-unet-r34-h2")
    assert meta["kernel_sources"] == [f"{kr.USER}/ssr-data-h2"]
    assert meta["machine_shape"] == "NvidiaTeslaT4"


def test_h2_config_matches_protocol():
    import yaml

    h2 = yaml.safe_load((ROOT / "configs/train/unet_r34_h2.yaml").read_text())
    main = yaml.safe_load((ROOT / "configs/train/unet_r34.yaml").read_text())
    assert h2["model"] == main["model"]
    assert h2["train"]["epochs"] * 5 == main["train"]["epochs"]  # same number of steps
    assert {k: v for k, v in h2["train"].items() if k != "epochs"} == {
        k: v for k, v in main["train"].items() if k != "epochs"
    }
    years = yaml.safe_load((ROOT / "configs/data/tiles_h2.yaml").read_text())["years"]
    assert years == [2017, 2018, 2019, 2020, 2021]


def test_eval_h2_notebook_inputs(kr):
    d = kr.stage_notebook("eval_h2", None, None)
    meta = json.loads((d / "kernel-metadata.json").read_text())
    assert meta["enable_gpu"] is False
    assert f"{kr.USER}/ssr-train-unet-r34-h2" in meta["kernel_sources"]
    py_compile.compile(str(d / meta["code_file"]), doraise=True)
