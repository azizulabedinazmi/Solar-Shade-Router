import json
import random
from datetime import UTC, datetime

import numpy as np
import pytest

import solar_shade_router.runlog as rl
from solar_shade_router.runlog import RunLogger
from solar_shade_router.utils import set_seed


def test_set_seed_repeats():
    set_seed(7)
    a = (random.random(), np.random.rand())
    set_seed(7)
    assert (random.random(), np.random.rand()) == a


def test_runlogger_writes_meta_and_metrics(tmp_path):
    lg = RunLogger(tmp_path, "exp", {"a": 1}, seed=3, run_id="r1")
    lg.log(epoch=0, loss=1.0)
    lg.finish({"miou": 0.5})
    d = tmp_path / "exp" / "r1"
    meta = json.loads((d / "meta.json").read_text())
    assert meta["seed"] == 3 and "git_commit" in meta and "hardware" in meta
    assert json.loads((d / "metrics.json").read_text()) == {"miou": 0.5}
    assert len((d / "events.jsonl").read_text().splitlines()) == 1


def test_runlogger_refuses_to_overwrite(tmp_path, monkeypatch):
    fixed = datetime(2026, 1, 1, tzinfo=UTC)

    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed

    monkeypatch.setattr(rl, "datetime", FrozenDatetime)
    RunLogger(tmp_path, "exp", {}, seed=0)
    with pytest.raises(FileExistsError):
        RunLogger(tmp_path, "exp", {}, seed=0)  # same auto id: must not overwrite
    RunLogger(tmp_path, "exp", {}, seed=0, run_id="20260101T000000Z_seed0")  # explicit = resume


def test_git_commit_falls_back_to_code_version_file(tmp_path, monkeypatch):
    import subprocess

    def no_git(*a, **k):
        raise OSError("git not installed")

    monkeypatch.setattr(subprocess, "run", no_git)
    (tmp_path / "CODE_VERSION.txt").write_text("abc1234\n")
    assert rl.git_commit(tmp_path) == "abc1234 (CODE_VERSION.txt)"
