"""Per-run logging: every run gets its own folder that is never overwritten.

A run folder holds:
  config.yaml   the exact config used
  meta.json     seed, git commit, timestamp, hardware, library versions
  metrics.json  final metrics (written by finish())
  events.jsonl  one JSON line per logged step or epoch
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml


def git_commit(repo_dir: str | Path = ".") -> str:
    """Return the current commit hash, with '-dirty' if there are uncommitted changes."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_dir, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=repo_dir, capture_output=True, text=True
        ).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        # No git (e.g. the Kaggle code snapshot): use CODE_VERSION.txt, which
        # scripts/kaggle_run.py writes into the snapshot root.
        for root in (Path(repo_dir), Path(__file__).resolve().parents[2]):
            f = root / "CODE_VERSION.txt"
            if f.exists():
                return f.read_text().strip() + " (CODE_VERSION.txt)"
        return "unknown"


def hardware_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except ImportError:
        info["torch"] = None
    return info


class RunLogger:
    def __init__(
        self,
        results_dir: str | Path,
        name: str,
        config: dict[str, Any],
        seed: int,
        run_id: str | None = None,
        enabled: bool = True,
    ) -> None:
        """Create results/<name>/<run_id>/. Refuses to reuse an existing folder
        unless run_id is given explicitly (used when resuming a killed session)."""
        self.enabled = enabled
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        self.run_id = run_id or f"{stamp}_seed{seed}"
        self.dir = Path(results_dir) / name / self.run_id
        if not enabled:
            return
        resuming = run_id is not None and self.dir.exists()
        if self.dir.exists() and not resuming:
            raise FileExistsError(f"Run folder already exists, not overwriting: {self.dir}")
        self.dir.mkdir(parents=True, exist_ok=True)
        if not resuming:
            (self.dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
            meta = {
                "seed": seed,
                "git_commit": git_commit(),
                "started_utc": stamp,
                "hardware": hardware_info(),
            }
            (self.dir / "meta.json").write_text(json.dumps(meta, indent=2))

    def log(self, **values: Any) -> None:
        if not self.enabled:
            return
        values["time_utc"] = datetime.now(UTC).isoformat()
        with open(self.dir / "events.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(values) + "\n")

    def finish(self, metrics: dict[str, Any]) -> Path:
        if self.enabled:
            (self.dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
        return self.dir
