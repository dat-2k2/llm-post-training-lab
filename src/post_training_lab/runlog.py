"""Everything a run writes about itself: config copy, environment, duration, results."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import time
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

PACKAGES = ("torch", "transformers", "trl", "peft", "datasets", "accelerate", "bitsandbytes")


def read_jsonl(path: str | Path) -> list[dict]:
    # Not splitlines(): it also breaks on U+2028 and similar characters inside JSON strings.
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def read_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def use_one_gpu() -> None:
    """Kaggle's "T4 x2" would make Trainer use DataParallel. Call before importing torch."""
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def environment() -> dict:
    import torch

    cuda = torch.cuda.is_available()
    dirty = _git(
        "status", "--porcelain", "--untracked-files=no", "--", ".", ":!results", ":!README.md"
    )
    return {
        "device": torch.cuda.get_device_name(0) if cuda else "cpu",
        "cuda": torch.version.cuda if cuda else None,
        "python": platform.python_version(),
        "packages": {name: metadata.version(name) for name in PACKAGES},
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": None if dirty is None else bool(dirty),
    }


class RunLog:
    """Context manager that writes ``run.json`` only when the run finishes without an error."""

    def __init__(self, result_dir: str | Path, config_path: str | Path):
        self.dir = Path(result_dir)
        self.config_path = Path(config_path)
        self.info: dict = {}

    def __enter__(self) -> RunLog:
        self.dir.mkdir(parents=True, exist_ok=True)
        # A failed re-run must not leave the previous run's record looking current.
        (self.dir / "run.json").unlink(missing_ok=True)
        shutil.copyfile(self.config_path, self.dir / "config.yaml")
        self.started, self._t0 = datetime.now(UTC).isoformat(timespec="seconds"), time.monotonic()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            write_json(
                self.dir / "run.json",
                {
                    "started_utc": self.started,
                    "wall_minutes": round((time.monotonic() - self._t0) / 60, 2),
                    **self.info,
                    "environment": environment(),
                },
            )
