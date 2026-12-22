"""YAML run configs with strict section checking, so a typo fails instead of being ignored."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path, required: set[str], optional: set[str] = frozenset()) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    missing, unknown = required - cfg.keys(), cfg.keys() - required - optional
    if missing or unknown:
        raise ValueError(f"{path}: missing keys {sorted(missing)}, unknown keys {sorted(unknown)}")
    return cfg


def config_parser(description: str, default: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", required=default is None, default=default, help="YAML config")
    return parser


def limited(rows: list[Any], limit: int | None) -> list[Any]:
    """First ``limit`` rows, or all rows when limit is null."""
    return rows if limit is None else rows[:limit]
