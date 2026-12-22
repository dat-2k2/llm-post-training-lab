"""Curves drawn from a run's logged history, never from anything else."""

from __future__ import annotations

import os
from pathlib import Path


def series(history: list[dict], key: str) -> tuple[list[int], list[float]]:
    points = [(r["step"], r[key]) for r in history if key in r]
    return [p[0] for p in points], [p[1] for p in points]


def plot_history(history: list[dict], title: str, path: str | Path) -> None:
    # Notebooks export MPLBACKEND=module://matplotlib_inline..., which is not installed in this
    # environment and makes `import matplotlib` itself fail. Set it before the import.
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib.pyplot as plt

    panels = [("Loss", "loss", "eval_loss")]
    if any("rewards/accuracies" in r for r in history):
        panels.append(
            (
                "Share of pairs moved towards chosen, vs SFT",
                "rewards/accuracies",
                "eval_rewards/accuracies",
            )
        )
    fig, axes = plt.subplots(
        1, len(panels), figsize=(6 * len(panels), 3.8), squeeze=False, layout="constrained"
    )
    for ax, (label, train_key, eval_key) in zip(axes[0], panels, strict=True):
        ax.plot(*series(history, train_key), color="#2a78d6", linewidth=2, label="train")
        ax.plot(*series(history, eval_key), color="#eb6834", linewidth=2, marker="o", label="eval")
        ax.set(xlabel="Optimizer step", title=label)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    fig.suptitle(title)
    fig.savefig(path, dpi=150)
    plt.close(fig)
