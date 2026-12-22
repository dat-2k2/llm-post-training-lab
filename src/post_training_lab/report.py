"""Write the README results section from logged files in results/.

``--check`` changes nothing and fails if the README differs from the logs. CI runs it, so a
number cannot be typed into the results section by hand. A run that has not happened is TODO.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .metrics import METRIC_NAMES, aggregate, bootstrap_mean_ci, score_one
from .runlog import read_json, read_jsonl

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
TODO = "TODO"
SYSTEMS = {"base": "Base", "sft": "SFT", "sft_dpo": "SFT + DPO"}
HEADERS = ["JSON valid", "Schema valid", "Intent acc.", "Slot F1", "Exact match"]


def pct(value: float | None) -> str:
    return TODO if value is None else f"{100 * value:.1f}%"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def load_scores(results: Path, system: str) -> list[dict] | None:
    """Re-score logged outputs, so the table depends on predictions and not on a summary file."""
    folder = results / "eval" / system
    if not (folder / "run.json").exists():
        return None
    if read_json(folder / "run.json")["limit"] is not None:
        raise ValueError(f"{folder}: evaluated on a limited test set; not reportable")
    schema = read_json(results / "eval" / "schema.json")
    return [
        {"id": p["id"], **score_one(p["output"], p["gold"], schema)}
        for p in read_jsonl(folder / "predictions.jsonl")
    ]


def metrics_section(results: Path) -> str:
    scores = {s: load_scores(results, s) for s in SYSTEMS}
    rows = []
    for system, label in SYSTEMS.items():
        if scores[system] is None:
            rows.append([label, *[TODO] * (len(HEADERS) + 1)])
            continue
        metrics = aggregate(scores[system])
        low, high = bootstrap_mean_ci([float(s["exact_match"]) for s in scores[system]])
        cells = [pct(metrics[name]) for name in METRIC_NAMES]
        cells[-1] += f" ({100 * low:.1f} to {100 * high:.1f})"
        rows.append([label, str(metrics["n"]), *cells])
    lines = [table(["System", "Test rows", *HEADERS], rows), ""]
    sft, dpo = scores["sft"], scores["sft_dpo"]
    if sft is None or dpo is None:
        lines.append(f"Exact match, SFT + DPO minus SFT: {TODO}")
    else:
        if [s["id"] for s in sft] != [s["id"] for s in dpo]:
            raise ValueError("SFT and SFT + DPO were evaluated on different rows")
        diff = [float(b["exact_match"]) - float(a["exact_match"]) for a, b in zip(sft, dpo)]  # noqa: B905
        low, high = bootstrap_mean_ci(diff)
        lines.append(
            f"Exact match, SFT + DPO minus SFT: {100 * sum(diff) / len(diff):+.1f} points "
            f"(paired bootstrap 95% CI {100 * low:+.1f} to {100 * high:+.1f}). "
            f"DPO fixed {diff.count(1.0)} rows and broke {diff.count(-1.0)}."
        )
    return "\n".join(lines)


def judge_section(results: Path) -> str:
    rows = []
    for system, label in SYSTEMS.items():
        folder = results / "eval" / system / "judge"
        if not (folder / "run.json").exists():
            rows.append([label, *[TODO] * 6])
            continue
        s = read_json(folder / "summary.json")
        control = s["acceptable_when_exact_match"]
        rows.append(
            [
                label,
                str(s["n"]),
                *["n/a" if s[k] is None else pct(s[k]) for k in ("intent", "slots", "acceptable")],
                str(s["n_unparsed"]),
                "n/a" if control is None else f"{pct(control)} of {s['n_exact_match']}",
            ]
        )
    header = ["System", "Judged rows", "Intent", "Slots", "Acceptable", "Unparsed verdicts"]
    return table([*header, "Acceptable when exact match"], rows)


def runs_section(results: Path) -> str:
    rows, images = [], []
    for name, label in (("sft", "SFT"), ("dpo", "DPO")):
        folder = results / name
        if not (folder / "run.json").exists():
            rows.append([label, *[TODO] * 6])
            images.append(f"{label} loss curve: {TODO}")
            continue
        run = read_json(folder / "run.json")
        steps = f"{run['steps']} of {run['planned_steps']}"
        if run["stopped_by_time_budget"]:
            steps += " (stopped by time budget)"
        env = run["environment"]
        commit = (env["git_commit"] or "unknown")[:7] + (" (dirty)" if env["git_dirty"] else "")
        rows.append(
            [
                label,
                env["device"],
                str(run["n_train"]),
                steps,
                f"{run['train_minutes']:.1f}",
                f"{run['final_eval_loss']:.4f}",
                commit,
            ]
        )
        images.append(f"![{label} loss curve](results/{name}/loss.png)")
    header = ["Run", "Device", "Train rows", "Steps", "Train minutes", "Final eval loss", "Commit"]
    return table(header, rows) + "\n\n" + "\n\n".join(images)


def prefs_section(results: Path) -> str:
    folder = results / "prefs"
    if not (folder / "run.json").exists():
        return f"Source of the rejected answers: {TODO}"
    manifest = read_json(folder / "manifest.json")
    parts = [f"{n} `{source}`" for source, n in manifest["rejected_sources"].items()]
    return f"Source of the rejected answers ({manifest['pairs']} pairs): " + ", ".join(parts)


def render(results: Path) -> str:
    return "\n\n".join(
        [
            "### Task metrics",
            metrics_section(results),
            "### LLM judge",
            judge_section(results),
            "### Training runs",
            runs_section(results),
            prefs_section(results),
        ]
    )


def splice(readme: str, body: str) -> str:
    if readme.count(START) != 1 or readme.count(END) != 1:
        raise ValueError(f"README needs exactly one {START} and one {END}")
    head, rest = readme.split(START)
    return f"{head}{START}\n{body}\n{END}{rest.split(END)[1]}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results", type=Path)
    parser.add_argument("--readme", default="README.md", type=Path)
    parser.add_argument("--check", action="store_true", help="fail if the README is out of date")
    args = parser.parse_args()
    current = args.readme.read_text(encoding="utf-8")
    updated = splice(current, render(args.results))
    if args.check:
        if updated != current:
            sys.exit("README results do not match results/. Run `uv run report`.")
        print("README matches the logged results")
        return
    args.readme.write_text(updated, encoding="utf-8")
    print(f"updated {args.readme}")


if __name__ == "__main__":
    main()
