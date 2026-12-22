"""LLM-as-judge over logged predictions, using the rubric in judge/rubric.yaml.

The judge never sees which system wrote an answer, and every system is judged on the same rows.
"""

from __future__ import annotations

import random
from pathlib import Path

import yaml

from .config import config_parser, load_config
from .formatting import target_json
from .metrics import parse_lenient, score_one
from .runlog import RunLog, read_json, read_jsonl, use_one_gpu, write_json, write_jsonl

KEYS = {
    "seed", "model", "rubric", "systems", "n_samples", "batch_size", "max_new_tokens", "result_dir",
}  # fmt: skip


def judge_prompt(rubric: dict, prediction: dict) -> list[dict[str, str]]:
    user = rubric["user_template"].format(
        utterance=prediction["utterance"],
        reference=target_json(prediction["gold"]),
        answer=prediction["output"].strip() or "(empty)",
    )
    return [{"role": "system", "content": rubric["system"]}, {"role": "user", "content": user}]


def parse_verdict(text: str, criteria: dict[str, dict]) -> dict[str, int] | None:
    """Scores for every criterion, or None if any is missing, not an integer or out of range."""
    obj = parse_lenient(text)
    if obj is None:
        return None
    verdict = {}
    for name, spec in criteria.items():
        value = obj.get(name)
        if type(value) is not int or not 0 <= value <= spec["max"]:
            return None
        verdict[name] = value
    return verdict


def summarize(verdicts: list[dict | None], exact: list[bool], criteria: dict[str, dict]) -> dict:
    """Means as a share of the maximum. Unparsed verdicts are counted, never scored as zero."""
    parsed = [(v, e) for v, e in zip(verdicts, exact, strict=True) if v is not None]
    exact_ok = [v["acceptable"] for v, e in parsed if e]
    return {
        "n": len(verdicts),
        "n_unparsed": len(verdicts) - len(parsed),
        **{
            name: sum(v[name] for v, _ in parsed) / (len(parsed) * spec["max"]) if parsed else None
            for name, spec in criteria.items()
        },
        # Sanity check on the judge: answers identical to the reference should be acceptable.
        "acceptable_when_exact_match": sum(exact_ok) / len(exact_ok) if exact_ok else None,
        "n_exact_match": len(exact_ok),
    }


def main() -> None:
    args = config_parser(__doc__, "configs/judge.yaml").parse_args()
    cfg = load_config(args.config, KEYS)
    rubric = yaml.safe_load(Path(cfg["rubric"]).read_text(encoding="utf-8"))
    use_one_gpu()

    root = Path(cfg["result_dir"])
    schema = read_json(root / "schema.json")
    predictions = {s: read_jsonl(root / s / "predictions.jsonl") for s in cfg["systems"]}
    ids = {s: [p["id"] for p in rows] for s, rows in predictions.items()}
    first = ids[cfg["systems"][0]]
    if any(other != first for other in ids.values()):
        raise ValueError("systems were evaluated on different rows; re-run evaluate")
    picked = sorted(
        random.Random(cfg["seed"]).sample(range(len(first)), min(cfg["n_samples"], len(first)))
    )

    from transformers import set_seed

    from .modeling import generate, load_model, load_tokenizer

    set_seed(cfg["seed"])
    model, tokenizer = load_model(cfg["model"]), load_tokenizer(cfg["model"])
    for system in cfg["systems"]:
        with RunLog(root / system / "judge", args.config) as run:
            rows = [predictions[system][i] for i in picked]
            raw = generate(
                model,
                tokenizer,
                [judge_prompt(rubric, r) for r in rows],
                cfg["batch_size"],
                cfg["max_new_tokens"],
            )
            verdicts = [parse_verdict(text, rubric["criteria"]) for text in raw]
            exact = [score_one(r["output"], r["gold"], schema)["exact_match"] for r in rows]
            write_jsonl(
                run.dir / "verdicts.jsonl",
                [
                    {"id": r["id"], "verdict": v, "raw": t}
                    for r, v, t in zip(rows, verdicts, raw, strict=True)
                ],
            )
            summary = summarize(verdicts, exact, rubric["criteria"])
            write_json(run.dir / "summary.json", summary)
            run.info.update(system=system, judge_model=cfg["model"]["name"])
            print(system, summary)


if __name__ == "__main__":
    main()
