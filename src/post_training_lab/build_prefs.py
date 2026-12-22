"""Build DPO pairs from training rows that SFT never saw.

``chosen`` is always the gold annotation. ``rejected`` is a wrong answer sampled from the SFT
model itself; when there are not enough of those, rule-based corruptions fill the gap. Each
pair records where its rejected answer came from. No human ranked these pairs.
"""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path

from .config import config_parser, limited, load_config
from .formatting import assistant, corrupt, target_json
from .metrics import score_one
from .runlog import RunLog, read_json, read_jsonl, use_one_gpu, write_json, write_jsonl

KEYS = {
    "seed", "model", "sft_adapter", "data_dir", "pool_limit", "samples_per_prompt", "temperature",
    "max_new_tokens", "batch_size", "n_pairs", "eval_fraction", "out_dir", "result_dir",
}  # fmt: skip


def make_pairs(
    rows: list[dict], samples: list[list[str]], schema: dict, n_pairs: int, seed: int
) -> list[dict]:
    """One pair per row at most: first the rows the model got wrong, then corruptions."""
    rng = random.Random(seed)
    from_model, leftover = [], []
    for row, outputs in zip(rows, samples, strict=True):
        wrong = [o for o in outputs if not score_one(o, row["gold"], schema)["exact_match"]]
        if wrong and wrong[0].strip():
            from_model.append((row, "sft_model_sample", wrong[0]))
        else:
            leftover.append(row)
    pairs = from_model[:n_pairs]
    for row in leftover[: n_pairs - len(pairs)]:
        kind, text = corrupt(row["gold"], schema, rng)
        pairs.append((row, f"corruption:{kind}", text))
    rng.shuffle(pairs)
    return [
        {
            "id": row["id"],
            "source": source,
            "prompt": row["prompt"],
            "chosen": assistant(target_json(row["gold"])),
            "rejected": assistant(rejected),
        }
        for row, source, rejected in pairs
    ]


def main() -> None:
    args = config_parser(__doc__, "configs/prefs.yaml").parse_args()
    cfg = load_config(args.config, KEYS)
    use_one_gpu()

    from transformers import set_seed

    from .modeling import generate, load_model, load_tokenizer

    set_seed(cfg["seed"])
    data_dir, k = Path(cfg["data_dir"]), cfg["samples_per_prompt"]
    rows = limited(read_jsonl(data_dir / "pref_pool.jsonl"), cfg["pool_limit"])

    with RunLog(cfg["result_dir"], args.config) as run:
        flat = generate(
            load_model(cfg["model"], adapter=cfg["sft_adapter"]),
            load_tokenizer(cfg["model"]),
            [r["prompt"] for r in rows for _ in range(k)],
            cfg["batch_size"],
            cfg["max_new_tokens"],
            do_sample=True,
            temperature=cfg["temperature"],
            top_p=1.0,
            top_k=0,
        )
        samples = [flat[i * k : (i + 1) * k] for i in range(len(rows))]
        schema = read_json(data_dir / "schema.json")
        pairs = make_pairs(rows, samples, schema, cfg["n_pairs"], cfg["seed"])
        n_eval = max(1, round(len(pairs) * cfg["eval_fraction"]))
        out = Path(cfg["out_dir"])
        write_jsonl(out / "eval.jsonl", pairs[:n_eval])
        write_jsonl(out / "train.jsonl", pairs[n_eval:])
        manifest = {
            "pool_rows": len(rows),
            "pairs": len(pairs),
            "train_pairs": len(pairs) - n_eval,
            "eval_pairs": n_eval,
            "rejected_sources": dict(Counter(p["source"] for p in pairs).most_common()),
        }
        write_json(run.dir / "manifest.json", manifest)
        print(manifest)


if __name__ == "__main__":
    main()
