"""Run one system (base, sft or sft_dpo) greedily on the held-out test set and score it."""

from __future__ import annotations

from pathlib import Path

from .config import config_parser, limited, load_config
from .metrics import aggregate, score_one
from .runlog import RunLog, read_json, read_jsonl, use_one_gpu, write_json, write_jsonl

KEYS = {
    "seed", "model", "systems", "data_dir", "limit", "batch_size", "max_new_tokens", "result_dir",
}  # fmt: skip


def main() -> None:
    parser = config_parser(__doc__, "configs/eval.yaml")
    parser.add_argument("--system", required=True, help="a key of `systems` in the config")
    args = parser.parse_args()
    cfg = load_config(args.config, KEYS)
    if args.system not in cfg["systems"]:
        parser.error(f"--system must be one of {list(cfg['systems'])}")
    use_one_gpu()

    from transformers import set_seed

    from .modeling import generate, load_model, load_tokenizer

    set_seed(cfg["seed"])
    data_dir = Path(cfg["data_dir"])
    schema = read_json(data_dir / "schema.json")
    rows = limited(read_jsonl(data_dir / "test.jsonl"), cfg["limit"])

    with RunLog(Path(cfg["result_dir"]) / args.system, args.config) as run:
        outputs = generate(
            load_model(cfg["model"], adapter=cfg["systems"][args.system]),
            load_tokenizer(cfg["model"]),
            [r["prompt"] for r in rows],
            cfg["batch_size"],
            cfg["max_new_tokens"],
        )
        predictions = [
            {"id": r["id"], "utterance": r["utterance"], "gold": r["gold"], "output": o}
            for r, o in zip(rows, outputs, strict=True)
        ]
        metrics = aggregate([score_one(p["output"], p["gold"], schema) for p in predictions])
        write_jsonl(run.dir / "predictions.jsonl", predictions)
        write_json(run.dir / "metrics.json", metrics)
        write_json(run.dir.parent / "schema.json", schema)
        run.info.update(system=args.system, limit=cfg["limit"])
        print(metrics)


if __name__ == "__main__":
    main()
