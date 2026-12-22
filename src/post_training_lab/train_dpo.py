"""Stage 2: DPO with TRL DPOTrainer, continuing from the SFT adapter.

The frozen reference model is a copy of the SFT adapter, which DPOTrainer creates itself.
"""

from __future__ import annotations

from .config import config_parser, limited, load_config
from .runlog import RunLog, read_jsonl, use_one_gpu

KEYS = {
    "seed", "model", "sft_adapter", "data", "train", "max_minutes", "adapter_dir", "result_dir",
}  # fmt: skip


def main() -> None:
    args = config_parser(__doc__, "configs/dpo.yaml").parse_args()
    cfg = load_config(args.config, KEYS)
    use_one_gpu()

    from datasets import Dataset
    from transformers import set_seed
    from trl import DPOConfig, DPOTrainer

    from .modeling import TimeBudget, load_model, load_tokenizer
    from .training import train_and_log

    set_seed(cfg["seed"])

    def dataset(path: str, limit: int | None) -> Dataset:
        rows = limited(read_jsonl(path), limit)
        return Dataset.from_list(
            [{k: r[k] for k in ("prompt", "chosen", "rejected")} for r in rows]
        )

    with RunLog(cfg["result_dir"], args.config) as run:
        trainer = DPOTrainer(
            model=load_model(cfg["model"], adapter=cfg["sft_adapter"], trainable=True),
            args=DPOConfig(
                output_dir=f"{cfg['adapter_dir']}/trainer",
                seed=cfg["seed"],
                report_to="none",
                **cfg["train"],
            ),
            train_dataset=dataset(cfg["data"]["train"], cfg["data"]["train_limit"]),
            eval_dataset=dataset(cfg["data"]["eval"], cfg["data"]["eval_limit"]),
            processing_class=load_tokenizer(cfg["model"]),
        )
        train_and_log(trainer, TimeBudget(cfg["max_minutes"]), cfg, run, "DPO")


if __name__ == "__main__":
    main()
