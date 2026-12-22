"""Stage 1: supervised fine-tuning with TRL SFTTrainer and LoRA (or QLoRA)."""

from __future__ import annotations

from pathlib import Path

from .config import config_parser, limited, load_config
from .runlog import RunLog, read_jsonl, use_one_gpu

KEYS = {"seed", "model", "data", "lora", "train", "max_minutes", "adapter_dir", "result_dir"}


def main() -> None:
    args = config_parser(__doc__, "configs/sft.yaml").parse_args()
    cfg = load_config(args.config, KEYS)
    use_one_gpu()

    from datasets import Dataset
    from peft import LoraConfig
    from transformers import set_seed
    from trl import SFTConfig, SFTTrainer

    from .modeling import TimeBudget, load_model, load_tokenizer
    from .training import train_and_log

    set_seed(cfg["seed"])
    data = cfg["data"]

    def dataset(name: str, limit: int | None) -> Dataset:
        rows = limited(read_jsonl(Path(data["dir"]) / f"{name}.jsonl"), limit)
        # Separate prompt/completion columns make TRL compute the loss on the answer only.
        return Dataset.from_list([{k: r[k] for k in ("prompt", "completion")} for r in rows])

    with RunLog(cfg["result_dir"], args.config) as run:
        trainer = SFTTrainer(
            model=load_model(cfg["model"], trainable=True),
            args=SFTConfig(
                output_dir=f"{cfg['adapter_dir']}/trainer",
                seed=cfg["seed"],
                report_to="none",
                **cfg["train"],
            ),
            train_dataset=dataset("sft", data["train_limit"]),
            eval_dataset=dataset("dev", data["eval_limit"]),
            processing_class=load_tokenizer(cfg["model"]),
            peft_config=LoraConfig(task_type="CAUSAL_LM", **cfg["lora"]),
        )
        train_and_log(trainer, TimeBudget(cfg["max_minutes"]), cfg, run, "SFT")


if __name__ == "__main__":
    main()
