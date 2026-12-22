"""The part of SFT and DPO runs that is identical: train, save the adapter, log, plot."""

from __future__ import annotations

from pathlib import Path

from .modeling import TimeBudget
from .plots import plot_history
from .runlog import RunLog, write_json


def train_and_log(trainer, budget: TimeBudget, cfg: dict, run: RunLog, title: str) -> None:
    trainer.add_callback(budget)
    trainer.train()
    final_eval = trainer.evaluate()
    # DPOTrainer adds a frozen "ref" copy of the adapter; only the trained one is saved.
    adapter_dir = Path(cfg["adapter_dir"])
    trainer.model.save_pretrained(adapter_dir, selected_adapters=["default"])

    history = trainer.state.log_history
    write_json(run.dir / "log_history.json", history)
    plot_history(history, title, run.dir / "loss.png")
    run.info.update(
        steps=trainer.state.global_step,
        planned_steps=trainer.state.max_steps,
        stopped_by_time_budget=budget.triggered,
        n_train=len(trainer.train_dataset),
        n_eval=len(trainer.eval_dataset),
        final_eval_loss=final_eval["eval_loss"],
        train_minutes=round(
            next(r["train_runtime"] for r in history if "train_runtime" in r) / 60, 2
        ),
    )
    print(f"adapter: {adapter_dir}\nlogs: {run.dir}")
