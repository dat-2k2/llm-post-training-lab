"""Model loading, batched generation and the training callback shared by the GPU entry points."""

from __future__ import annotations

import time

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainerCallback,
)


def load_tokenizer(model_cfg: dict):
    return AutoTokenizer.from_pretrained(model_cfg["name"], revision=model_cfg["revision"])


def load_model(model_cfg: dict, adapter: str | None = None, trainable: bool = False):
    dtype = getattr(torch, model_cfg["dtype"])
    quantization = None
    if model_cfg["load_in_4bit"]:
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["name"],
        revision=model_cfg["revision"],
        dtype=dtype,
        quantization_config=quantization,
        device_map={"": 0} if torch.cuda.is_available() else None,
        attn_implementation="sdpa",
    )
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
    return model if trainable else model.eval()


@torch.inference_mode()
def generate(
    model, tokenizer, prompts: list[list[dict]], batch_size: int, max_new_tokens: int, **sampling
) -> list[str]:
    """Greedy unless sampling arguments are given. Output order matches ``prompts``."""
    tokenizer.padding_side = "left"
    texts = [
        tokenizer.apply_chat_template(p, tokenize=False, add_generation_prompt=True)
        for p in prompts
    ]
    if not sampling:
        # Clear the sampling defaults that ship in the model's generation_config.
        sampling = {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
    # Qwen ships repetition_penalty > 1, which punishes copying text from the prompt: the task.
    sampling = {"repetition_penalty": 1.0, **sampling}
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    outputs = [""] * len(texts)
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        batch = tokenizer(
            [texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False
        ).to(model.device)
        generated = model.generate(
            **batch, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id, **sampling
        )
        decoded = tokenizer.batch_decode(
            generated[:, batch["input_ids"].shape[1] :], skip_special_tokens=True
        )
        for i, text in zip(idx, decoded, strict=True):
            outputs[i] = text
        print(f"generated {min(start + batch_size, len(order))}/{len(order)}", flush=True)
    return outputs


class TimeBudget(TrainerCallback):
    """Stop training after ``max_minutes`` so a run always fits a free GPU session."""

    def __init__(self, max_minutes: float):
        self.max_seconds = max_minutes * 60
        self.triggered = False

    def on_train_begin(self, args, state, control, **kwargs):
        self.t0 = time.monotonic()

    def on_step_end(self, args, state, control, **kwargs):
        if time.monotonic() - self.t0 > self.max_seconds and state.global_step < state.max_steps:
            self.triggered = True
            control.should_training_stop = True
