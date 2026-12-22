"""Turn MASSIVE rows into chat messages with a JSON target. Pure Python, no ML dependencies."""

from __future__ import annotations

import json
import random
import re

SLOT_PATTERN = re.compile(r"\[\s*(\w+)\s*:\s*([^\]]*?)\s*\]")

SYSTEM_TEMPLATE = """\
You extract structured data from Vietnamese voice-assistant requests.
Reply with one JSON object and nothing else, in exactly this form:
{{"intent": "<intent>", "slots": {{"<slot>": ["<text copied from the request>"]}}}}
Use {{}} for "slots" when the request contains no slot. Copy slot text exactly as written.
Allowed intents: {intents}
Allowed slots: {slots}"""


def parse_annotation(annot_utt: str) -> dict[str, list[str]]:
    """``'gọi [person : lan]'`` -> ``{'person': ['lan']}``. Repeated slots keep their order."""
    slots: dict[str, list[str]] = {}
    for name, value in SLOT_PATTERN.findall(annot_utt):
        slots.setdefault(name, []).append(value)
    return slots


def row_to_gold(row: dict) -> dict:
    return {"intent": row["intent"], "slots": parse_annotation(row["annot_utt"])}


def target_json(gold: dict) -> str:
    """The one canonical serialisation used as SFT target and as DPO ``chosen``."""
    return json.dumps(gold, ensure_ascii=False)


def build_schema(golds: list[dict]) -> dict[str, list[str]]:
    return {
        "intents": sorted({g["intent"] for g in golds}),
        "slots": sorted({s for g in golds for s in g["slots"]}),
    }


def build_prompt(utterance: str, schema: dict[str, list[str]]) -> list[dict[str, str]]:
    system = SYSTEM_TEMPLATE.format(
        intents=", ".join(schema["intents"]), slots=", ".join(schema["slots"])
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": utterance}]


def assistant(text: str) -> list[dict[str, str]]:
    return [{"role": "assistant", "content": text}]


def utterance_key(utterance: str) -> str:
    return " ".join(utterance.lower().split())


def split_rows(rows: list[dict], n_sft: int, seed: int) -> dict[str, list[dict]]:
    """Official test set untouched; train/dev lose utterances that also occur in test (or dev).

    The de-duplicated train rows are shuffled and cut into two disjoint parts: ``sft`` and
    ``pref_pool``. DPO pairs come only from the pool, which SFT never sees.
    """
    parts = {p: [r for r in rows if r["partition"] == p] for p in ("train", "dev", "test")}
    seen = {utterance_key(r["utt"]) for r in parts["test"]}
    clean: dict[str, list[dict]] = {}
    for part in ("dev", "train"):
        clean[part] = []
        for row in parts[part]:
            key = utterance_key(row["utt"])
            if key not in seen:
                seen.add(key)
                clean[part].append(row)
    if n_sft >= len(clean["train"]):
        raise ValueError(f"n_sft={n_sft} leaves no preference pool ({len(clean['train'])} rows)")
    random.Random(seed).shuffle(clean["train"])
    random.Random(seed).shuffle(clean["dev"])
    return {
        "sft": clean["train"][:n_sft],
        "pref_pool": clean["train"][n_sft:],
        "dev": clean["dev"],
        "test": parts["test"],
    }


def corrupt(gold: dict, schema: dict[str, list[str]], rng: random.Random) -> tuple[str, str]:
    """Rule-based wrong answer: returns ``(kind, text)``. The text never equals the target."""
    slots = {name: list(values) for name, values in gold["slots"].items()}
    kinds = ["wrong_intent", "extra_text"]
    if slots:
        kinds += ["missing_slot", "wrong_slot_name"]
        if any(len(v.split()) > 1 for values in slots.values() for v in values):
            kinds.append("cut_span")
    kind = rng.choice(kinds)
    if kind == "extra_text":
        return kind, f"Đây là kết quả:\n{target_json(gold)}"
    intent = gold["intent"]
    if kind == "wrong_intent":
        intent = rng.choice([i for i in schema["intents"] if i != intent])
    elif kind == "missing_slot":
        del slots[rng.choice(sorted(slots))]
    elif kind == "wrong_slot_name":
        old = rng.choice(sorted(slots))
        # Choose before pop(): afterwards `old` itself would be a candidate again.
        new = rng.choice([s for s in schema["slots"] if s not in slots])
        slots[new] = slots.pop(old)
    else:
        name, i = rng.choice(
            [(n, i) for n in sorted(slots) for i, v in enumerate(slots[n]) if len(v.split()) > 1]
        )
        slots[name][i] = slots[name][i].rsplit(maxsplit=1)[0]
    return kind, target_json({"intent": intent, "slots": slots})
