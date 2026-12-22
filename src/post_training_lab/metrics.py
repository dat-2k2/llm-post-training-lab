"""Task metrics. Pure Python so they run in CI and can be recomputed from logged predictions."""

from __future__ import annotations

import json
import random
import unicodedata
from collections import Counter

METRIC_NAMES = ("json_valid", "schema_valid", "intent_accuracy", "slot_f1", "exact_match")


def _loads(text: str):
    try:
        return json.loads(text)
    except (ValueError, RecursionError):
        return None


def parse_strict(text: str) -> dict | None:
    """The whole output must be one JSON object. This is what ``json_valid`` measures."""
    obj = _loads(text.strip())
    return obj if isinstance(obj, dict) else None


def parse_lenient(text: str) -> dict | None:
    """First JSON object found anywhere, e.g. inside a code fence.

    Field metrics use this, so a model is not scored zero on content only because it wrapped
    a good answer in extra text. ``json_valid`` and ``exact_match`` still require strict output.
    """
    strict = parse_strict(text)
    if strict is not None:
        return strict
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            obj, _ = decoder.raw_decode(text, start)
            if isinstance(obj, dict):
                return obj
        except (ValueError, RecursionError):
            pass
        start = text.find("{", start + 1)
    return None


def normalize(value: str) -> str:
    return " ".join(unicodedata.normalize("NFC", value).lower().split())


def slot_items(obj: dict | None) -> Counter:
    """Multiset of ``(slot, value)``. A bare string is accepted as a one-item list."""
    slots = obj.get("slots") if obj else None
    items: Counter = Counter()
    if isinstance(slots, dict):
        for name, values in slots.items():
            for value in values if isinstance(values, list) else [values]:
                items[
                    (name, normalize(value if isinstance(value, str) else json.dumps(value)))
                ] += 1
    return items


def follows_schema(obj: dict | None, schema: dict[str, list[str]]) -> bool:
    return (
        obj is not None
        and obj.keys() == {"intent", "slots"}
        and obj["intent"] in schema["intents"]
        and isinstance(obj["slots"], dict)
        and obj["slots"].keys() <= set(schema["slots"])
        and all(
            isinstance(values, list) and values and all(isinstance(v, str) for v in values)
            for values in obj["slots"].values()
        )
    )


def score_one(output: str, gold: dict, schema: dict[str, list[str]]) -> dict:
    strict, lenient = parse_strict(output), parse_lenient(output)
    predicted, expected = slot_items(lenient), slot_items(gold)
    intent_ok = lenient is not None and lenient.get("intent") == gold["intent"]
    schema_ok = follows_schema(strict, schema)
    return {
        "json_valid": strict is not None,
        "schema_valid": schema_ok,
        "intent_correct": intent_ok,
        "tp": sum((predicted & expected).values()),
        "n_pred": sum(predicted.values()),
        "n_gold": sum(expected.values()),
        "exact_match": schema_ok and intent_ok and predicted == expected,
    }


def aggregate(scores: list[dict]) -> dict[str, float]:
    if not scores:
        raise ValueError("no scores to aggregate")
    n = len(scores)
    tp, n_pred, n_gold = (sum(s[k] for s in scores) for k in ("tp", "n_pred", "n_gold"))
    return {
        "n": n,
        "json_valid": sum(s["json_valid"] for s in scores) / n,
        "schema_valid": sum(s["schema_valid"] for s in scores) / n,
        "intent_accuracy": sum(s["intent_correct"] for s in scores) / n,
        "slot_precision": tp / n_pred if n_pred else 0.0,
        "slot_recall": tp / n_gold if n_gold else 0.0,
        "slot_f1": 2 * tp / (n_pred + n_gold) if n_pred + n_gold else 0.0,
        "exact_match": sum(s["exact_match"] for s in scores) / n,
    }


def bootstrap_mean_ci(values: list[float], n_resamples: int = 1000, seed: int = 0) -> list[float]:
    """95% percentile bootstrap interval of the mean.

    Pass per-example differences between two systems for a paired comparison.
    """
    rng, n = random.Random(seed), len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(n_resamples))
    return [means[int(0.025 * n_resamples)], means[int(0.975 * n_resamples) - 1]]
