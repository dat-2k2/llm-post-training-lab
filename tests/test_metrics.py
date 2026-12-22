import pytest

from post_training_lab.metrics import (
    aggregate,
    bootstrap_mean_ci,
    parse_lenient,
    parse_strict,
    score_one,
)

SCHEMA = {"intents": ["alarm_set", "call"], "slots": ["person", "time"]}
GOLD = {"intent": "call", "slots": {"person": ["lan", "minh"]}}


def score(output, gold=GOLD):
    return score_one(output, gold, SCHEMA)


def test_exact_match_ignores_key_order_case_spacing_and_unicode_form():
    output = ' {"slots": {"person": ["MINH", " lan "]}, "intent": "call"} '
    assert score(output)["exact_match"]
    composed, decomposed = "h\u00e0", "ha\u0300"
    gold = {"intent": "call", "slots": {"person": [composed]}}
    assert score(f'{{"intent": "call", "slots": {{"person": ["{decomposed}"]}}}}', gold)[
        "exact_match"
    ]


def test_wrapped_json_scores_fields_but_not_validity_or_exact_match():
    result = score('Kết quả:\n```json\n{"intent": "call", "slots": {"person": ["lan"]}}\n```')
    assert not result["json_valid"] and not result["exact_match"]
    assert result["intent_correct"]
    assert (result["tp"], result["n_pred"], result["n_gold"]) == (1, 1, 2)


def test_repeated_prediction_counts_once():
    result = score('{"intent": "call", "slots": {"person": ["lan", "lan", "lan"]}}')
    assert (result["tp"], result["n_pred"]) == (1, 3)


@pytest.mark.parametrize(
    "output",
    [
        '{"intent": "call"}',
        '{"intent": "unknown", "slots": {}}',
        '{"intent": "call", "slots": {"city": ["huế"]}}',
        '{"intent": "call", "slots": {"person": "lan"}}',
        '{"intent": "call", "slots": {"person": []}}',
        '{"intent": ["call"], "slots": {}}',
        '{"intent": "call", "slots": {}, "note": 1}',
    ],
)
def test_valid_json_that_breaks_the_schema(output):
    result = score(output)
    assert result["json_valid"] and not result["schema_valid"] and not result["exact_match"]


@pytest.mark.parametrize("output", ["", "xin chào", "[1, 2]", "{", '{"intent": ', "[" * 100_000])
def test_garbage_scores_zero_without_crashing(output):
    result = score(output)
    assert not result["json_valid"] and not result["intent_correct"] and result["n_pred"] == 0


def test_parsers():
    assert parse_strict('{"a": 1} {"b": 2}') is None
    assert parse_lenient('{bad} {"b": 2}') == {"b": 2}


def test_aggregate_uses_micro_f1():
    scores = [
        score('{"intent": "call", "slots": {"person": ["lan", "minh"]}}'),
        score('{"intent": "alarm_set", "slots": {"time": ["mai"]}}'),
    ]
    result = aggregate(scores)
    assert result["exact_match"] == result["intent_accuracy"] == 0.5
    assert result["slot_precision"] == pytest.approx(2 / 3)
    assert result["slot_recall"] == pytest.approx(2 / 4)
    assert result["slot_f1"] == pytest.approx(4 / 7)
    with pytest.raises(ValueError):
        aggregate([])


def test_bootstrap_interval():
    values = [1.0] * 60 + [0.0] * 40
    low, high = bootstrap_mean_ci(values)
    assert 0.45 < low < 0.6 < high < 0.75
    assert bootstrap_mean_ci(values) == [low, high]
    assert bootstrap_mean_ci([0.0] * 10) == [0.0, 0.0]
