import json
import random

import pytest

from post_training_lab.formatting import (
    build_prompt,
    build_schema,
    corrupt,
    parse_annotation,
    row_to_gold,
    split_rows,
    target_json,
)
from post_training_lab.metrics import score_one

SCHEMA = {"intents": ["alarm_set", "call", "play_music"], "slots": ["date", "person", "time"]}
GOLD = {"intent": "alarm_set", "slots": {"time": ["năm giờ sáng"], "date": ["tuần này"]}}


def row(id_, utt, partition="train"):
    return {"id": id_, "utt": utt, "partition": partition, "intent": "call", "annot_utt": utt}


def test_parse_annotation():
    text = "đánh thức tôi dậy lúc [time : năm giờ sáng] [date : tuần này]"
    assert parse_annotation(text) == GOLD["slots"]
    assert parse_annotation("không có slot") == {}


def test_parse_annotation_keeps_repeated_slots_in_order():
    assert parse_annotation("gọi [person : lan] và [person : minh]") == {"person": ["lan", "minh"]}


def test_target_json_keeps_vietnamese_and_round_trips():
    text = target_json(GOLD)
    assert "năm giờ sáng" in text
    assert json.loads(text) == GOLD


def test_prompt_lists_schema_and_shows_literal_braces():
    system, user = build_prompt("gọi lan", SCHEMA)
    assert '{"intent": "<intent>", "slots": {' in system["content"]
    assert "alarm_set, call, play_music" in system["content"]
    assert user == {"role": "user", "content": "gọi lan"}


def test_build_schema():
    golds = [row_to_gold(row("1", "gọi [person : lan]")), GOLD]
    assert build_schema(golds) == {
        "intents": ["alarm_set", "call"],
        "slots": ["date", "person", "time"],
    }


def test_splits_do_not_leak():
    rows = [row(str(i), f"câu {i}") for i in range(20)]
    rows += [row("t1", "Câu  1", "test"), row("t2", "Câu  1", "test")]
    rows += [row("d1", "câu 1", "dev"), row("d2", "câu 2", "dev")]
    splits = split_rows(rows, n_sft=10, seed=0)
    assert [r["id"] for r in splits["test"]] == ["t1", "t2"]  # official test set is untouched
    assert [r["id"] for r in splits["dev"]] == ["d2"]
    sft, pool = ({r["id"] for r in splits[k]} for k in ("sft", "pref_pool"))
    assert len(sft) == 10 and not sft & pool
    assert sft | pool == {str(i) for i in range(20)} - {"1", "2"}
    assert splits == split_rows(rows, n_sft=10, seed=0)


def test_split_requires_a_preference_pool():
    with pytest.raises(ValueError, match="preference pool"):
        split_rows([row("1", "a")], n_sft=1, seed=0)


@pytest.mark.parametrize("gold", [GOLD, {"intent": "call", "slots": {}}])
def test_corruption_is_always_scored_as_wrong(gold):
    kinds = set()
    for seed in range(200):
        kind, text = corrupt(gold, SCHEMA, random.Random(seed))
        kinds.add(kind)
        assert not score_one(text, gold, SCHEMA)["exact_match"], (kind, text)
    assert len(kinds) == (5 if gold["slots"] else 2)
