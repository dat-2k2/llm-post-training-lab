import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import pytest
import yaml

from post_training_lab import build_prefs, evaluate, judge, train_dpo, train_sft
from post_training_lab.config import load_config
from post_training_lab.report import END, START, render, splice
from post_training_lab.runlog import write_json, write_jsonl

ROOT = Path(__file__).parents[1]
SCHEMA = {"intents": ["alarm_set", "call"], "slots": ["person", "time"]}
GOLD = {"intent": "call", "slots": {"person": ["lan"]}}
RIGHT = '{"intent": "call", "slots": {"person": ["lan"]}}'
WRONG = '{"intent": "alarm_set", "slots": {}}'
KEYS = {
    "sft": train_sft.KEYS,
    "prefs": build_prefs.KEYS,
    "dpo": train_dpo.KEYS,
    "eval": evaluate.KEYS,
    "judge": judge.KEYS,
}


@pytest.mark.parametrize("folder", ["", "smoke", "qwen1.5b-qlora"])
@pytest.mark.parametrize("name", KEYS)
def test_configs_have_the_expected_keys(folder, name):
    load_config(ROOT / "configs" / folder / f"{name}.yaml", KEYS[name])


def test_config_typo_is_an_error(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("seed: 1\nlerning_rate: 2\n")
    with pytest.raises(ValueError, match="lerning_rate"):
        load_config(path, {"seed"})


def test_pairs_prefer_model_mistakes_and_label_their_source():
    rows = [{"id": str(i), "gold": GOLD, "prompt": []} for i in range(4)]
    samples = [[RIGHT, WRONG], [RIGHT, RIGHT], [RIGHT, RIGHT], [RIGHT, " "]]
    pairs = build_prefs.make_pairs(rows, samples, SCHEMA, n_pairs=3, seed=0)
    sources = {p["id"]: p["source"] for p in pairs}
    assert len(pairs) == 3 and sources["0"] == "sft_model_sample"
    assert all(s.startswith("corruption:") for i, s in sources.items() if i != "0")
    assert all(p["chosen"] != p["rejected"] for p in pairs)


def test_judge_rubric_and_verdicts():
    rubric = yaml.safe_load((ROOT / "judge" / "rubric.yaml").read_text(encoding="utf-8"))
    prompt = judge.judge_prompt(rubric, {"utterance": "gọi {lan}", "gold": GOLD, "output": RIGHT})
    assert "gọi {lan}" in prompt[1]["content"] and RIGHT in prompt[1]["content"]
    criteria = rubric["criteria"]
    good = '{"reason": "ok", "intent": 2, "slots": 1, "acceptable": 1}'
    assert judge.parse_verdict(good, criteria) == {"intent": 2, "slots": 1, "acceptable": 1}
    for bad in ("", '{"intent": 2}', good.replace("2", "3"), good.replace("1", "true")):
        assert judge.parse_verdict(bad, criteria) is None
    summary = judge.summarize([judge.parse_verdict(good, criteria), None], [True, False], criteria)
    assert summary["n_unparsed"] == 1 and summary["slots"] == 0.5
    assert summary["acceptable_when_exact_match"] == 1.0


def fake_eval(results: Path, system: str, outputs: list[str], limit=None):
    folder = results / "eval" / system
    rows = [{"id": str(i), "gold": GOLD, "output": o} for i, o in enumerate(outputs)]
    write_jsonl(folder / "predictions.jsonl", rows)
    write_json(folder / "run.json", {"limit": limit})
    write_json(results / "eval" / "schema.json", SCHEMA)


def test_report_shows_todo_without_runs(tmp_path):
    body = render(tmp_path)
    assert "| Base | TODO |" in body and "%" not in body


def test_report_uses_logged_predictions(tmp_path):
    fake_eval(tmp_path, "sft", [WRONG] * 10)
    fake_eval(tmp_path, "sft_dpo", [RIGHT] * 10)
    body = render(tmp_path)
    assert (
        "| SFT + DPO | 10 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% (100.0 to 100.0) |" in body
    )
    assert "minus SFT: +100.0 points" in body
    assert "DPO fixed 10 rows and broke 0." in body


def test_report_refuses_limited_runs(tmp_path):
    fake_eval(tmp_path, "sft", [RIGHT], limit=1)
    with pytest.raises(ValueError, match="limited"):
        render(tmp_path)


@pytest.mark.skipif(find_spec("matplotlib") is None, reason="needs the train extra")
def test_plot_works_with_the_backend_a_notebook_exports(tmp_path):
    code = (
        "import sys; from post_training_lab.plots import plot_history; "
        "plot_history([{'step': 1, 'loss': 1.0}, {'step': 1, 'eval_loss': 1.0}], 't', sys.argv[1])"
    )
    env = {**os.environ, "MPLBACKEND": "module://not_installed.backend_inline"}
    subprocess.run([sys.executable, "-c", code, str(tmp_path / "loss.png")], env=env, check=True)
    assert (tmp_path / "loss.png").stat().st_size > 0


def test_splice_replaces_only_the_marked_block():
    text = f"a\n{START}\nold\n{END}\nb\n"
    assert splice(text, "new") == f"a\n{START}\nnew\n{END}\nb\n"
    with pytest.raises(ValueError):
        splice("no markers", "new")
