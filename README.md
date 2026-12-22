# llm-post-training-lab

[![CI](https://github.com/dat-2k2/llm-post-training-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/dat-2k2/llm-post-training-lab/actions/workflows/ci.yml)

A small, reproducible lab for post-training a small open LLM on one free GPU: supervised
fine-tuning (SFT), then preference tuning (DPO), with Hugging Face [TRL](https://github.com/huggingface/trl).

**Status: the GPU runs have not been done yet.** Every result below says `TODO` until a logged run
exists. The pipeline itself has been run end to end on CPU for a few steps, which checks the
wiring and says nothing about quality or speed.

## Goal

Measure what each stage adds on a narrow task with a clear right answer: turn a Vietnamese
voice-assistant request into JSON.

```text
đánh thức tôi dậy lúc năm giờ sáng tuần này
→ {"intent": "alarm_set", "slots": {"time": ["năm giờ sáng"], "date": ["tuần này"]}}
```

| | |
|---|---|
| Base model | Qwen2.5-0.5B-Instruct with LoRA (r=16). A 1.5B QLoRA variant is in `configs/qwen1.5b-qlora/` |
| Data | [MASSIVE 1.1](https://github.com/alexa/massive) `vi-VN`, CC BY 4.0: 60 intents, 55 slot types |
| SFT | 8,000 rows, loss on the answer only |
| DPO | up to 2,000 pairs from 2,904 training rows that SFT never saw |
| Test | the full official test set, 2,974 rows |
| Systems | base (zero-shot), SFT, SFT + DPO, all with the same prompt and greedy decoding |

## Setup

You need Linux x86-64, [uv](https://docs.astral.sh/uv/), and an NVIDIA GPU for the real runs.
`uv.lock` pins every dependency, including the CUDA 13.0 build of torch.

```bash
uv sync --extra train
```

For linting and tests only, `uv sync` is enough and installs no torch.

## Run it on Kaggle or Colab

1. Import [`notebooks/pipeline.ipynb`](notebooks/pipeline.ipynb).
2. Kaggle: choose the **GPU T4 x2** accelerator and turn **Internet** on (this needs a
   phone-verified account). The lab uses one of the two GPUs. Colab: choose a **T4** runtime.
3. Run all cells. If you use a fork, change `REPO_URL` in the first cell.
4. Download `lab-results.zip`, unzip it in the root of your clone, and run `uv run report`.
5. Fill in the remaining `TODO`s in this README, then commit `results/` and `README.md`.

Each training run stops at a 50-minute budget (`max_minutes`), and the log records whether it did.
The budget covers training only, not downloads, pair generation, evaluation or judging.

## Commands

```bash
scripts/run_all.sh
```

That runs these stages in order:

| Command | What it does | Logs |
|---|---|---|
| `uv run prepare_data` | download, verify checksum, format chat messages | `data/processed/` |
| `uv run train_sft --config configs/sft.yaml` | stage 1 | `results/sft/` |
| `uv run build_prefs --config configs/prefs.yaml` | build DPO pairs | `results/prefs/` |
| `uv run train_dpo --config configs/dpo.yaml` | stage 2 | `results/dpo/` |
| `uv run evaluate --system base` (then `sft`, `sft_dpo`) | predict and score the test set | `results/eval/<system>/` |
| `uv run judge` | grade 200 answers per system with the rubric | `results/eval/<system>/judge/` |
| `uv run report` | write the results section below | `README.md` |

Every run folder holds a copy of its config, the package versions, GPU, git commit and duration.
To check the wiring without a GPU, run `scripts/smoke.sh`, which took about 7 minutes on 4 CPU cores.

## Results

`uv run report` generates this section from `results/`. CI fails if the two differ. It covers the
0.5B configs only.

<!-- RESULTS:START -->
### Task metrics

| System | Test rows | JSON valid | Schema valid | Intent acc. | Slot F1 | Exact match |
| --- | --- | --- | --- | --- | --- | --- |
| Base | TODO | TODO | TODO | TODO | TODO | TODO |
| SFT | TODO | TODO | TODO | TODO | TODO | TODO |
| SFT + DPO | TODO | TODO | TODO | TODO | TODO | TODO |

Exact match, SFT + DPO minus SFT: TODO

### LLM judge

| System | Judged rows | Intent | Slots | Acceptable | Unparsed verdicts | Acceptable when exact match |
| --- | --- | --- | --- | --- | --- | --- |
| Base | TODO | TODO | TODO | TODO | TODO | TODO |
| SFT | TODO | TODO | TODO | TODO | TODO | TODO |
| SFT + DPO | TODO | TODO | TODO | TODO | TODO | TODO |

### Training runs

| Run | Device | Train rows | Steps | Train minutes | Final eval loss | Commit |
| --- | --- | --- | --- | --- | --- | --- |
| SFT | TODO | TODO | TODO | TODO | TODO | TODO |
| DPO | TODO | TODO | TODO | TODO | TODO | TODO |

SFT loss curve: TODO

DPO loss curve: TODO

Source of the rejected answers: TODO
<!-- RESULTS:END -->

**How to read the metrics**

- **JSON valid**: the whole output is one JSON object. **Schema valid**: it also uses only allowed
  keys, intents and slots.
- **Intent acc.** and **Slot F1** (micro, over slot and value pairs) also accept JSON wrapped in
  other text, so a model is not scored zero on content because of a code fence.
- **Exact match**: schema valid, and the intent and every slot are right. This is the main metric.
  The range is a 95% bootstrap interval over test rows. It does not cover training-seed variance.
- **LLM judge**: Qwen2.5-7B-Instruct in 4-bit with [`judge/rubric.yaml`](judge/rubric.yaml). It does
  not see which system wrote an answer. The last column is a check on the judge itself: it should
  be close to 100%.

## How the preference pairs are made

No human ranked anything. `chosen` is the dataset's gold label. `rejected` is a wrong answer:

1. The SFT model samples 4 answers per row at temperature 1.0. The first wrong one is used.
2. If that gives fewer than 2,000 pairs, rule-based corruptions of the gold label fill the gap:
   wrong intent, missing slot, wrong slot name, cut-off span, or extra text around the JSON.

Each pair stores its source, and the counts appear in the results above. "Wrong" means different
from the gold label, so some rejected answers may be reasonable alternatives.

## What worked and what did not

TODO: fill in after the GPU runs. Suggested points:

- TODO: did DPO beat SFT? Use the paired interval; if it contains 0, the answer is "not shown".
- TODO: which errors remain (compare `predictions.jsonl` between systems)?
- TODO: do the judge and exact match rank the systems the same way?
- TODO: did either run hit the time budget?

## Limitations

- One seed per run, so small differences between systems may be noise from training.
- The hyperparameters are starting values. They were not tuned.
- The base model is tested zero-shot. Few-shot prompting would be a stronger baseline.
- DPO also sees about 1,800 rows that SFT did not. A gain could come from that extra data rather
  than from the preference objective. An SFT run on the same rows would separate the two.
- MASSIVE is translated from English and has label noise; exact match counts every
  disagreement with the label as an error.
- The judge is from the same model family as the systems it grades, and it was not
  compared with human ratings.
- Seeds are fixed, but GPU kernels are not fully deterministic, so repeats can differ slightly.

## Next steps

- Repeat with 3 seeds and report the spread.
- Add the two controls above: few-shot base, and SFT on the preference rows.
- Run the 1.5B QLoRA configs: `scripts/run_all.sh configs/qwen1.5b-qlora` (logs go to `results-1.5b/`).
- Compare with constrained JSON decoding, which guarantees valid JSON without training.

## Development

```bash
uv sync
uv run ruff check . && uv run ruff format --check . && uv run pytest && uv run report --check
```

Code is MIT licensed. Data and model licences are in [NOTICE.md](NOTICE.md).
