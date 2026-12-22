# llm-post-training-lab

[![CI](https://github.com/dat-2k2/llm-post-training-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/dat-2k2/llm-post-training-lab/actions/workflows/ci.yml)

A small, reproducible lab for post-training a small open LLM on one free GPU: supervised
fine-tuning (SFT), then preference tuning (DPO), with Hugging Face [TRL](https://github.com/huggingface/trl).

**Result of the first full run (one seed, one Kaggle T4):** SFT raised exact match from 0.3% to 58.0%.
DPO on top of it did not help: exact match fell to 56.1%. Details are in [Results](#results).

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
5. Update the discussion in this README, then commit `results/` and `README.md`.

Each training run stops at a 50-minute budget (`max_minutes`), and the log records whether it did.
The budget covers training only. In the logged run the stages from SFT to the judge took about
90 minutes in total, including 18 minutes to generate the DPO pairs. Setup comes on top.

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
| Base | 2974 | 79.5% | 41.5% | 18.3% | 5.2% | 0.3% (0.1 to 0.5) |
| SFT | 2974 | 100.0% | 99.9% | 83.8% | 67.3% | 58.0% (56.3 to 59.8) |
| SFT + DPO | 2974 | 100.0% | 99.8% | 82.9% | 66.8% | 56.1% (54.5 to 57.8) |

Exact match, SFT + DPO minus SFT: -1.9 points (paired bootstrap 95% CI -3.1 to -0.8). DPO fixed 114 rows and broke 171.

### LLM judge

| System | Judged rows | Intent | Slots | Acceptable | Unparsed verdicts | Acceptable when exact match |
| --- | --- | --- | --- | --- | --- | --- |
| Base | 200 | 33.5% | 12.0% | 12.0% | 0 | 100.0% of 2 |
| SFT | 200 | 83.0% | 71.5% | 74.5% | 0 | 100.0% of 105 |
| SFT + DPO | 200 | 84.0% | 72.2% | 72.0% | 0 | 100.0% of 102 |

### Training runs

| Run | Device | Train rows | Steps | Train minutes | Final eval loss | Commit |
| --- | --- | --- | --- | --- | --- | --- |
| SFT | Tesla T4 | 8000 | 500 of 500 | 24.8 | 0.1009 | 04992fa |
| DPO | Tesla T4 | 1800 | 113 of 113 | 17.3 | 0.6759 | 04992fa |

![SFT loss curve](results/sft/loss.png)

![DPO loss curve](results/dpo/loss.png)

Source of the rejected answers (2000 pairs): 2000 `sft_model_sample`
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
2. If that gives fewer than 2,000 pairs (it did not in the logged run), rule-based corruptions of the gold label fill the gap:
   wrong intent, missing slot, wrong slot name, cut-off span, or extra text around the JSON.

Each pair stores its source, and the counts appear in the results above. "Wrong" means different
from the gold label, so some rejected answers may be reasonable alternatives.

## What worked and what did not

**Worked**

- **SFT did almost all of the work.** Exact match went from 0.3% to 58.0% and slot F1 from 5.2% to
  67.3%, with 24.8 minutes of training. Every SFT output on the test set was valid JSON.
- **The time budget held.** Neither training run reached the 50-minute limit.

**Did not work**

- **DPO made the model slightly worse.** Exact match dropped by 1.9 points, and the paired interval
  excludes 0. Slot recall rose a little (67.8% to 68.5%) but precision fell more (66.7% to 65.2%):
  the model now adds more slots than it should (`metrics.json`).
- **DPO learned little.** Eval loss only moved from 0.686 to 0.676 (0.693 means no change from
  SFT). At the end, DPO had moved the model towards the chosen answer, compared with SFT, in 59.5% of
  eval pairs (`results/dpo/log_history.json`).

**Possible reasons, not tested**

- The rejected answers are samples at temperature 1.0. Many may be mistakes that greedy decoding
  would not make, so DPO had little to correct there.
- Some gold labels are debatable, so some pairs may teach an arbitrary choice.
- The DPO settings (learning rate, beta, one epoch) are untuned starting values.

**Other observations**

- The LLM judge agrees that SFT is far better than the base model. It finds 74.5% of SFT and 72.0% of
  SFT + DPO answers acceptable, but 200 rows are too few to separate those two.
- **The judge is not reliable row by row.** Many of the answers it accepts without an exact match are
  harmless span differences (`jazz` for `nhạc jazz`). Others are plain errors: it accepted `alarm_set`
  for `calendar_set`, and gave 0 for intent where the label was identical (`verdicts.jsonl`). Its last
  table column shows only that it accepts correct answers, not that it catches wrong ones. Trust the
  task metrics first.

## Limitations

- One seed per run, so small differences between systems may be noise from training.
- The hyperparameters are starting values. They were not tuned.
- The base model is tested zero-shot. Few-shot prompting would be a stronger baseline.
- DPO also trains on 1,800 rows that SFT did not see. An SFT run on those rows is needed to tell
  whether the extra data would have helped without the preference objective.
- MASSIVE is translated from English and has label noise; exact match counts every
  disagreement with the label as an error.
- The judge is from the same model family as the systems it grades, and it was not
  compared with human ratings.
- Seeds are fixed, but GPU kernels are not fully deterministic, so repeats can differ slightly.

## Next steps

- Change the DPO setup, one thing at a time, and choose settings on dev rather than on test: build
  pairs only from greedy mistakes, and try other values of learning rate and beta.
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
