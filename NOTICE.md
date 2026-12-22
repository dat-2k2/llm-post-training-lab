# Third-party data and models

**MASSIVE 1.1** (Vietnamese, `vi-VN`), Copyright Amazon.com Inc. or its affiliates, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Source: <https://github.com/alexa/massive>.

- The dataset is downloaded at run time. It is not stored in this repository.
- `results/eval/*/predictions.jsonl` contains utterances and labels from its test split. The labels
  are converted from the bracket annotation to JSON; the text is unchanged.
- Cite: FitzGerald et al., "MASSIVE: A 1M-Example Multilingual Natural Language Understanding
  Dataset with 51 Typologically-Diverse Languages", <https://arxiv.org/abs/2204.08582>.

**Models**, downloaded at run time from Hugging Face, all Apache-2.0: Qwen2.5-0.5B-Instruct,
Qwen2.5-1.5B-Instruct (optional variant) and Qwen2.5-7B-Instruct (judge).
