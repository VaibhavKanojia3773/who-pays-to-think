# Data

Everything the paper's numbers are computed from. One row is one model response to one problem in one language.

| File | Rows | What it holds |
|---|---:|---|
| `items.parquet` | 31,600 | Token counts, gold answer, parsed answer and the label saved during the run |
| `outputs.parquet` | 31,600 | The full generated text, including the thinking trace |
| `trace_diagnostics.parquet` | 19,000 | Early-trace recall and the English-trace test (written by `analysis/trace_diagnostics.py`) |
| `question_length.csv` | 29 | Mean question length per language under the Qwen3 tokenizer, relative to English |
| `nllb_recall.csv` | 14 | Recall of the NLLB-1.3B translations used as a reference |
| `energy_batches.csv` | 397 | GPU board energy and duration of every metered batch, including runs whose outputs were later discarded |
| `energy_translation.csv` | 14 | GPU board energy of the translation step, per language |

The strict labels used in the paper are computed by `analysis/paper_core.py` and written to `results/core_items.parquet`.

## Columns of `items.parquet`

| Column | Meaning |
|---|---|
| `model`, `cond`, `lang`, `id` | Key. `id` is the MGSM test index (0 to 99), the same problem in every language |
| `gold`, `pred`, `correct` | Gold answer, answer parsed during the run, and its label (the paper's *run labels*) |
| `q_tokens`, `prompt_tokens`, `out_tokens`, `think_tokens` | Question, full rendered prompt, all generated tokens, and the thinking part |
| `finish` | `stop`, or `length` if the response hit the output limit |
| `run` | Internal name of the batch, which links to `energy_batches.csv` |

**Conditions (`cond`).** `nothink` and `think` are the two presets. `think_tt` gives the solver an English machine translation of the question.
`think_en` adds the instruction to reason in English.

**Languages (`lang`).** `mgsm_*` come from MGSM and `afri_*` from AfriMGSM. Swahili is `mgsm_sw`.

```python
import pandas as pd
items = pd.read_parquet("data/items.parquet")
text = pd.read_parquet("data/outputs.parquet")
hausa = items.merge(text).query("model == 'Qwen3-14B-AWQ' and cond == 'think' and lang == 'afri_hau'")
print(hausa.loc[hausa.id == 0, "text"].item())
```

## Terms

The benchmark questions are not included. Get them from [MGSM](https://huggingface.co/datasets/juletxara/mgsm) (CC BY-SA 4.0) and
[AfriMGSM](https://huggingface.co/datasets/masakhane/afrimgsm) (Apache 2.0). Model outputs often restate a question, so
the files in this folder are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), in line with MGSM. The `think_tt`
outputs build on translations by NLLB-200, whose weights are licensed for non-commercial use. The models that produced the text keep their own licences.
