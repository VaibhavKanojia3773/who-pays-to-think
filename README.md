<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
  <img src="assets/hero-light.svg" width="100%" alt="Who Pays to Think? For Qwen3-14B, a correct answer costs 343 tokens in English and 2,998 in nine African languages with thinking off, and 1,733 and 14,508 with thinking on. The ratio to English goes from 8.7 to 8.4 while the gap grows from 2,655 to 12,775 tokens, 4.81 times as large.">
</picture>

<h3>The Cost of Correct Answers in Multilingual Reasoning</h3>

**Vaibhav Kanojia** · Delhi Technological University

[![Paper](https://img.shields.io/badge/Paper-PDF-f47230.svg)](paper/who-pays-to-think.pdf)
[![Reproduce](https://img.shields.io/badge/Reproduce-CPU%20only-00b894.svg)](#reproduce-every-number)
[![Data](https://img.shields.io/badge/Model%20outputs-31%2C600-257de0.svg)](data/README.md)
[![Python](https://img.shields.io/badge/Python-3.10%2B-666666.svg)](requirements.txt)
[![Code licence](https://img.shields.io/badge/Code-MIT-191919.svg)](LICENSE)

[**Findings**](#findings) · [**Measure**](#the-measure) · [**Reproduce**](#reproduce-every-number) · [**Use it on your model**](#report-your-own-model) · [**Data**](data/README.md) · [**Cite**](#citation)

</div>

---

> **In short.** Reasoning models spend more tokens when their thinking preset is on. We ask what that does to the price of a
> *correct* answer in different languages. Measured as a **ratio** to English, almost nothing changes. Measured as the **extra tokens
> someone has to pay for**, the gap for nine African languages grows nearly fivefold. Reports that give only accuracy, or only
> ratios, cannot show this.

## Findings

### 1 · The ratio and the gap disagree

For Swahili, thinking nearly halves the ratio to English and *nearly doubles* the gap. For Hausa, the ratio looks untouched while the gap grows
fivefold. Both numbers are correct; they answer different questions.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/lenses-dark.svg">
  <img src="assets/lenses-light.svg" width="100%" alt="Ratio and gap with thinking off and on. Swahili: ratio 3.4 to 1.9, gap 807 to 1,596 tokens. Hausa: ratio 14.1 to 13.9, gap 4,492 to 22,309. Nine languages pooled: ratio 8.7 to 8.4, gap 2,655 to 12,775.">
</picture>

<details>
<summary><b>All five checkpoints that can switch thinking on and off</b></summary>
<br>

| Checkpoint | African languages | Ratio off → on | Gap off → on (tokens) | Gap widening [95% CI] |
|---|:---:|:---:|:---:|:---:|
| **Qwen3-14B-AWQ** | 9 | 8.7 → 8.4 | 2,655 → 12,775 | **4.81×** [4.05, 5.62] |
| **Qwen3-8B** | 9 | 13.2 → 12.0 | 4,394 → 21,575 | **4.91×** [3.98, 5.93] |
| Qwen3-4B | 2 | 8.3 → 6.6 | 2,775 → 12,192 | 4.39× [3.09, 6.05] |
| Qwen3-1.7B | 6 | 28 → 30 | 11,534 → 87,818 | 7.61× [5.06, 11.33] |
| SmolLM3-3B | 5 | 30 → 63 | 14,191 → 102,846 | 7.25× [3.90, 12.42] |

Rows use different language sets, so compare presets within a row. The first two rows share the same nine languages and form the
primary comparison.

</details>

### 2 · The cost differs sharply between languages

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/languages-dark.svg">
  <img src="assets/languages-light.svg" width="100%" alt="Tokens per correct answer for 19 languages with thinking off and on, with correct answers out of 100. High-resource languages cluster near English at about 1,700 tokens with thinking on; Swahili is at 3,329, Amharic 8,154, most other African languages between 18,000 and 28,000, and Igbo at 87,394 with only four correct answers.">
</picture>

Estimates for languages with few correct answers are imprecise. Igbo's rests on four.

### 3 · Most of the disparity is wrong answers, and translating first is not a free fix

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/causes-dark.svg">
  <img src="assets/causes-light.svg" width="100%" alt="Left: the 8.4-fold disparity is 67 percent accuracy, 31 percent output length and 1 percent prompt length. Right: translating questions to English first raised Qwen3-1.7B's accuracy by 37 points on four African languages, and lowered it by 13 points on six high-resource languages and by 8 points on English.">
</picture>

## The measure

$$
C = \frac{\text{all tokens processed}}{\text{correct answers}}
\qquad
\underbrace{S = \frac{C_{\text{language}}}{C_{\text{English}}}}_{\text{ratio}}
\qquad
\underbrace{D = C_{\text{language}} - C_{\text{English}}}_{\text{gap}}
\qquad
W = \frac{D_{\text{thinking on}}}{D_{\text{thinking off}}}
$$

```mermaid
flowchart LR
  Q["100 parallel problems<br/>MGSM + AfriMGSM<br/>26 languages"] --> M["7 open-weight checkpoints<br/>1.7B to 14B"]
  M --> OFF["thinking off"]
  M --> ON["thinking on"]
  OFF --> S["strict scoring<br/>finished answer only"]
  ON --> S
  S --> C["tokens per correct answer<br/>prompt + output"]
  C --> R["ratio to English"]
  C --> D["gap to English"]
  R --> B["paired bootstrap<br/>over the 100 problems"]
  D --> B
```

* **Paired.** The same 100 problems in every language and preset; a language counts only if all 100 were completed.
* **Strict.** An answer counts only if the response finished and closed its thinking block. Truncated responses are wrong, and their
  tokens still count.
* **Whole presets.** Sampling settings and output limits (8,192 tokens on, 2,048 off) differ between presets, so this compares
  configurations, not reasoning in isolation.

## Reproduce every number

All 31,600 scored responses are included, so nothing below needs a GPU.

```bash
git clone https://github.com/VaibhavKanojia3773/who-pays-to-think.git
cd who-pays-to-think
pip install -r requirements.txt
./reproduce.sh          # numbers, tables and figures
./reproduce.sh --pdf    # also the PDF (needs latexmk)
```

Numbers in the paper are never typed by hand: `paper_core.py` writes `results/core.json`, and every value in the text is a LaTeX macro
generated from it. The bootstrap seed is fixed, so a rebuild gives the same `paper/numbers.tex`, byte for byte.

<details>
<summary><b>Run new models (GPU)</b></summary>
<br>

```bash
pip install -r inference/requirements.txt
# model, condition, GPUs, output folder, items@languages
python inference/run_model.py Qwen/Qwen3-1.7B think   0 out 100@en,sw,hau
python inference/run_model.py Qwen/Qwen3-1.7B nothink 0 out 100@en,sw,hau
```

The paper's runs used two NVIDIA T4 GPUs, fp16 and vLLM 0.35. The script records tokens, correctness and GPU board energy per language.

</details>

## Report your own model

The paper proposes one reporting row per language and configuration. Any evaluation that logs tokens and correctness can produce it:

| Language | Preset | Correct / requests | Tokens per correct | Ratio to English | Gap to English | Failed |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| English | on | 99 / 100 | 1,733 | 1 (ref.) | 0 (ref.) | 0 |
| Swahili | on | 71 / 100 | 3,329 | 1.9 | +1,596 | 1 |
| Hausa | on | 14 / 100 | 24,043 | 13.9 | +22,309 | 1 |

[`analysis/report_row.py`](analysis/report_row.py) builds the row, with paired intervals, from a CSV with the columns
`lang, id, tokens, correct`:

```bash
python analysis/report_row.py my_eval.csv --reference en
```

## Repository map

```
analysis/     paper_core.py         scoring, costs, intervals: the single source of every number
              trace_diagnostics.py  how much of the question the early thinking trace recovers
              report_row.py         the proposed reporting row for your own evaluation
data/         model outputs, per-item token counts, energy logs         (see data/README.md)
results/      core.json and the per-language ledger
inference/    run_model.py          vLLM runner with GPU energy metering
paper/        LaTeX source, figures, tables and the PDF
assets/       graphics on this page, generated from results/
reproduce.sh  everything above, in order
```

## Scope

One task (translated grade-school mathematics), 100 problems per language, one sample per problem, checkpoints up to 14B released in 2025.
The trace analysis is an association, not a mechanism. The translation pilot covers two small models and one research-licensed
translator. See Section 7 of the paper.

## Citation

```bibtex
@unpublished{kanojia2026whopays,
  title  = {Who Pays to Think? The Cost of Correct Answers in Multilingual Reasoning},
  author = {Kanojia, Vaibhav},
  year   = {2026},
  note   = {Manuscript}
}
```

## Acknowledgements and licences

Questions come from [MGSM](https://huggingface.co/datasets/juletxara/mgsm) and
[AfriMGSM](https://huggingface.co/datasets/masakhane/afrimgsm) (IrokoBench); they are not redistributed here. Code is released under the
[MIT licence](LICENSE); data under the terms in [data/README.md](data/README.md). The paper's acknowledgements state how AI tools were used.
