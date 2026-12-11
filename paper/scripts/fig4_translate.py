"""Figure 4: the translate-test pilot (thinking on). Each arrow goes from the direct input to the same items
machine-translated into English by NLLB-200-distilled-1.3B (whole question) before the solver sees them.
x: accuracy; y: solver tokens per correct answer (prompt + output, log). Translation cost is not included
(it is reported in the text, in joules). Groups use the languages run in both arms.
Source: core_items.parquet (paper_core.py, strict scoring)."""
import os
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import figstyle as fs

I = pd.read_parquet(os.path.join(fs.DATA, "core_items.parquet"))
fs.setup()
HIGH = ["mgsm_de", "mgsm_es", "mgsm_fr", "mgsm_ru", "mgsm_zh", "mgsm_ja"]


def arm(m, c, langs):
    g = I[(I.model == m) & (I.cond == c) & I.lang.isin(langs)]
    assert g.groupby("lang").id.nunique().eq(100).all() and g.lang.nunique() == len(langs)
    return g.correct.mean(), g.tok.sum() / g.correct.sum(), int(g.correct.sum()), len(g)


def both(m, tiers):
    have = lambda c: set(I[(I.model == m) & (I.cond == c)].lang)
    return sorted(l for l in have("think") & have("think_tt") if fs.tier(l) in tiers)


groups = [("Qwen3-1.7B", both("Qwen3-1.7B", ("african",)), "1.7B: Amharic, Ewe, Hausa, Swahili", fs.ORANGE),
          ("Qwen3-4B", both("Qwen3-4B", ("african",)), "4B: Swahili", fs.ORANGE),
          ("Qwen3-1.7B", both("Qwen3-1.7B", ("high",)), "1.7B: six high-resource", fs.BLUE),
          ("Qwen3-4B", both("Qwen3-4B", ("high",)), "4B: six high-resource", fs.BLUE),
          ("Qwen3-1.7B", ["mgsm_en"], "1.7B: English", fs.INK),
          ("Qwen3-4B", ["mgsm_en"], "4B: English", fs.INK)]
fig, (a, b) = plt.subplots(1, 2, figsize=(fs.TEXTW, 2.15), sharey=True, gridspec_kw={"wspace": 0.06, "width_ratios": [1.25, 1]})
for i, (m, langs, lab, col) in enumerate(groups):
    y = len(groups) - 1 - i
    a0, c0, k0, n0 = arm(m, "think", langs)
    a1, c1, k1, n1 = arm(m, "think_tt", langs)
    for ax, v0, v1 in ((a, 100 * a0, 100 * a1), (b, c0, c1)):
        ax.annotate("", xy=(v1, y), xytext=(v0, y), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.1, alpha=0.7,
                                                                   shrinkA=3.5, shrinkB=3.5, mutation_scale=7))
        ax.scatter(v0, y, s=26, facecolor=fs.SURFACE, edgecolor=col, linewidth=1.2, zorder=3)
        ax.scatter(v1, y, s=28, facecolor=col, edgecolor=fs.SURFACE, linewidth=0.7, zorder=4)
    a.annotate(f"{k0}/{n0} → {k1}/{n1}", (104, y), xytext=(0, 0), textcoords="offset points",
               fontsize=6.2, color=fs.INK2, va="center")
    b.annotate(f"{c0:,.0f} → {c1:,.0f}", (max(c0, c1), y), xytext=(6, 0), textcoords="offset points",
               fontsize=6.2, color=fs.INK2, va="center")
    print(f"{lab!r:40s} acc {a0:.3f}->{a1:.3f}  C {c0:,.0f}->{c1:,.0f}")
a.set_yticks(range(len(groups))); a.set_yticklabels([g[2] for g in groups][::-1], fontsize=6.8)
a.set_xlim(0, 152); a.set_xticks([0, 25, 50, 75, 100]); a.set_xlabel("Accuracy (%)")
b.set_xscale("log"); b.set_xlim(1500, 600000)
b.set_xticks([2000, 5000, 20000, 80000]); b.set_xticklabels(["2k", "5k", "20k", "80k"])
b.set_xlabel("Solver tokens per correct answer (log)")
for ax in (a, b):
    ax.grid(axis="y", visible=False)
a.scatter([], [], s=26, facecolor=fs.SURFACE, edgecolor=fs.INK2, linewidth=1.2, label="direct input")
a.scatter([], [], s=28, facecolor=fs.INK2, edgecolor=fs.SURFACE, label="NLLB translation to English first")
fig.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.55, 1.06), handletextpad=0.3)
fs.save(fig, "fig4_translate")
