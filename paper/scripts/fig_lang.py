"""Figure 1 (teaser): what thinking buys and what it costs, per language (Qwen3-14B, MGSM / AfriMGSM).
Left: accuracy without -> with thinking. Right: tokens per correct answer without -> with thinking (log).
Source: core_ledger.csv (paper_core.py; strict scoring, prompt + output tokens)."""
import os
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import figstyle as fs

MODEL = "Qwen3-14B-AWQ"
fs.setup()
L = pd.read_csv(os.path.join(fs.DATA, "core_ledger.csv"))  # strict scoring, prompt + output tokens (paper_core.py)
L = L[L.model == MODEL]
on, off = L[L.cond == "think"].set_index("lang"), L[L.cond == "nothink"].set_index("lang")
both = sorted(set(on.index) & set(off.index))
R = pd.DataFrame({"lang": both, "acc_t": on.loc[both, "correct"].values / 100, "acc_nt": off.loc[both, "correct"].values / 100,
                  "cpc_t": on.loc[both, "C"].values, "cpc_nt": off.loc[both, "C"].values})
R["s"] = R.lang.map(fs.short)
R["tier"] = R.lang.map(fs.tier)
R = R.sort_values("cpc_t", ascending=False).reset_index(drop=True)  # most expensive at the bottom after invert
y = np.arange(len(R))

fig, (a1, a2) = plt.subplots(1, 2, figsize=(fs.TEXTW, 3.9), sharey=True, gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.08})
for ax, lo, hi in [(a1, "acc_nt", "acc_t"), (a2, "cpc_nt", "cpc_t")]:
    for i, r in R.iterrows():
        c = fs.TIER_COLOR[r.tier]
        ax.plot([r[lo], r[hi]], [i, i], color=c, lw=1.2, alpha=0.55, zorder=2)
        ax.scatter(r[lo], i, s=22, facecolor=fs.SURFACE, edgecolor=c, linewidth=1.1, zorder=3)
        ax.scatter(r[hi], i, s=26, facecolor=c, edgecolor=fs.SURFACE, linewidth=0.8, zorder=4)
    ax.grid(axis="y", visible=False)

a1.set_yticks(y)
a1.set_yticklabels([fs.LANG_NAME[s] for s in R.s])
for t, tr in zip(a1.get_yticklabels(), R.tier):
    t.set_color(fs.INK if tr in ("african", "en") else fs.INK2)
    if tr == "african":
        t.set_fontweight("bold")
a1.set_xlim(-0.02, 1.02)
a1.set_xticks([0, .25, .5, .75, 1])
a1.set_xticklabels(["0", "25", "50", "75", "100"])
a1.set_xlabel("Accuracy (%)")
a1.set_title("What thinking buys", loc="left", fontweight="bold")

a2.set_xscale("log")
a2.set_xlim(200, 150000)
a2.set_xticks([300, 1000, 3000, 10000, 30000, 100000])
a2.set_xticklabels(["300", "1k", "3k", "10k", "30k", "100k"])
a2.set_xlabel("Tokens per correct answer (log scale)")
a2.set_title("What it costs", loc="left", fontweight="bold")
en = R[R.s == "en"].iloc[0]
a2.axvline(en.cpc_t, color=fs.INK2, lw=0.6, zorder=1)
a2.text(en.cpc_t * 1.08, len(R) - 0.4, "English, thinking", color=fs.INK2, fontsize=6.8, va="bottom")
for s in ["en", "hau", "ibo"]:
    r = R[R.s == s].iloc[0]
    i = R.index[R.s == s][0]
    a2.annotate(f"{r.cpc_t/1000:.1f}k" if r.cpc_t >= 1000 else f"{r.cpc_t:.0f}", (r.cpc_t, i),
                xytext=(5, 0), textcoords="offset points", va="center", fontsize=6.8, color=fs.INK)

handles = [Line2D([], [], marker="o", ls="", ms=5, mfc=fs.SURFACE, mec=fs.INK2, label="No thinking"),
           Line2D([], [], marker="o", ls="", ms=5, mfc=fs.INK2, mec=fs.SURFACE, label="Thinking")]
handles += [Line2D([], [], marker="o", ls="", ms=5, mfc=fs.TIER_COLOR[t], mec=fs.SURFACE, label=fs.TIER_LABEL[t])
            for t in ["high", "african", "mid"]]
fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.52, 0.0), handletextpad=0.3, columnspacing=1.2)
fig.subplots_adjust(bottom=0.16)
fs.save(fig, "fig_lang")
