"""Figure 3: early-trace lexical recall.
(a) Restatement recall (share of the gold English question's content words that the model's thinking restates
    in its first 120 words; English-language traces only) per language, Qwen3-8B and Qwen3-14B, against the recall
    of an NLLB-1.3B translation of the same questions.
(b) Accuracy by restatement-recall bin, African vs other non-English languages (Qwen3 1.7B-14B, thinking).
Sources: trace_diagnostics.parquet, nllb_recall.csv (mechanism.py)."""
import os
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import figstyle as fs

fs.setup()
T = pd.read_parquet(os.path.join(fs.INPUTS, "trace_diagnostics.parquet"))
T = T[(T.cond == "think") & T.recall.notna() & T.english_trace.astype(bool)].copy()  # recall is defined for English-language traces
S = pd.read_parquet(os.path.join(fs.DATA, "core_items.parquet"), columns=["model", "cond", "lang", "id", "correct"])
T = T.merge(S, on=["model", "cond", "lang", "id"])  # strict scoring (paper_core.py)
T["s"] = T.lang.map(fs.short)
T["tier"] = T.lang.map(fs.tier)
NL = pd.read_csv(os.path.join(fs.INPUTS, "nllb_recall.csv")).set_index("lang").nllb_recall

LANGS = ["de", "fr", "ja", "th", "bn", "te", "sw", "amh", "lin", "kin", "zul", "yor", "ibo", "hau", "ewe"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(fs.TEXTW, 3.3), gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.3})
models = [("Qwen3-8B", "o", 0.17), ("Qwen3-14B-AWQ", "s", -0.17)]
for k, s in enumerate(LANGS):
    for m, mk, dy in models:
        x = T[(T.model == m) & (T.s == s)]
        if len(x) < 30:
            continue
        a1.scatter(x.recall.mean() * 100, k + dy, s=22, marker=mk, facecolor=fs.TIER_COLOR[fs.tier(s)],
                   edgecolor=fs.SURFACE, linewidth=0.7, zorder=3)
    if s in NL:
        a1.scatter(NL[s] * 100, k, s=26, marker="|", color=fs.INK, linewidth=1.4, zorder=4)
        lo = min(T[(T.model == m) & (T.s == s)].recall.mean() * 100 for m, _, _ in models
                 if len(T[(T.model == m) & (T.s == s)]) >= 30)
        a1.plot([lo, NL[s] * 100], [k, k], color=fs.GRID, lw=3, zorder=1, solid_capstyle="butt")
en = T[(T.s == "en") & T.model.isin(["Qwen3-8B", "Qwen3-14B-AWQ"])].recall.mean() * 100
a1.axvline(en, color=fs.INK2, lw=0.6, zorder=0)
a1.text(en + 1.2, len(LANGS) - 1, "English\ninput", color=fs.INK2, fontsize=6.6, ha="left", va="center")
a1.set_yticks(range(len(LANGS)))
a1.set_yticklabels([fs.LANG_NAME[s] for s in LANGS])
for t, s in zip(a1.get_yticklabels(), LANGS):
    if fs.tier(s) == "african":
        t.set_fontweight("bold"); t.set_color(fs.INK)
a1.invert_yaxis()
a1.grid(axis="y", visible=False)
a1.set_xlim(0, 100)
a1.set_xlabel("Content-word recall of the question (%)")
a1.set_title("(a) Early-trace recall of the question", loc="left", fontweight="bold")
h = [Line2D([], [], marker="o", ls="", ms=4.5, mfc=fs.INK2, mec=fs.SURFACE, label="Qwen3-8B trace"),
     Line2D([], [], marker="s", ls="", ms=4.5, mfc=fs.INK2, mec=fs.SURFACE, label="Qwen3-14B trace"),
     Line2D([], [], marker="|", ls="", ms=7, mew=1.4, color=fs.INK, label="NLLB-1.3B translation")]
a1.legend(handles=h, loc="lower left", bbox_to_anchor=(-0.02, -0.25), ncol=3, handletextpad=0.2, columnspacing=0.8,
          fontsize=6.8)

Q = T[T.model.isin(["Qwen3-8B", "Qwen3-14B-AWQ"]) & (T.tier != "en")].copy()
Q["grp"] = np.where(Q.tier == "african", "african", "other")
bins = [0, .2, .4, .6, .8, 1.01]
Q["rb"] = pd.cut(Q.recall, bins, right=False)
g = Q.groupby(["grp", "rb"], observed=True).agg(acc=("correct", "mean"), n=("correct", "size"),
                                                  x=("recall", "mean")).reset_index()
rng = np.random.default_rng(20261211)


def cluster_ci(d, B=2000):
    """95% interval for accuracy, resampling original item ids (the same question appears in many languages)."""
    k = d.groupby("id").correct.agg(["sum", "size"])
    ids = rng.integers(0, len(k), (B, len(k)))
    acc = k["sum"].values[ids].sum(1) / k["size"].values[ids].sum(1)
    return np.percentile(acc, [2.5, 97.5])


for grp, col, lab in [("other", fs.BLUE, "High/mid-resource"), ("african", fs.ORANGE, "African")]:
    x = g[(g.grp == grp) & (g.n >= 20)].copy()
    cis = np.array([cluster_ci(Q[(Q.grp == grp) & (Q.rb == rb)]) for rb in x.rb])
    a2.plot(x.x * 100, x.acc * 100, color=col, lw=1.0, ls=":", zorder=2)
    a2.vlines(x.x * 100, cis[:, 0] * 100, cis[:, 1] * 100, color=col, lw=0.9, zorder=2)
    a2.scatter(x.x * 100, x.acc * 100, s=24, color=col, edgecolor=fs.SURFACE, linewidth=0.7, zorder=3)
    for (_, r), hi in zip(x.iterrows(), cis[:, 1]):
        if grp == "african":
            a2.annotate(f"n={r.n}", (r.x * 100, r.acc * 100), xytext=(5, -2), textcoords="offset points",
                        fontsize=5.8, color=fs.INK2, ha="left")
        else:  # above the interval, clear of the neighbouring points
            a2.annotate(f"n={r.n}", (r.x * 100, hi * 100), xytext=(0, 2), textcoords="offset points",
                        fontsize=5.8, color=fs.INK2, ha="center", va="bottom")
    a2.text(*({"other": (2, 68), "african": (52, 22)}[grp]), lab, color=col, fontsize=7, fontweight="bold", ha="left")
a2.set_xlim(0, 100); a2.set_ylim(0, 108); a2.set_yticks(range(0, 101, 20))
a2.set_xlabel("Recall (%), binned")
a2.set_ylabel("Accuracy (%)")
a2.set_title("(b) Recall and correctness", loc="left", fontweight="bold")
fs.save(fig, "fig3_comprehension")
print(g.to_string())
