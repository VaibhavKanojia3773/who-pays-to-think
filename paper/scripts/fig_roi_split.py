"""Appendix figure: accuracy gain from thinking by baseline accuracy, estimated on held-out items.
Each model-language cell (five switchable checkpoints, languages with both presets) is binned by its no-thinking
accuracy on one half of the items (odd or even ids) and its gain is measured on the other half, which avoids the
regression-to-the-mean artefact of plotting gain against a baseline measured on the same items.
Source: core_roi_split.csv (paper_core.py)."""
import os
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import figstyle as fs

D = pd.read_csv(os.path.join(fs.DATA, "core_roi_split.csv"))
fs.setup()
BINS = [(0, .15, "<15"), (.15, .35, "15–35"), (.35, .60, "35–60"), (.60, .85, "60–85"), (.85, 1.01, "≥85")]
fig, (a, b) = plt.subplots(1, 2, figsize=(fs.TEXTW, 2.0), gridspec_kw={"wspace": 0.34})
for k, (base, gain, lab, mk, dx) in enumerate([("base_odd", "gain_even", "binned on odd ids, gain on even", "o", -0.17),
                                               ("base_even", "gain_odd", "binned on even ids, gain on odd", "s", 0.17)]):
    for i, (lo, hi, name) in enumerate(BINS):
        s = D[(D[base] >= lo) & (D[base] < hi)]
        if len(s) == 0:
            continue
        a.scatter(i + dx, 100 * s[gain].mean(), marker=mk, s=26, color=fs.INK if k == 0 else fs.INK2, zorder=3,
                  label=lab if i == 0 else None)
        a.annotate(f"{len(s)}", (i + dx, 100 * s[gain].mean()), xytext=(0, 6), textcoords="offset points", ha="center",
                   fontsize=5.8, color=fs.INK2)
a.axhline(0, color=fs.AXIS, lw=0.8)
a.set_xticks(range(len(BINS))); a.set_xticklabels([n for _, _, n in BINS])
a.set_xlabel("Accuracy without thinking (%)"); a.set_ylabel("Gain from thinking (points)")
a.legend(loc="upper left", fontsize=6.2, handletextpad=0.2)
a.set_ylim(-3, 34); a.set_yticks([0, 10, 20, 30])
a.set_title("(a) Accuracy gain", loc="left", fontweight="bold")
for i, (lo, hi, name) in enumerate(BINS):
    s = D[(D.base >= lo) & (D.base < hi)]
    for t, col, dx in (("african", fs.ORANGE, -0.12), ("other", fs.BLUE, 0.12)):
        x = s[s.tier == "african"] if t == "african" else s[s.tier != "african"]
        if len(x):
            b.scatter(np.full(len(x), i + dx), x.mult, s=10, color=col, alpha=0.6, edgecolor="none", zorder=2)
    b.scatter(i, s.mult.mean(), marker="_", s=180, color=fs.INK, zorder=3, linewidth=1.6)
b.set_xticks(range(len(BINS))); b.set_xticklabels([n for _, _, n in BINS])
b.set_xlabel("Accuracy without thinking (%)"); b.set_ylabel("Tokens per attempt, on / off")
b.set_title("(b) Token multiplier", loc="left", fontweight="bold")
b.text(4.4, D.mult.max() * 0.97, "African", color=fs.ORANGE, fontsize=6.5, ha="right")
b.text(4.4, D.mult.max() * 0.88, "other", color=fs.BLUE, fontsize=6.5, ha="right")
fs.save(fig, "fig_roi_split")
