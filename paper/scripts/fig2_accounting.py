"""Figure 3: accounting for the disparity (thinking on).
(a) Pooled log disparity over the matched African languages, split exactly into input length, output length and
    accuracy (signed shares; Eq. decomposition). Qwen3-8B and Qwen3-14B-AWQ.
(b) Input length is a poor guide to cost: question-token ratio to English (Qwen3 tokenizer) against the relative
    disparity per language (Qwen3-14B-AWQ, thinking on, log y). Labels give correct answers out of 100.
Source: core.json and core_decomp_lang.csv (paper_core.py); question_length.csv."""
import os, json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import figstyle as fs

R = json.load(open(os.path.join(fs.DATA, "core.json"), encoding="utf-8"))
F = pd.read_csv(os.path.join(fs.INPUTS, "question_length.csv")).set_index("lang")["r_Qwen3-1.7B"]
fs.setup()
fig, (a, b) = plt.subplots(1, 2, figsize=(fs.TEXTW, 2.3), gridspec_kw={"width_ratios": [1.2, 1], "wspace": 0.42})
C_IN, C_OUT, C_ACC = fs.INK, "#b9b9b9", fs.ORANGE
models = [("Qwen3-14B-AWQ", "Qwen3-14B"), ("Qwen3-8B", "Qwen3-8B")]
for i, (m, lab) in enumerate(models):
    d = R["decomp"][m]["think"]
    parts = [(d["input"], C_IN, "input length"), (d["output"], C_OUT, "output length"), (d["accuracy"], C_ACC, "accuracy")]
    left_pos, left_neg = 0.0, 0.0
    for v, col, name in parts:
        if v >= 0:
            a.barh(i, v * 100, left=left_pos, color=col, height=0.55, edgecolor=fs.SURFACE, linewidth=1.0)
            mid = left_pos + v * 50
            left_pos += v * 100
        else:
            a.barh(i, v * 100, left=left_neg, color=col, height=0.55, edgecolor=fs.SURFACE, linewidth=1.0)
            mid = left_neg + v * 50
            left_neg += v * 100
        if abs(v) >= 0.08:
            a.text(mid, i, f"{name.split()[0]} {100 * v:.0f}%", ha="center", va="center", fontsize=6.8,
                   color=fs.SURFACE if col != C_OUT else fs.INK, fontweight="bold")
    a.text(101, i, f"{d['S']:.1f}$\\times$", va="center", fontsize=7.2)
    a.text(0, i - 0.4, f"input length {100 * d['input']:.1f}%", fontsize=6.5, color=fs.INK2, va="center")
a.set_yticks(range(len(models))); a.set_yticklabels([m[1] for m in models])
a.set_xlim(-2, 112); a.set_xticks([0, 25, 50, 75, 100]); a.set_xticklabels(["0", "25", "50", "75", "100%"])
a.set_ylim(-0.7, 1.4)
a.grid(axis="y", visible=False)
a.set_xlabel("Share of the log disparity")
a.set_title("(a) What the disparity consists of", loc="left", fontweight="bold")

L = R["lang_S_14b_think"]
pts = []
for l, v in L.items():
    if l in F.index:
        pts.append((l, F[l], v["S"], v["correct_grp"], fs.tier(l)))
CLUSTER = {"afri_ewe", "afri_hau", "afri_kin", "afri_lin", "afri_yor", "afri_zul"}
OFF = {"mgsm_te": (0, 7, "center"), "mgsm_bn": (5, 0, "left"), "mgsm_th": (5, 0, "left"), "mgsm_sw": (5, 0, "left"),
       "afri_ibo": (5, 0, "left"), "afri_amh": (5, 0, "left")}
for l, f, s, n, t in pts:
    b.scatter(f, s, s=30, color=fs.TIER_COLOR[t], edgecolor=fs.SURFACE, linewidth=0.6, zorder=3)
    if l in OFF:
        dx, dy, ha = OFF[l]
        b.annotate(f"{fs.LANG_NAME[fs.short(l)]} ({n})", (f, s), xytext=(dx, dy), textcoords="offset points", ha=ha,
                   va="center", fontsize=6.4, color=fs.INK if t == "african" else fs.INK2)
cl = [p for p in pts if p[0] in CLUSTER]
b.annotate("Ewe, Hausa, Kinyarwanda,\nLingala, Yoruba, Zulu\n(12-20 correct each)", (max(p[1] for p in cl), 13),
           xytext=(14, 0), textcoords="offset points", ha="left", va="center", fontsize=6.4, color=fs.INK,
           arrowprops=dict(arrowstyle="-", color=fs.INK2, lw=0.6))
b.set_yscale("log"); b.set_ylim(0.8, 90)
b.set_yticks([1, 2, 5, 10, 20, 50]); b.set_yticklabels(["1$\\times$", "2$\\times$", "5$\\times$", "10$\\times$", "20$\\times$", "50$\\times$"])
b.set_xlim(0.8, 7); b.set_xticks([1, 2, 3, 4, 5, 6, 7]); b.set_xticklabels(["1$\\times$", "2", "3", "4", "5", "6", "7$\\times$"])
b.set_xlabel("Question tokens relative to English")
b.set_ylabel("Ratio to English, thinking on")
b.set_title("(b) Input length is a weak guide", loc="left", fontweight="bold")
fs.save(fig, "fig2_accounting")
