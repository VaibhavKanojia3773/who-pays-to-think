"""Figure 1: thinking widens the absolute cost gap (Qwen3-14B-AWQ, nine matched African languages pooled vs English).
Left: tokens per correct answer, linear axis from zero; English (ink) and pooled African (orange) per preset, the gap
labelled on the segment. Right: the same comparison as a ratio to English, with the parity line.
Source: experiments/e1_reasoning_tax/core.json (paper_core.py). Preset encoded by row AND marker fill."""
import os, json
import matplotlib.pyplot as plt
import figstyle as fs

R = json.load(open(os.path.join(fs.DATA, "core.json"), encoding="utf-8"))
g = R["gap"]["Qwen3-14B-AWQ"]["african"]
fs.setup()
fig, (a, b) = plt.subplots(1, 2, figsize=(fs.TEXTW, 1.75), gridspec_kw={"width_ratios": [3.3, 1], "wspace": 0.12})
rows = [("nothink", "Thinking off", 1, False), ("think", "Thinking on", 0, True)]
for c, lab, y, filled in rows:
    x = g[c]
    a.plot([x["C_en"], x["C_grp"]], [y, y], color=fs.ORANGE, lw=2.2, alpha=0.35, zorder=2, solid_capstyle="butt")
    for v, col in ((x["C_en"], fs.INK), (x["C_grp"], fs.ORANGE)):
        a.scatter(v, y, s=46, zorder=4, facecolor=col if filled else fs.SURFACE, edgecolor=col if not filled else fs.SURFACE,
                  linewidth=1.4 if not filled else 0.8)
    a.annotate(f"{x['C_en']:,.0f}", (x["C_en"], y), xytext=(0, -10), textcoords="offset points", ha="center", va="top",
               fontsize=7, color=fs.INK)
    a.annotate(f"{x['C_grp']:,.0f}", (x["C_grp"], y), xytext=(0, -10), textcoords="offset points", ha="center", va="top",
               fontsize=7, color=fs.INK)
    a.annotate(f"gap +{x['D']:,.0f}", ((x["C_en"] + x["C_grp"]) / 2, y), xytext=(0, 6), textcoords="offset points",
               ha="center", va="bottom", fontsize=7.5, color=fs.INK, fontweight="bold")
a.set_yticks([1, 0]); a.set_yticklabels([r[1] for r in rows]); a.set_ylim(-0.75, 1.6)
a.set_xlim(0, 16500); a.set_xticks([0, 4000, 8000, 12000, 16000]); a.set_xticklabels(["0", "4k", "8k", "12k", "16k"])
a.set_xlabel("Tokens per correct answer (prompt + output)")
a.grid(axis="y", visible=False)
a.text(g["nothink"]["C_en"], 1.42, "English", color=fs.INK, fontsize=7, ha="center")
a.text(g["nothink"]["C_grp"] - 250, 1.42, f"{len(g['langs'])} African languages, pooled", color=fs.ORANGE, fontsize=7,
       ha="left", fontweight="bold")
a.set_title("Absolute gap", loc="left", fontweight="bold")

for c, lab, y, filled in rows:
    x = g[c]
    b.plot(x["S_ci"], [y, y], color=fs.ORANGE, lw=1.2, zorder=2)
    b.scatter(x["S"], y, s=46, zorder=4, facecolor=fs.ORANGE if filled else fs.SURFACE,
              edgecolor=fs.ORANGE if not filled else fs.SURFACE, linewidth=1.4 if not filled else 0.8)
    b.annotate(f"{x['S']:.1f}$\\times$", (x["S"], y), xytext=(0, 6), textcoords="offset points", ha="center",
               va="bottom", fontsize=7.5, fontweight="bold")
b.axvline(1, color=fs.INK2, lw=0.8)
b.text(1.3, 1.42, "parity", color=fs.INK2, fontsize=6.8)
b.set_xlim(0, 12); b.set_xticks([1, 5, 10]); b.set_xticklabels(["1$\\times$", "5$\\times$", "10$\\times$"])
b.set_yticks([1, 0]); b.set_yticklabels([]); b.set_ylim(-0.75, 1.6)
b.grid(axis="y", visible=False)
b.set_xlabel("Ratio to English")
b.set_title("Ratio", loc="left", fontweight="bold")
fs.save(fig, "fig1_gap")
