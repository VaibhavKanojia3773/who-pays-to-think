"""Shared figure style for the paper (static print figures, light surface).

Palette checked for colour-vision deficiency (3 slots, all pairs, light surface):
CVD worst dE 12.6, normal-vision worst dE 23.0. Orange/aqua are below 3:1 contrast on white,
so every figure carries direct labels and every plotted value is also in an appendix table.
Entity -> colour is fixed across ALL figures:
  high-resource (de es fr ru zh ja) = blue, African (sw + AfriMGSM) = orange, mid-resource (th bn te) = aqua,
  English = primary ink.
"""
import os
import matplotlib as mpl
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, "..", "..", "results"))   # written by analysis/paper_core.py
INPUTS = os.path.normpath(os.path.join(HERE, "..", "..", "data"))
OUT = os.path.normpath(os.path.join(HERE, "..", "figures"))

TEXTW = 5.3  # CL (clv2025) text block is 384pt = 5.31in
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
TIER_COLOR = {"high": BLUE, "african": ORANGE, "mid": AQUA, "en": INK}
TIER_LABEL = {"high": "High-resource", "african": "African", "mid": "Mid-resource", "en": "English"}

LANG_NAME = {"en": "English", "de": "German", "es": "Spanish", "fr": "French", "ru": "Russian", "zh": "Chinese",
             "ja": "Japanese", "th": "Thai", "bn": "Bengali", "te": "Telugu", "sw": "Swahili", "amh": "Amharic",
             "hau": "Hausa", "yor": "Yoruba", "ibo": "Igbo", "zul": "Zulu", "kin": "Kinyarwanda", "ewe": "Ewe",
             "lin": "Lingala", "lug": "Luganda", "orm": "Oromo", "sna": "Shona", "sot": "Sesotho", "twi": "Twi",
             "wol": "Wolof", "xho": "Xhosa"}


def short(lang):
    return lang.split("_", 1)[1] if "_" in lang else lang


def tier(lang):
    s = short(lang)
    if s == "en":
        return "en"
    if s in {"de", "es", "fr", "ru", "zh", "ja"}:
        return "high"
    if s in {"th", "bn", "te"}:
        return "mid"
    return "african"


def setup():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5, "legend.frameon": False,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-", "axes.axisbelow": True,
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.minor.size": 0, "ytick.minor.size": 0,
        "lines.linewidth": 1.5, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "figure.dpi": 150,
    })


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)
    print("wrote", os.path.join(OUT, name + ".pdf"))
