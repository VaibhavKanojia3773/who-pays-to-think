"""README graphics, drawn as SVG in a light and a dark version. Every number is read from results/ (analysis/paper_core.py).
Run: python assets/make_assets.py"""
import json, math, os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
R = json.load(open(os.path.join(RES, "core.json"), encoding="utf-8"))
L = pd.read_csv(os.path.join(RES, "core_ledger.csv"))
G = R["gap"]["Qwen3-14B-AWQ"]["african"]
NAME = {"mgsm_en": "English", "mgsm_de": "German", "mgsm_es": "Spanish", "mgsm_fr": "French", "mgsm_ru": "Russian",
        "mgsm_zh": "Chinese", "mgsm_ja": "Japanese", "mgsm_th": "Thai", "mgsm_bn": "Bengali", "mgsm_te": "Telugu",
        "mgsm_sw": "Swahili", "afri_amh": "Amharic", "afri_ewe": "Ewe", "afri_hau": "Hausa", "afri_ibo": "Igbo",
        "afri_kin": "Kinyarwanda", "afri_lin": "Lingala", "afri_yor": "Yoruba", "afri_zul": "Zulu"}
THEME = {
    "light": dict(bg="#ffffff", card="#f9f9f9", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
                  blue="#257de0", orange="#f47230", aqua="#00b894", en="#191919", soft="#fbd5c1", mute="#b9b9b9", onmute="#191919"),
    "dark": dict(bg="#191919", card="#222222", ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747",
                 blue="#338ced", orange="#e76624", aqua="#00a888", en="#efefef", soft="#5c3420", mute="#5f5f5f", onmute="#ffffff"),
}
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
CSS = """
@keyframes grow{from{stroke-dashoffset:var(--len)}to{stroke-dashoffset:0}}
@keyframes show{from{opacity:0}to{opacity:1}}
.g{stroke-dasharray:var(--len);animation:grow 1.4s cubic-bezier(.3,.7,.2,1) both}
.s{animation:show .6s ease both}
@media (prefers-reduced-motion:reduce){.g,.s{animation:none}}
"""


class Svg:
    def __init__(s, w, h, t, title):
        s.t, s.o = t, [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
                       f'font-family="{FONT}" role="img"><title>{title}</title><style>{CSS}</style>',
                       f'<rect x=".5" y=".5" width="{w - 1}" height="{h - 1}" rx="16" fill="{t["bg"]}" stroke="{t["grid"]}"/>']

    def text(s, x, y, v, size=15, fill=None, weight=400, anchor="start", extra=""):
        s.o.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" '
                   f'fill="{fill or s.t["ink"]}" {extra}>{v}</text>')

    def line(s, x1, y1, x2, y2, col, w=1, extra=""):
        s.o.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{col}" stroke-width="{w}" {extra}/>')

    def grow(s, x1, y1, x2, y2, col, w, delay=0.0):
        n = math.hypot(x2 - x1, y2 - y1)
        s.line(x1, y1, x2, y2, col, w, f'class="g" style="--len:{n:.0f};animation-delay:{delay}s"')

    def dot(s, x, y, col, filled=True, r=8, delay=None):
        a = "" if delay is None else f'class="s" style="animation-delay:{delay}s"'
        s.o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{col if filled else s.t["bg"]}" '
                   f'stroke="{s.t["bg"] if filled else col}" stroke-width="{2 if filled else 3}" {a}/>')

    def rect(s, x, y, w, h, col, rx=0, extra=""):
        s.o.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{col}" {extra}/>')

    def save(s, name):
        open(os.path.join(HERE, name), "w", encoding="utf-8", newline="\n").write("\n".join(s.o) + "\n</svg>\n")


def hero(mode):
    t = THEME[mode]
    off, on, w = G["nothink"], G["think"], G["widening"]
    s = Svg(1200, 520, t, "Thinking widens the absolute cost gap between English and nine African languages")
    s.text(56, 62, "QWEN3-14B · 100 MATH PROBLEMS · ENGLISH AND NINE AFRICAN LANGUAGES", 13, t["ink2"], 600, extra='letter-spacing="1.6"')
    s.text(54, 128, "Who Pays to Think?", 58, weight=750, extra='letter-spacing="-1.2"')
    s.text(56, 170, "Turn thinking on and the ratio to English barely moves. The gap nearly quintuples.", 21, t["ink2"])
    x0, x1, top = 190, 830, 250
    X = lambda v: x0 + v / 15000 * (x1 - x0)
    for v in (0, 5000, 10000, 15000):
        s.line(X(v), top - 24, X(v), 440, t["grid"])
        s.text(X(v), 464, f"{v:,}", 13, t["ink2"], anchor="middle")
    s.text((x0 + x1) / 2, 490, "tokens spent per correct answer", 14, t["ink2"], anchor="middle")
    for y, lab, d, fill, dl in ((290, "Thinking off", off, False, 0.1), (385, "Thinking on", on, True, 0.5)):
        s.text(56, y + 5, lab, 17, weight=600)
        s.grow(X(d["C_en"]), y, X(d["C_grp"]), y, t["soft"], 12, dl)
        s.dot(X(d["C_en"]), y, t["en"], fill, 9)
        s.dot(X(d["C_grp"]), y, t["orange"], fill, 9, dl + 1.0)
        s.text((X(d["C_en"]) + X(d["C_grp"])) / 2, y - 18, f'+{d["D"]:,.0f}', 19, weight=700, anchor="middle")
        s.text(X(d["C_en"]), y + 32, f'{d["C_en"]:,.0f}', 14, t["ink2"], anchor="middle")
        s.text(X(d["C_grp"]), y + 32, f'{d["C_grp"]:,.0f}', 14, t["ink2"], anchor="middle")
    s.dot(196, 222, t["en"], r=6); s.text(208, 227, "English", 14)
    s.dot(284, 222, t["orange"], r=6); s.text(296, 227, "nine African languages, pooled", 14)
    for y, big, small, sub in ((222, f'{off["S"]:.1f}× → {on["S"]:.1f}×', "ratio to English", "looks unchanged"),
                               (358, f'×{w["mult"]:.2f}', "absolute gap", f'95% interval {w["mult_ci"][0]:.2f} to {w["mult_ci"][1]:.2f}')):
        s.rect(890, y, 254, 118, t["card"], 12, f'stroke="{t["grid"]}"')
        s.text(912, y + 30, small, 14, t["ink2"], 600)
        s.text(911, y + 70, big, 32, t["ink"] if y < 300 else t["orange"], 750)
        s.text(912, y + 98, sub, 14, t["ink2"])
    s.save(f"hero-{mode}.svg")


def languages(mode):
    t = THEME[mode]
    q = L[(L.model == "Qwen3-14B-AWQ") & L.cond.isin(["think", "nothink"])].pivot(index="lang", columns="cond", values=["C", "correct"]).dropna()
    q = q.sort_values(("C", "think"))
    col = lambda l: t["en"] if l == "mgsm_en" else t["orange"] if l.startswith("afri") or l == "mgsm_sw" else \
        t["aqua"] if l in ("mgsm_th", "mgsm_bn", "mgsm_te") else t["blue"]
    h = 150 + 29 * len(q) + 62
    s = Svg(1200, h, t, "Tokens per correct answer by language, thinking off and on, Qwen3-14B")
    s.text(40, 48, "A correct answer costs far more in most African languages", 24, weight=700)
    s.text(40, 76, "Tokens per correct answer (log scale), Qwen3-14B, 100 parallel questions per language", 15, t["ink2"])
    x0, x1, top, bot = 160, 900, 138, 138 + 29 * len(q)
    X = lambda v: x0 + (math.log10(v) - math.log10(250)) / (math.log10(120000) - math.log10(250)) * (x1 - x0)
    for v in (300, 1000, 3000, 10000, 30000, 100000):
        s.line(X(v), top - 12, X(v), bot, t["grid"])
        s.text(X(v), bot + 22, f"{v:,}", 13, t["ink2"], anchor="middle")
    s.text(1045, top - 34, "correct out of 100", 14, t["ink2"], 600, "middle")
    s.text(1010, top - 14, "off", 13, t["ink2"], anchor="end"); s.text(1080, top - 14, "on", 13, t["ink2"], anchor="end")
    for k, (l, r) in enumerate(q.iterrows()):
        y = top + 12 + 29 * k
        a, b = r[("C", "nothink")], r[("C", "think")]
        s.text(148, y + 5, NAME[l], 14.5, weight=700 if col(l) in (t["orange"], t["en"]) else 400, anchor="end")
        s.line(X(a), y, X(b), y, col(l), 3, 'opacity=".35"')
        s.dot(X(a), y, col(l), False, 6); s.dot(X(b), y, col(l), True, 7.5)
        s.text(1010, y + 5, f'{int(r[("correct", "nothink")])}', 14, t["ink2"], anchor="end", extra='font-variant-numeric="tabular-nums"')
        s.text(1080, y + 5, f'{int(r[("correct", "think")])}', 14, weight=600, anchor="end", extra='font-variant-numeric="tabular-nums"')
    y = bot + 46
    x = 160
    for lab, c, f, dx in (("thinking off", t["ink2"], False, 118), ("thinking on", t["ink2"], True, 130), ("English", t["en"], True, 88),
                          ("high-resource", t["blue"], True, 130), ("mid-resource", t["aqua"], True, 124), ("African", t["orange"], True, 80)):
        s.dot(x, y - 4, c, f, 6); s.text(x + 12, y + 1, lab, 14, t["ink2"]); x += dx
    s.save(f"languages-{mode}.svg")


def lenses(mode):
    t = THEME[mode]
    rows = R["report_rows"]
    s = Svg(1200, 430, t, "The ratio and the gap give different verdicts on the same change")
    s.text(40, 48, "Same switch, two verdicts", 24, weight=700)
    s.text(40, 76, "What turning thinking on does to each language's cost per correct answer, relative to English", 15, t["ink2"])
    P = [("Swahili", rows["mgsm_sw|nothink"], rows["mgsm_sw|think"], "The ratio says it helped. The gap nearly doubled."),
         ("Hausa", rows["afri_hau|nothink"], rows["afri_hau|think"], "The ratio saw nothing. The gap grew fivefold."),
         ("Nine languages pooled", G["nothink"], G["think"], "Pooled, the ratio hides a 4.8-fold gap.")]
    assert abs(G["widening"]["mult"] - 4.8) < .05
    for k, (n, a, b, msg) in enumerate(P):
        x = 40 + k * 380
        s.rect(x, 100, 360, 300, t["card"], 12, f'stroke="{t["grid"]}"')
        s.text(x + 22, 134, n, 19, weight=700)
        for j, (lab, va, vb, f, c) in enumerate((("ratio to English", a["S"], b["S"], "{:.1f}×", t["blue"]),
                                                 ("gap in tokens", a["D"], b["D"], "+{:,.0f}", t["orange"]))):
            xa, xb = (x + 48, x + 128) if j == 0 else (x + 226, x + 316)
            m = max(va, vb)
            Y = lambda v: 324 - 110 * v / m
            s.text((xa + xb) / 2, 166, lab, 14, t["ink2"], 600, "middle")
            s.line(xa - 14, 324, xb + 14, 324, t["axis"])
            s.line(xa, 214, xa, 324, t["grid"]); s.line(xb, 214, xb, 324, t["grid"])
            s.grow(xa, Y(va), xb, Y(vb), c, 4, 0.2 * k)
            s.dot(xa, Y(va), c, False, 7); s.dot(xb, Y(vb), c, True, 8)
            if vb > va:  # rising line: keep the label clear of it
                s.text(xa - 13, Y(va) + 5, f.format(va), 15, weight=600, anchor="end")
            else:
                s.text(xa, Y(va) - 15, f.format(va), 15, weight=600, anchor="middle")
            s.text(xb, Y(vb) - 15, f.format(vb), 15, weight=700, anchor="middle")
            s.text(xa, 343, "off", 13, t["ink2"], anchor="middle"); s.text(xb, 343, "on", 13, t["ink2"], anchor="middle")
        s.text(x + 22, 380, msg, 14.5)
    s.save(f"lenses-{mode}.svg")


def causes(mode):
    t = THEME[mode]
    d = R["decomp"]["Qwen3-14B-AWQ"]["think"]
    s = Svg(1200, 330, t, "What the disparity consists of, and what translating first does")
    s.text(40, 48, "Mostly wrong answers, not long prompts", 22, weight=700)
    s.text(40, 74, f'Share of the {d["S"]:.1f}× disparity (Qwen3-14B, thinking on)', 15, t["ink2"])
    x, W = 40.0, 520
    for lab, v, c, tc in (("prompt", d["input"], t["en"], None), ("output length", d["output"], t["mute"], t["onmute"]), ("accuracy", d["accuracy"], t["orange"], "#ffffff")):
        w = v * W
        s.rect(x, 110, max(w - 2, 3), 70, c, 3)
        if tc:
            s.text(x + w / 2, 141, f"{100 * v:.0f}%", 22, tc, 700, "middle"); s.text(x + w / 2, 163, lab, 14, tc, 400, "middle")
        else:
            s.line(x + 2, 184, x + 2, 206, t["ink2"]); s.text(x, 224, f"prompt length: {100 * v:.0f}%", 14, t["ink2"])
        x += w
    f = R["fertility"]
    s.text(40, 270, f'Telugu questions take {f["mgsm_te"]:.1f}× the tokens of English ones, but a correct answer', 14.5)
    s.text(40, 292, f'costs {R["lang_S_14b_think"]["mgsm_te"]["S"]:.1f}×. Hausa questions take {f["afri_hau"]:.1f}×, and a correct answer costs {R["lang_S_14b_think"]["afri_hau"]["S"]:.0f}×.', 14.5)
    s.line(600, 40, 600, 296, t["grid"])
    s.text(640, 48, "Translating first helps some and harms others", 22, weight=700)
    s.text(640, 74, "Qwen3-1.7B accuracy: original question (hollow), machine-translated (filled)", 15, t["ink2"])
    q = R["tt"]["Qwen3-1.7B"]
    X = lambda v: 800 + v * 300
    for v in (0, .25, .5, .75, 1):
        s.line(X(v), 104, X(v), 262, t["grid"]); s.text(X(v), 284, f"{100 * v:.0f}%", 13, t["ink2"], anchor="middle")
    for k, (n, g, c) in enumerate((("4 African", q["gain_african"], t["orange"]), ("6 high-resource", q["gain_high"], t["blue"]),
                                   ("English", q["en_selftranslate"], t["en"]))):
        y = 128 + 54 * k
        a, b = g["acc_a"], g["acc_b"]
        s.text(780, y + 5, n, 15, weight=600, anchor="end")
        s.grow(X(a), y, X(b), y, c, 4, 0.2 * k)
        s.dot(X(a), y, c, False, 7); s.dot(X(b), y, c, True, 8)
        s.text(1120, y + 5, f"{100 * g['gain']:+.0f}".replace("-", "−"), 17, weight=700)
    s.text(1120, 102, "points", 13, t["ink2"])
    s.save(f"causes-{mode}.svg")


for m in THEME:
    hero(m); languages(m); lenses(m); causes(m)
print("wrote", len(THEME) * 4, "SVGs to assets/")
