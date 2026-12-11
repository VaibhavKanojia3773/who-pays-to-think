"""LaTeX tables from experiments/e1_reasoning_tax/core.json and core_ledger.csv (paper_core.py). Never edit outputs.
tables/tab_gap.tex      : main result, every switchable checkpoint (matched African languages, strict scoring).
tables/tab_coverage.tex : appendix coverage matrix (checkpoint x language x preset, complete 100-item cells).
tables/tab_ledger.tex   : appendix per-language ledger for Qwen3-8B and Qwen3-14B-AWQ (correct counts and costs)."""
import os, json
import pandas as pd
import figstyle as fs

TD = os.path.join(os.path.dirname(fs.OUT), "tables")
os.makedirs(TD, exist_ok=True)
R = json.load(open(os.path.join(fs.DATA, "core.json"), encoding="utf-8"))
L = pd.read_csv(os.path.join(fs.DATA, "core_ledger.csv"))
NICE = {"Qwen3-1.7B": "Qwen3-1.7B", "SmolLM3-3B": "SmolLM3-3B", "Qwen3-4B": "Qwen3-4B", "Qwen3-8B": "Qwen3-8B",
        "Qwen3-14B-AWQ": "Qwen3-14B-AWQ", "DeepSeek-R1-Distill-Qwen-7B": "R1-Distill-Qwen-7B",
        "Phi-4-mini-reasoning": "Phi-4-mini-reasoning"}
SHORT = {"afri_amh": "amh", "afri_ewe": "ewe", "afri_hau": "hau", "afri_ibo": "ibo", "afri_kin": "kin", "afri_lin": "lin",
         "afri_lug": "lug", "afri_orm": "orm", "afri_sna": "sna", "afri_sot": "sot", "afri_twi": "twi", "afri_wol": "wol",
         "afri_xho": "xho", "afri_yor": "yor", "afri_zul": "zul", "mgsm_sw": "swa"}

# ---- main gap table
rows = [r"\begin{tabular}{@{}l r rr rr rr r@{}}", r"\toprule",
        r" & & \multicolumn{2}{c}{Ratio to English} & \multicolumn{2}{c}{Gap (tokens)} & \multicolumn{2}{c}{Accuracy, African} & Gap widening \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
        r"Checkpoint & $n$ & off & on & off & on & off & on & on / off [95\% CI] \\", r"\midrule"]
for m in ["Qwen3-14B-AWQ", "Qwen3-8B", "Qwen3-4B", "Qwen3-1.7B", "SmolLM3-3B"]:
    g = R["gap"][m]["african"]
    o, n, w = g["nothink"], g["think"], g["widening"]
    fmtS = lambda s: f"{s:.1f}" if s < 20 else f"{s:.0f}"
    rows.append(f"{NICE[m]} & {len(g['langs'])} & {fmtS(o['S'])} & {fmtS(n['S'])} & {o['D']:,.0f} & {n['D']:,.0f} & "
                f"{100 * o['acc_grp']:.1f} & {100 * n['acc_grp']:.1f} & "
                f"\\textbf{{{w['mult']:.2f}}} [{w['mult_ci'][0]:.2f}, {w['mult_ci'][1]:.2f}] \\\\")
rows += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TD, "tab_gap.tex"), "w", encoding="utf-8").write("\n".join(rows) + "\n")

# ---- coverage matrix (appendix)
langs = ["mgsm_en", "mgsm_de", "mgsm_es", "mgsm_fr", "mgsm_ru", "mgsm_zh", "mgsm_ja", "mgsm_th", "mgsm_bn", "mgsm_te",
         "mgsm_sw", "afri_amh", "afri_ewe", "afri_hau", "afri_ibo", "afri_kin", "afri_lin", "afri_yor", "afri_zul",
         "afri_lug", "afri_orm", "afri_sna", "afri_sot", "afri_twi", "afri_wol", "afri_xho"]
cov = R["coverage"]
mods = ["Qwen3-1.7B", "SmolLM3-3B", "Qwen3-4B", "Qwen3-8B", "Qwen3-14B-AWQ", "DeepSeek-R1-Distill-Qwen-7B", "Phi-4-mini-reasoning"]
head = " & ".join(r"\rotatebox{90}{" + (SHORT.get(l) or l.split("_")[1]) + "}" for l in langs)
rows = [r"\begin{tabular}{@{}l" + "c" * len(langs) + r"@{}}", r"\toprule", "Checkpoint & " + head + r" \\", r"\midrule"]
for m in mods:
    c = cov[m]
    on, off = set(c.get("think", [])), set(c.get("nothink", []))
    sym = []
    for l in langs:
        sym.append(r"$\bullet$" if (l in on and l in off) else r"$\circ$" if l in off else r"$\triangle$" if l in on else "")
    rows.append(NICE[m] + " & " + " & ".join(sym) + r" \\")
rows += [r"\midrule"]
for m, x in (("Qwen3-1.7B", "think_tt"), ("Qwen3-4B", "think_tt")):
    s = set(cov[m].get(x, []))
    rows.append(f"{NICE[m]}, transl. test & " + " & ".join(r"$\ast$" if l in s else "" for l in langs) + r" \\")
for m in ("Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B"):
    s = set(cov[m].get("think_en", []))
    rows.append(f"{NICE[m]}, Eng. instr. & " + " & ".join(r"$\ast$" if l in s else "" for l in langs) + r" \\")
rows += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TD, "tab_coverage.tex"), "w", encoding="utf-8").write("\n".join(rows) + "\n")

# ---- per-language ledger (appendix): correct/100 and tokens per correct, off / on, two checkpoints
rows = [r"\begin{tabular}{@{}l rrrr rrrr@{}}", r"\toprule",
        r" & \multicolumn{4}{c}{Qwen3-8B} & \multicolumn{4}{c}{Qwen3-14B-AWQ} \\", r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
        r"Language & \multicolumn{2}{c}{correct / 100} & \multicolumn{2}{c}{tokens per correct} & \multicolumn{2}{c}{correct / 100} & \multicolumn{2}{c}{tokens per correct} \\",
        r" & off & on & off & on & off & on & off & on \\", r"\midrule"]
order = sorted({l for l in L.lang}, key=lambda l: (["en", "high", "mid", "african"].index(fs.tier(l)), fs.short(l)))
for l in order:
    cells, ok = [], False
    for m in ["Qwen3-8B", "Qwen3-14B-AWQ"]:
        x = L[(L.model == m) & (L.lang == l)].set_index("cond")
        if {"think", "nothink"} <= set(x.index):
            ok = True
            fC = lambda v: "--" if pd.isna(v) else f"{v:,.0f}"
            cells += [f"{int(x.loc['nothink', 'correct'])}", f"{int(x.loc['think', 'correct'])}",
                      fC(x.loc["nothink", "C"]), fC(x.loc["think", "C"])]
        else:
            cells += ["--"] * 4
    if ok:
        rows.append(f"{fs.LANG_NAME[fs.short(l)]} & " + " & ".join(cells) + r" \\")
rows += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TD, "tab_ledger.tex"), "w", encoding="utf-8").write("\n".join(rows) + "\n")

# ---- proposed reporting row, filled with three languages for Qwen3-14B-AWQ (Discussion)
rows = [r"\begin{tabular}{@{}ll r rr r r r r@{}}", r"\toprule",
        r" & & Correct / & \multicolumn{2}{c}{Tokens / request} & Tokens per & Ratio to & Gap to & \\",
        r"\cmidrule(lr){4-5}",
        r"Language & Preset & requests & prompt & output & correct & English & English & Failed \\",
        r"\midrule"]
names = {"mgsm_en": "English", "mgsm_sw": "Swahili", "afri_hau": "Hausa"}
for c, cname in [("nothink", "off"), ("think", "on")]:
    for l in ["mgsm_en", "mgsm_sw", "afri_hau"]:
        r = R["report_rows"][f"{l}|{c}"]
        assert r["zero_draws"] == 0
        ratio = "1 (ref.)" if l == "mgsm_en" else f"{r['S']:.1f}"
        gap = "0 (ref.)" if l == "mgsm_en" else f"+{r['D']:,.0f}"
        rows.append(f"{names[l]} & {cname} & {r['correct']} / {r['n']} & {r['prompt']:.0f} & {r['out']:,.0f} & "
                    f"{r['C']:,.0f} & {ratio} & {gap} & {r['length'] + r['unparsed']} \\\\")
        iv = lambda v, f: r"{\scriptsize [" + f.format(v[0]) + ", " + f.format(v[1]) + "]}"
        ref = l == "mgsm_en"
        rows.append(f" & & & & & {iv(r['C_ci'], '{:,.0f}')} & {'' if ref else iv(r['S_ci'], '{:.1f}')} & "
                    f"{'' if ref else iv(r['D_ci'], '{:,.0f}')} & \\\\")
    if c == "nothink":
        rows.append(r"\addlinespace")
rows += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TD, "tab_report.tex"), "w", encoding="utf-8").write("\n".join(rows) + "\n")
print("wrote", TD)
