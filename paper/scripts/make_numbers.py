"""Generate paper/numbers.tex from results/core.json (written by paper_core.py).
Every number in the prose is one of these macros; never type a result into the .tex files.
"""
import os, json
import figstyle as fs

R = json.load(open(os.path.join(fs.DATA, "core.json"), encoding="utf-8"))
OUT = os.path.join(os.path.dirname(fs.OUT), "numbers.tex")
M = {}
NM = {"Qwen3-1.7B": "OneSeven", "SmolLM3-3B": "Smol", "Qwen3-4B": "Four", "Qwen3-8B": "Eight",
      "Qwen3-14B-AWQ": "Fourteen", "DeepSeek-R1-Distill-Qwen-7B": "Rone", "Phi-4-mini-reasoning": "Phi"}
LN = {"mgsm_en": "En", "afri_hau": "Hau", "afri_yor": "Yor", "afri_ibo": "Ibo", "afri_amh": "Amh", "afri_ewe": "Ewe",
      "afri_kin": "Kin", "afri_lin": "Lin", "afri_zul": "Zul", "mgsm_sw": "Sw", "mgsm_te": "Te", "mgsm_bn": "Bn", "mgsm_th": "Th"}


def put(k, v, f="{:.1f}"):
    assert k.isalpha(), k
    s = v if isinstance(v, str) else f.format(v)
    if not isinstance(v, str):
        if s.lstrip("+-").replace("0", "").replace(".", "") == "":  # rounds to zero: no sign ("-0.0" -> "0.0")
            s = s.lstrip("+-")
        elif s.startswith("-"):  # typographic minus, not a hyphen
            s = r"\textminus{}" + s[1:]
        s = s.replace(",", "{,}")  # thousands separator that also sets correctly inside math mode
    M[k] = s


def pct(x):
    return 100 * x


sc = R["scoring"]
put("NumRows", sc["n_rows"], "{:,d}"); put("NumModels", sc["n_models"], "{:d}")
put("NumLangs", sc["n_langs"], "{:d}"); put("NumAfrican", sc["n_african"], "{:d}")
put("NumLenientOnly", sc["lenient_only"], "{:d}"); put("NumLenientAtLength", sc["lenient_correct_at_length"], "{:d}")

# headline gap analysis, every toggle model, African tier; high/mid ratios
for m, d in R["gap"].items():
    n = NM[m]
    for t, T in (("african", "Afr"), ("high", "High"), ("mid", "Mid")):
        if t not in d:
            continue
        g = d[t]
        for c, C in (("nothink", "Off"), ("think", "On")):
            x = g[c]
            put(f"S{T}{n}{C}", x["S"], "{:.1f}" if x["S"] < 20 else "{:.0f}")
            put(f"S{T}{n}{C}Lo", x["S_ci"][0]); put(f"S{T}{n}{C}Hi", x["S_ci"][1])
            if t == "african":
                put(f"C{n}En{C}", x["C_en"], "{:,.0f}"); put(f"C{n}Afr{C}", x["C_grp"], "{:,.0f}")
                put(f"D{n}{C}", x["D"], "{:,.0f}")
                put(f"D{n}{C}Lo", x["D_ci"][0], "{:,.0f}"); put(f"D{n}{C}Hi", x["D_ci"][1], "{:,.0f}")
                put(f"Acc{n}Afr{C}", pct(x["acc_grp"]), "{:.1f}"); put(f"Acc{n}En{C}", pct(x["acc_en"]), "{:.0f}")
                put(f"Cor{n}Afr{C}", x["correct_grp"], "{:d}"); put(f"Att{n}Afr", x["attempts_grp"], "{:d}")
                put(f"Tok{n}En{C}", x["mean_tok_en"], "{:,.0f}"); put(f"Tok{n}Afr{C}", x["mean_tok_grp"], "{:,.0f}")
        if t == "african":
            w = g["widening"]
            put(f"W{n}", w["mult"], "{:.2f}"); put(f"W{n}Lo", w["mult_ci"][0], "{:.2f}"); put(f"W{n}Hi", w["mult_ci"][1], "{:.2f}")
            put(f"WDiff{n}", w["diff"], "{:,.0f}"); put(f"WDiff{n}Lo", w["diff_ci"][0], "{:,.0f}"); put(f"WDiff{n}Hi", w["diff_ci"][1], "{:,.0f}")
            put(f"SRatio{n}", w["S_ratio"], "{:.2f}"); put(f"SRatio{n}Lo", w["S_ratio_ci"][0], "{:.2f}"); put(f"SRatio{n}Hi", w["S_ratio_ci"][1], "{:.2f}")
            put(f"NAfr{n}", len(g["langs"]), "{:d}")
for m, g in R["gap_qtok"].items():
    put(f"WQ{NM[m]}", g["widening"]["mult"], "{:.2f}")
for m, g in R["gap_lenient"].items():
    put(f"WLen{NM[m]}", g["widening"]["mult"], "{:.2f}")
    put(f"WLen{NM[m]}Lo", g["widening"]["mult_ci"][0], "{:.2f}"); put(f"WLen{NM[m]}Hi", g["widening"]["mult_ci"][1], "{:.2f}")
for m, g in R["gap_loo"].items():
    put(f"WLoo{NM[m]}Min", g["min"], "{:.2f}"); put(f"WLoo{NM[m]}Max", g["max"], "{:.2f}")
for m, g in R["think_only"].items():
    put(f"SAfr{NM[m]}On", g["think"]["S"], "{:.0f}" if g["think"]["S"] >= 20 else "{:.1f}")
    put(f"NAfr{NM[m]}", len(g["langs"]), "{:d}")
for m, g in R["scale_common"]["by_model"].items():
    put(f"SCommon{NM[m]}On", g["think"]["S"]); put(f"SCommon{NM[m]}Off", g["nothink"]["S"])
    put(f"WCommon{NM[m]}", g["widening"]["mult"])

# returns
for m, d in R["returns"].items():
    n = NM[m]
    for k, K in (("african", "Afr"), ("african_core", "Core"), ("high", "High")):
        g = d.get(k)
        if not g:
            continue
        put(f"Gain{n}{K}", pct(g["gain"]), "{:+.1f}")
        put(f"Gain{n}{K}Lo", pct(g["gain_ci"][0]), "{:+.1f}"); put(f"Gain{n}{K}Hi", pct(g["gain_ci"][1]), "{:+.1f}")
        put(f"AccOff{n}{K}", pct(g["acc_a"]), "{:.1f}"); put(f"AccOn{n}{K}", pct(g["acc_b"]), "{:.1f}")
    sw = d["per_lang"].get("mgsm_sw")
    if sw:
        put(f"Sw{n}Off", pct(sw["acc_a"]), "{:.0f}"); put(f"Sw{n}On", pct(sw["acc_b"]), "{:.0f}")
ro = R["roi"]
put("RoiCells", ro["n_cells"], "{:d}")
lab = {"<15%": "Floor", "15-35%": "Low", "35-60%": "Mid", "60-85%": "Upper", ">=85%": "Top"}
for key, K in (("same", ""), ("split_a", "A"), ("split_b", "B")):
    for b in ro[key]:
        put(f"Roi{lab[b['bin']]}{K}N", b["n"], "{:d}")
        if b["gain"] is not None:
            put(f"Roi{lab[b['bin']]}{K}Gain", b["gain"], "{:+.1f}")
for b, v in ro["mult_by_bin"].items():
    put(f"Roi{lab[b]}Mult", v)
put("RoiFloorAfrShare", pct(ro["floor_african_share"]), "{:.0f}")

# decomposition
for m, d in R["decomp"].items():
    for c, C in (("think", "On"), ("nothink", "Off")):
        x = d[c]
        put(f"Dec{NM[m]}{C}In", pct(x["input"])); put(f"Dec{NM[m]}{C}Out", pct(x["output"])); put(f"Dec{NM[m]}{C}Acc", pct(x["accuracy"]))
        put(f"Dec{NM[m]}{C}PromptEn", x["mean_prompt_en"], "{:.0f}"); put(f"Dec{NM[m]}{C}PromptAfr", x["mean_prompt_grp"], "{:.0f}")
        put(f"Dec{NM[m]}{C}OutEn", x["mean_out_en"], "{:,.0f}"); put(f"Dec{NM[m]}{C}OutAfr", x["mean_out_grp"], "{:,.0f}")
for l, v in R["fertility"].items():
    put(f"Fert{LN[l]}", v)
put("FertAfrMed", R["fertility_afr"]["median"]); put("FertAfrMin", R["fertility_afr"]["min"]); put("FertAfrMax", R["fertility_afr"]["max"])
for l, v in R["lang_S_14b_think"].items():
    put(f"SLang{LN[l]}", v["S"], "{:.0f}" if v["S"] >= 10 else "{:.1f}")
    put(f"CorLang{LN[l]}", v["correct_grp"], "{:d}")
for m, v in R["waste"].items():
    put(f"Waste{NM[m]}En", pct(v["en"]), "{:.0f}"); put(f"Waste{NM[m]}Min", pct(v["core_min"]), "{:.0f}"); put(f"Waste{NM[m]}Max", pct(v["core_max"]), "{:.0f}")
for m, v in R["length_stops"].items():
    for c, C in (("think", "On"), ("nothink", "Off")):
        put(f"LenStop{NM[m]}{C}", pct(v[c]["african"]), "{:.1f}")
        put(f"Pmax{NM[m]}{C}", v[c]["p95_out_african"], "{:,.0f}")
for m, v in R["outcomes_matched"].items():
    for c, C in (("think", "On"), ("nothink", "Off")):
        tot = sum(v[c].values())
        put(f"Wrong{NM[m]}{C}", pct(v[c].get("wrong", 0) / (tot - v[c].get("correct", 0))), "{:.0f}")

# traces
for m, v in R["trace"].items():
    if "pp_per_half" in v:
        put(f"Tr{NM[m]}", v["pp_per_half"], "{:+.1f}"); put(f"Tr{NM[m]}Lo", v["ci"][0], "{:+.1f}"); put(f"Tr{NM[m]}Hi", v["ci"][1], "{:+.1f}")
        put(f"Tr{NM[m]}N", v["n"], "{:,d}")
put("TrNSig", sum(1 for v in R["trace"].values() if "ci" in v and v["ci"][0] > 0), "{:d}")
put("TrNFit", sum(1 for v in R["trace"].values() if "ci" in v), "{:d}")
for m, v in R["trace_share_english"].items():
    put(f"EnTrace{NM[m]}Min", pct(v), "{:.0f}")
for m, v in R["recall"].items():
    put(f"Rec{NM[m]}En", pct(v["en"]), "{:.0f}"); put(f"Rec{NM[m]}Min", pct(v["afr_core_min"]), "{:.0f}"); put(f"Rec{NM[m]}Max", pct(v["afr_core_max"]), "{:.0f}")
put("RecNllbMin", pct(R["recall_nllb"]["min"]), "{:.0f}"); put("RecNllbMax", pct(R["recall_nllb"]["max"]), "{:.0f}")

# translate-test pilot
for m, v in R["tt"].items():
    n = NM[m]
    for c, C in (("think", "Direct"), ("think_tt", "TT")):
        a = v["arms"][c]
        put(f"TT{n}{C}C", a["C"], "{:,.0f}"); put(f"TT{n}{C}Cor", a["correct"], "{:d}"); put(f"TT{n}Att", a["attempts"], "{:d}")
        put(f"TT{n}{C}S", a["S_vs_direct_en"])
    put(f"TT{n}CEn", v["C_en_direct"], "{:,.0f}")
    for k, K in (("gain_african", "Afr"), ("gain_high", "High"), ("en_selftranslate", "En")):
        g = v[k]
        put(f"TT{n}{K}Gain", pct(g["gain"]), "{:+.1f}")
        put(f"TT{n}{K}Lo", pct(g["gain_ci"][0]), "{:+.1f}"); put(f"TT{n}{K}Hi", pct(g["gain_ci"][1]), "{:+.1f}")
        put(f"TT{n}{K}AccA", pct(g["acc_a"]), "{:.1f}"); put(f"TT{n}{K}AccB", pct(g["acc_b"]), "{:.1f}")
for m, v in R["think_en"].items():
    for k, K in (("african", "Afr"), ("high", "High")):
        g = v[k]
        put(f"InstrEn{NM[m]}{K}", pct(g["gain"]), "{:+.1f}")
        put(f"InstrEn{NM[m]}{K}Lo", pct(g["gain_ci"][0]), "{:+.1f}"); put(f"InstrEn{NM[m]}{K}Hi", pct(g["gain_ci"][1]), "{:+.1f}")
        put(f"InstrEn{NM[m]}{K}N", g["n_langs"], "{:d}")
for l, v in R["tariff"].items():
    put(f"Usd{LN[l]}", v["usd_per_1000_correct"], "{:.2f}")

put("KjEn", R["energy"]["mgsm_en"]["kj_per_correct"]); put("KjHau", R["energy"]["afri_hau"]["kj_per_correct"])
put("KjEnCor", R["energy"]["mgsm_en"]["correct"], "{:d}"); put("KjHauCor", R["energy"]["afri_hau"]["correct"], "{:d}")
rb = R["recall_bins"]
put("RecHighN", rb["high_n"], "{:d}"); put("RecHighSw", rb["high_sw"], "{:d}"); put("RecLowN", rb["low_n"], "{:,d}")
put("RecHighAcc", 100 * rb["high_acc"], "{:.0f}"); put("RecLowAcc", 100 * rb["low_acc"], "{:.0f}")
te = R["tt_energy"]
put("TTJTransMin", te["translate_min_kj"]); put("TTJTransMax", te["translate_max_kj"])
put("TTJSolverMin", te["solver_min_kj"], "{:.0f}"); put("TTJSolverMax", te["solver_max_kj"], "{:.0f}")
put("TTJShare", 100 * te["share"], "{:.1f}")
put("FootKwh", R["footprint"]["kwh"]); put("FootHours", R["footprint"]["batch_hours"], "{:.0f}")
put("FootBatches", R["footprint"]["n_batches"], "{:d}")

# how much thinking multiplies the cost of a correct answer, per group
for m in ("Qwen3-14B-AWQ", "Qwen3-8B"):
    d = R["gap"][m]["african"]
    for k_, K in (("C_en", "En"), ("C_grp", "Afr")):
        put(f"Grow{NM[m]}{K}", d["think"][k_] / d["nothink"][k_], "{:.2f}")
# reporting-row table (Discussion): point estimates per preset and the paired on/off change
for l, T in (("afri_hau", "Hau"), ("mgsm_sw", "Sw")):
    for c, C in (("nothink", "Off"), ("think", "On")):
        x = R["report_rows"][f"{l}|{c}"]
        put(f"Rep{T}S{C}", x["S"]); put(f"Rep{T}D{C}", x["D"], "{:,.0f}")
    x = R["report_change"][l]
    for q, Q, f in (("RR", "RR", "{:.2f}"), ("W", "W", "{:.1f}")):
        put(f"Rep{T}{Q}", x[q], f); put(f"Rep{T}{Q}Lo", x[q + "_ci"][0], f); put(f"Rep{T}{Q}Hi", x[q + "_ci"][1], f)

with open(OUT, "w", encoding="utf-8") as f:
    f.write("% AUTO-GENERATED by scripts/make_numbers.py from results/core.json -- do not edit\n")
    for k in sorted(M):
        f.write(f"\\newcommand{{\\{k}}}{{{M[k]}}}\n")
print(f"wrote {len(M)} macros to {OUT}")
