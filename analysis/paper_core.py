"""Single source of every number in the paper (E1, "Who Pays to Think?").

Inputs  (data/)   : items.parquet (one row per model x cond x lang x item), outputs.parquet (full generated text),
                    trace_diagnostics.parquet, question_length.csv, nllb_recall.csv, energy_*.csv.
Outputs (results/): core.json (all paper numbers), core_ledger.csv (per model x cond x lang cells), core_roi_split.csv,
                    core_items.parquet (strict labels), core_decomp_lang.csv.

Conventions (fixed here, used everywhere):
  * items: MGSM / AfriMGSM ids 0..99; a (model, cond, lang) cell is used only if it has all 100 ids.
  * tokens per attempt = prompt_tokens (rendered chat prompt, incl. instruction and template) + out_tokens.
  * STRICT score (primary): the response must end normally (finish == "stop"); in thinking conditions it must
    close the thinking block ("</think>"); the answer is parsed from the text after "</think>" only (last \\boxed{}
    number, else last number), and must equal the gold answer. The scorer saved during the runs ("lenient") could
    fall back to numbers inside an unterminated trace; it is kept as a sensitivity analysis.
  * cost per correct C = sum(tokens) / sum(correct) over a fixed set of items (and languages, pooled);
    relative disparity S = C_group / C_en; absolute gap D = C_group - C_en; widening = D_on / D_off.
  * think vs nothink comparisons use the languages for which BOTH presets have all 100 ids (joined on id);
    an intervention X is compared with plain thinking on the languages both cover.
  * uncertainty: item bootstrap, 10,000 draws of the 100 ids with replacement, the same draw applied to every
    language and preset (seed 20261211); percentile intervals. Draws with zero successes in a group are counted
    and reported, never patched.
"""
import os, re, json, unicodedata
import numpy as np, pandas as pd

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
D, H = os.path.join(ROOT, "data"), os.path.join(ROOT, "results")  # inputs, outputs
os.makedirs(H, exist_ok=True)
SEED, B = 20261211, 10000
AFR = lambda l: l.startswith("afri_") or l == "mgsm_sw"
HIGH = {"mgsm_de", "mgsm_es", "mgsm_fr", "mgsm_ru", "mgsm_zh", "mgsm_ja"}
MID = {"mgsm_th", "mgsm_bn", "mgsm_te"}


def tier(l):
    return "en" if l == "mgsm_en" else "high" if l in HIGH else "mid" if l in MID else "african" if AFR(l) else "?"


NAME = {"afri_amh": "Amharic", "afri_ewe": "Ewe", "afri_hau": "Hausa", "afri_ibo": "Igbo", "afri_kin": "Kinyarwanda",
        "afri_lin": "Lingala", "afri_lug": "Luganda", "afri_orm": "Oromo", "afri_sna": "Shona", "afri_sot": "Sesotho",
        "afri_twi": "Twi", "afri_wol": "Wolof", "afri_xho": "Xhosa", "afri_yor": "Yoruba", "afri_zul": "Zulu",
        "mgsm_sw": "Swahili", "mgsm_en": "English", "mgsm_de": "German", "mgsm_es": "Spanish", "mgsm_fr": "French",
        "mgsm_ru": "Russian", "mgsm_zh": "Chinese", "mgsm_ja": "Japanese", "mgsm_th": "Thai", "mgsm_bn": "Bengali",
        "mgsm_te": "Telugu"}

# ---------------------------------------------------------------- strict rescoring
NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def to_ascii_digits(s):
    out = []
    for ch in s:
        if ch.isdigit() and not ("0" <= ch <= "9"):
            try:
                out.append(str(unicodedata.digit(ch))); continue
            except (TypeError, ValueError):
                pass
        out.append(ch)
    return "".join(out)


def parse_final(seg):
    t = to_ascii_digits(seg)
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", t)
    cand = boxed[-1] if boxed else t
    nums = NUM.findall(cand.replace(" ", "")) if boxed else NUM.findall(cand)
    if not nums:
        return None, bool(boxed)
    try:
        return float(nums[-1].replace(",", "").rstrip(".")), bool(boxed)
    except ValueError:
        return None, bool(boxed)


def strict_row(text, finish, cond, gold):
    thinking = cond != "nothink"
    if finish == "length":
        return False, "length"
    if thinking and "</think>" not in text:
        return False, "no_final"
    pred, _ = parse_final(text.split("</think>")[-1])
    if pred is None:
        return False, "no_answer"
    return (abs(pred - gold) < 1e-6), ("correct" if abs(pred - gold) < 1e-6 else "wrong")


I = pd.read_parquet(os.path.join(D, "items.parquet"))
I = I[I.id < 100].copy()
TX = pd.read_parquet(os.path.join(D, "outputs.parquet"), columns=["model", "cond", "lang", "id", "text"])
I = I.merge(TX, on=["model", "cond", "lang", "id"], how="left", validate="one_to_one")
assert I.text.notna().all()
sc = [strict_row(t, f, c, g) for t, f, c, g in zip(I.text, I.finish, I.cond, I.gold)]
I["correct_lenient"] = I.correct.astype(bool)
I["correct"] = [a for a, _ in sc]
I["outcome"] = [b for _, b in sc]
I["tok"] = I.prompt_tokens + I.out_tokens
I["tok_q"] = I.q_tokens + I.out_tokens
I["tier"] = I.lang.map(tier)
I = I.drop(columns="text")
full = I.groupby(["model", "cond", "lang"]).id.nunique()
full = full[full == 100].reset_index()[["model", "cond", "lang"]]
I = I.merge(full, on=["model", "cond", "lang"])  # complete cells only
I.to_parquet(os.path.join(H, "core_items.parquet"), index=False)  # strict labels for the figure scripts
R = {}  # everything the paper quotes
R["scoring"] = dict(
    n_rows=int(len(I)), n_models=int(I.model.nunique()), n_langs=int(I.lang.nunique()),
    n_african=int(I[I.tier == "african"].lang.nunique()),
    lenient_correct=int(I.correct_lenient.sum()), strict_correct=int(I.correct.sum()),
    lenient_only=int((I.correct_lenient & ~I.correct).sum()), strict_only=int((~I.correct_lenient & I.correct).sum()),
    lenient_correct_at_length=int((I.correct_lenient & (I.finish == "length")).sum()),
    outcomes=I.outcome.value_counts().to_dict())

# ---------------------------------------------------------------- bootstrap machinery
rng = np.random.default_rng(SEED)
W = np.stack([np.bincount(rng.integers(0, 100, 100), minlength=100) for _ in range(B)]).astype(float)  # B x 100


def per_id(g, col):
    """Sum of `col` over the languages in g, per item id (vector of length 100, ids 0..99)."""
    return g.groupby("id")[col].sum().reindex(range(100)).fillna(0).values


def cells(df, model, cond, langs, tokcol="tok"):
    g = df[(df.model == model) & (df.cond == cond) & df.lang.isin(langs)]
    assert g.groupby("lang").id.nunique().eq(100).all() and g.lang.nunique() == len(langs), (model, cond, langs)
    return per_id(g, tokcol), per_id(g, "correct")


def ci(v):
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def gap_analysis(model, langs, tokcol="tok", conds=("nothink", "think"), df=None):
    """Four cost cells (English / pooled group x two conditions), S, D, widening, with joint item bootstrap."""
    df = I if df is None else df
    out, boots = {}, {}
    for c in conds:
        te, ce = cells(df, model, c, ["mgsm_en"], tokcol)
        tg, cg = cells(df, model, c, langs, tokcol)
        Ce, Cg = te.sum() / ce.sum(), tg.sum() / cg.sum()
        bte, bce, btg, bcg = W @ te, W @ ce, W @ tg, W @ cg
        zero = int(((bce == 0) | (bcg == 0)).sum())
        with np.errstate(divide="ignore", invalid="ignore"):
            bCe, bCg = bte / bce, btg / bcg
        out[c] = dict(C_en=Ce, C_grp=Cg, S=Cg / Ce, D=Cg - Ce, acc_en=ce.sum() / 100, acc_grp=cg.sum() / (100 * len(langs)),
                      correct_en=int(ce.sum()), correct_grp=int(cg.sum()), attempts_grp=100 * len(langs),
                      S_ci=ci(bCg / bCe), D_ci=ci(bCg - bCe), zero_draws=zero,
                      mean_tok_en=te.sum() / 100, mean_tok_grp=tg.sum() / (100 * len(langs)))
        boots[c] = (bCe, bCg)
    if len(conds) == 2:
        a, b = conds
        (e0, g0), (e1, g1) = boots[a], boots[b]
        out["widening"] = dict(mult=out[b]["D"] / out[a]["D"], mult_ci=ci((g1 - e1) / (g0 - e0)),
                               diff=out[b]["D"] - out[a]["D"], diff_ci=ci((g1 - e1) - (g0 - e0)),
                               S_ratio=out[b]["S"] / out[a]["S"], S_ratio_ci=ci((g1 / e1) / (g0 / e0)))
    out["langs"] = sorted(langs)
    return out


def matched_langs(model, a="nothink", b="think", tiers=("african",)):
    have = lambda c: set(full[(full.model == model) & (full.cond == c)].lang)
    common = have(a) & have(b)
    assert "mgsm_en" in common, (model, a, b)
    return sorted(l for l in common if tier(l) in tiers)


# ---------------------------------------------------------------- 1. headline: widening of the absolute gap
TOGGLE = ["Qwen3-1.7B", "SmolLM3-3B", "Qwen3-4B", "Qwen3-8B", "Qwen3-14B-AWQ"]
R["gap"] = {}
for m in TOGGLE:
    R["gap"][m] = {t: gap_analysis(m, matched_langs(m, tiers=(t,))) for t in ("african", "high", "mid")
                   if matched_langs(m, tiers=(t,))}
R["gap_qtok"] = {m: gap_analysis(m, matched_langs(m), tokcol="tok_q") for m in ["Qwen3-8B", "Qwen3-14B-AWQ"]}
# lenient-score sensitivity for the headline models
LEN = I.assign(correct=I.correct_lenient)
R["gap_lenient"] = {m: gap_analysis(m, matched_langs(m), df=LEN) for m in ["Qwen3-8B", "Qwen3-14B-AWQ"]}
# leave-one-language-out (14B, 8B): widening multiplier range
R["gap_loo"] = {}
for m in ["Qwen3-8B", "Qwen3-14B-AWQ"]:
    L = matched_langs(m)
    vals = {l: gap_analysis(m, [x for x in L if x != l])["widening"]["mult"] for l in L}
    R["gap_loo"][m] = dict(min=min(vals.values()), max=max(vals.values()), by_lang=vals)
# thinking-only checkpoints (no toggle): S and D in thinking mode on all their African languages
R["think_only"] = {}
for m in ["DeepSeek-R1-Distill-Qwen-7B", "Phi-4-mini-reasoning"]:
    L = sorted(set(full[(full.model == m) & (full.cond == "think")].lang))
    af = [l for l in L if tier(l) == "african"]
    R["think_only"][m] = gap_analysis(m, af, conds=("think",))
# scale on the two African languages every Qwen3 size has in both presets
common2 = sorted(set.intersection(*[set(matched_langs(m)) for m in ["Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B", "Qwen3-14B-AWQ"]]))
R["scale_common"] = dict(langs=common2, by_model={m: gap_analysis(m, common2) for m in
                                                   ["Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B", "Qwen3-14B-AWQ"]})

# ---------------------------------------------------------------- 2. accuracy returns (item-clustered)
def acc_gain(model, langs, a="nothink", b="think", df=None):
    df = I if df is None else df
    pa = df[(df.model == model) & (df.cond == a) & df.lang.isin(langs)].pivot(index="id", columns="lang", values="correct")
    pb = df[(df.model == model) & (df.cond == b) & df.lang.isin(langs)].pivot(index="id", columns="lang", values="correct")
    d = (pb[langs].astype(float) - pa[langs].astype(float)).mean(axis=1).reindex(range(100)).values  # per-id mean change
    bd = (W @ d) / 100
    return dict(acc_a=float(pa.values.mean()), acc_b=float(pb.values.mean()), gain=float(d.mean()), gain_ci=ci(bd),
                n_langs=len(langs))


R["returns"] = {}
for m in ["Qwen3-8B", "Qwen3-14B-AWQ", "Qwen3-4B", "Qwen3-1.7B", "SmolLM3-3B"]:
    L = matched_langs(m)
    core = [l for l in L if l not in ("mgsm_sw", "afri_amh")]
    R["returns"][m] = dict(african=acc_gain(m, L), african_core=acc_gain(m, core) if core else None,
                           high=acc_gain(m, matched_langs(m, tiers=("high",))),
                           per_lang={l: acc_gain(m, [l]) for l in L})

# held-out split test of the "gain vs baseline" pattern (avoids regression to the mean from a shared axis)
rows = []
for m in TOGGLE:
    for l in matched_langs(m, tiers=("high", "mid", "african")):
        a = I[(I.model == m) & (I.cond == "nothink") & (I.lang == l)].set_index("id").correct.astype(float).sort_index()  # same order in both, so the masks below line up
        b = I[(I.model == m) & (I.cond == "think") & (I.lang == l)].set_index("id").correct.astype(float).sort_index()
        assert a.index.equals(b.index)
        ta = I[(I.model == m) & (I.cond == "nothink") & (I.lang == l)].tok.sum()
        tb = I[(I.model == m) & (I.cond == "think") & (I.lang == l)].tok.sum()
        odd, even = a.index % 2 == 1, a.index % 2 == 0
        rows.append(dict(model=m, lang=l, tier=tier(l), base=a.mean(), gain=(b - a).mean(), mult=tb / ta,
                         base_odd=a[odd].mean(), gain_even=(b - a)[even].mean(),
                         base_even=a[even].mean(), gain_odd=(b - a)[odd].mean()))
ROI = pd.DataFrame(rows)
BINS = [(0, .15, "<15%"), (.15, .35, "15-35%"), (.35, .60, "35-60%"), (.60, .85, "60-85%"), (.85, 1.01, ">=85%")]


def binned(base, gain):
    out = []
    for lo, hi, lab in BINS:
        s = (base >= lo) & (base < hi)
        out.append(dict(bin=lab, n=int(s.sum()), gain=float(100 * gain[s].mean()) if s.any() else None))
    return out


R["roi"] = dict(n_cells=len(ROI), same=binned(ROI.base, ROI.gain), split_a=binned(ROI.base_odd, ROI.gain_even),
                split_b=binned(ROI.base_even, ROI.gain_odd),
                floor_african_share=float((ROI[ROI.base < .15].tier == "african").mean()),
                top_african_share=float((ROI[ROI.base >= .85].tier == "african").mean()),
                mult_by_bin={lab: float(ROI[(ROI.base >= lo) & (ROI.base < hi)].mult.mean()) for lo, hi, lab in BINS})
ROI.to_csv(os.path.join(H, "core_roi_split.csv"), index=False)

# ---------------------------------------------------------------- 3. accounting decomposition (pooled, signed)
def decompose(model, cond, langs):
    g = I[(I.model == model) & (I.cond == cond)]
    e, x = g[g.lang == "mgsm_en"], g[g.lang.isin(langs)]
    pe, pg = e.prompt_tokens.mean(), x.prompt_tokens.mean()
    oe, og = e.out_tokens.mean(), x.out_tokens.mean()
    ae, ag = e.correct.mean(), x.correct.mean()
    lt = np.log((pg + og) / (pe + oe))
    la = np.log(ae / ag)
    extra = (pg + og) - (pe + oe)
    sin = (pg - pe) / extra if extra != 0 else np.nan
    tot = lt + la
    return dict(logS=tot, S=float(np.exp(tot)), input=lt * sin / tot, output=lt * (1 - sin) / tot, accuracy=la / tot,
                mean_prompt_en=pe, mean_prompt_grp=pg, mean_out_en=oe, mean_out_grp=og, acc_en=ae, acc_grp=ag)


R["decomp"] = {m: {c: decompose(m, c, matched_langs(m)) for c in ("think", "nothink")} for m in ["Qwen3-8B", "Qwen3-14B-AWQ"]}
# per-language (14B, think) for the figure: signed components, with counts
pl = []
for m in ["Qwen3-8B", "Qwen3-14B-AWQ"]:
    for l in matched_langs(m, tiers=("african", "mid")):
        d = decompose(m, "think", [l])
        n = int(I[(I.model == m) & (I.cond == "think") & (I.lang == l)].correct.sum())
        pl.append(dict(model=m, lang=l, tier=tier(l), correct=n, **{k: d[k] for k in ("S", "logS", "input", "output", "accuracy")}))
pd.DataFrame(pl).to_csv(os.path.join(H, "core_decomp_lang.csv"), index=False)
F = pd.read_csv(os.path.join(D, "question_length.csv")).set_index("lang")["r_Qwen3-1.7B"]
R["fertility"] = {l: float(F[l]) for l in ["mgsm_te", "mgsm_bn", "afri_hau", "afri_ibo", "afri_yor", "afri_amh"]}
afF = F[[l for l in F.index if l.startswith("afri_") and l not in ("afri_eng", "afri_fra", "afri_swa")]]
R["fertility_afr"] = dict(median=float(afF.median()), min=float(afF.min()), max=float(afF.max()))
R["lang_S_14b_think"] = {l: gap_analysis("Qwen3-14B-AWQ", [l], conds=("think",))["think"] for l in
                         ["mgsm_te", "mgsm_bn", "mgsm_th"] + matched_langs("Qwen3-14B-AWQ")}

# tokens on incorrect responses and length stops (matched sets)
R["waste"], R["length_stops"] = {}, {}
for m in ["Qwen3-8B", "Qwen3-14B-AWQ"]:
    L = matched_langs(m)
    g = I[(I.model == m) & (I.cond == "think")]
    share = g.groupby("lang").apply(lambda d: d.out_tokens[~d.correct].sum() / d.out_tokens.sum(), include_groups=False)
    core = [l for l in L if l not in ("mgsm_sw", "afri_amh")]
    R["waste"][m] = dict(en=float(share["mgsm_en"]), core_min=float(share[core].min()), core_max=float(share[core].max()))
    R["length_stops"][m] = {c: dict(
        african=float((I[(I.model == m) & (I.cond == c) & I.lang.isin(L)].finish == "length").mean()),
        en=float((I[(I.model == m) & (I.cond == c) & (I.lang == "mgsm_en")].finish == "length").mean()),
        p95_out_african=float(I[(I.model == m) & (I.cond == c) & I.lang.isin(L)].out_tokens.quantile(.95)))
        for c in ("nothink", "think")}
R["outcomes_matched"] = {m: {c: I[(I.model == m) & (I.cond == c) & I.lang.isin(matched_langs(m))].outcome.value_counts().to_dict()
                             for c in ("nothink", "think")} for m in ["Qwen3-8B", "Qwen3-14B-AWQ"]}

# ---------------------------------------------------------------- 4. trace diagnostic (association, item + language FE)
import statsmodels.formula.api as smf

MT = pd.read_parquet(os.path.join(D, "trace_diagnostics.parquet"))
MT = MT[(MT.cond == "think") & (MT.id < 100)].merge(I[["model", "cond", "lang", "id", "correct"]].rename(columns={"correct": "y"}),
                                                    on=["model", "cond", "lang", "id"])
R["trace"] = {}
for m in sorted(MT.model.unique()):
    x = MT[(MT.model == m) & (MT.lang != "mgsm_en") & MT.english_trace.astype(bool)].dropna(subset=["recall"]).copy()
    x["y"] = x.y.astype(float)
    try:
        f = smf.ols("y ~ recall + C(lang) + C(id)", data=x).fit(cov_type="cluster", cov_kwds={"groups": x.id})
        b, lo, hi = f.params["recall"], *f.conf_int().loc["recall"]
        R["trace"][m] = dict(n=len(x), pp_per_half=50 * b, ci=[50 * lo, 50 * hi], p=float(f.pvalues["recall"]))
    except Exception as e:  # noqa: BLE001
        R["trace"][m] = dict(n=len(x), error=str(e))
th = MT[MT.model.isin(["Qwen3-8B", "Qwen3-14B-AWQ"])]
R["trace_share_english"] = {m: float(th[(th.model == m) & th.lang.map(lambda l: tier(l) == "african")]
                                     .groupby("lang").english_trace.mean().min()) for m in ["Qwen3-8B", "Qwen3-14B-AWQ"]}
rec = th[th.english_trace.astype(bool) & th.recall.notna()].groupby(["model", "lang"]).recall.mean()
R["recall"] = {m: dict(en=float(rec[m]["mgsm_en"]),
                       afr_core_min=float(rec[m][[l for l in rec[m].index if tier(l) == "african" and l not in ("mgsm_sw", "afri_amh")]].min()),
                       afr_core_max=float(rec[m][[l for l in rec[m].index if tier(l) == "african" and l not in ("mgsm_sw", "afri_amh")]].max()))
               for m in ["Qwen3-8B", "Qwen3-14B-AWQ"]}
hb = th[th.english_trace.astype(bool) & th.recall.notna() & th.lang.map(lambda l: tier(l) == "african")]
R["recall_bins"] = dict(high_n=int((hb.recall >= .8).sum()), high_sw=int(((hb.recall >= .8) & (hb.lang == "mgsm_sw")).sum()),
                        low_n=int((hb.recall < .2).sum()),
                        high_acc=float(hb[hb.recall >= .8].y.mean()), low_acc=float(hb[hb.recall < .2].y.mean()))
NL = pd.read_csv(os.path.join(D, "nllb_recall.csv")).set_index("lang").nllb_recall
afn = [k for k in NL.index if k in ("hau", "ibo", "yor", "ewe", "lin", "zul", "kin")]
R["recall_nllb"] = dict(min=float(NL[afn].min()), max=float(NL[afn].max()), langs=afn)
R["trace_counts"] = MT[MT.model.isin(["Qwen3-8B", "Qwen3-14B-AWQ"]) & (MT.lang != "mgsm_en")].groupby("model").apply(
    lambda d: dict(total=len(d), english=int(d.english_trace.astype(bool).sum())), include_groups=False).to_dict()

# ---------------------------------------------------------------- 5. translate-test pilot (solver-only, same languages)
R["tt"] = {}
for m in ["Qwen3-1.7B", "Qwen3-4B"]:
    L = matched_langs(m, "think", "think_tt")
    hi = matched_langs(m, "think", "think_tt", tiers=("high",))
    # common English reference: direct English with thinking (the untranslated input) for both arms
    te, ce = cells(I, m, "think", ["mgsm_en"])
    Ce = te.sum() / ce.sum()
    arms = {}
    for c in ("think", "think_tt"):
        tg, cg = cells(I, m, c, L)
        arms[c] = dict(C=tg.sum() / cg.sum(), correct=int(cg.sum()), attempts=100 * len(L), S_vs_direct_en=tg.sum() / cg.sum() / Ce)
    R["tt"][m] = dict(langs=L, arms=arms, C_en_direct=Ce, gain_african=acc_gain(m, L, "think", "think_tt"),
                      gain_high=acc_gain(m, hi, "think", "think_tt"),
                      en_selftranslate=acc_gain(m, ["mgsm_en"], "think", "think_tt"))
# fixed English-instruction negative control
R["think_en"] = {m: dict(african=acc_gain(m, matched_langs(m, "think", "think_en"), "think", "think_en"),
                         high=acc_gain(m, matched_langs(m, "think", "think_en", tiers=("high",)), "think", "think_en"))
                 for m in ["Qwen3-8B", "Qwen3-1.7B"]}

# ---------------------------------------------------------------- 6. illustrative tariff (14B, think, matched)
RATE_IN, RATE_OUT = 0.12, 0.24  # USD per million tokens, Qwen3-14B list price used as an illustrative tariff
R["tariff"] = {}
for l in ["mgsm_en", "afri_hau", "afri_yor", "afri_ibo"]:
    g = I[(I.model == "Qwen3-14B-AWQ") & (I.cond == "think") & (I.lang == l)]
    usd = (g.prompt_tokens.sum() * RATE_IN + g.out_tokens.sum() * RATE_OUT) / 1e6
    R["tariff"][l] = dict(usd_per_1000_correct=1000 * usd / g.correct.sum(), correct=int(g.correct.sum()))

# ---------------------------------------------------------------- 7. measured GPU board energy (batch level, T4)
S = pd.read_csv(os.path.join(D, "energy_batches.csv"))  # one row per metered batch (all runs, including discarded ones)
R["energy"] = {}
for l in ["mgsm_en", "afri_hau"]:
    g = I[(I.model == "Qwen3-14B-AWQ") & (I.cond == "think") & (I.lang == l)]
    run = g.run.unique()
    assert len(run) == 1, run
    s = S[(S.run == run[0]) & (S.model == "Qwen3-14B-AWQ") & (S.cond == "think") & (S.lang == l) & (S.n == 100)]
    assert len(s) == 1, (l, len(s))
    R["energy"][l] = dict(run=run[0], kj_per_correct=float(s.energy_j.iloc[0]) / 1000 / int(g.correct.sum()),
                          correct=int(g.correct.sum()), secs=float(s.secs.iloc[0]))
# translation energy of the pilot (NLLB on one GPU of the tt run, logged per language) vs solver energy
tl = pd.read_csv(os.path.join(D, "energy_translation.csv")).set_index("lang").energy_j.to_dict()
L4 = R["tt"]["Qwen3-1.7B"]["langs"]
sol = S[(S.run == "tt") & (S.model == "Qwen3-1.7B") & (S.cond == "think_tt") & S.lang.isin(L4)]
assert sol.lang.nunique() == len(L4)
R["tt_energy"] = dict(translate_j=sum(tl[l] for l in L4), solver_j=float(sol.energy_j.sum()),
                      translate_min_kj=min(tl[l] for l in L4) / 1000, translate_max_kj=max(tl[l] for l in L4) / 1000,
                      solver_min_kj=float(sol.energy_j.min()) / 1000, solver_max_kj=float(sol.energy_j.max()) / 1000)
R["tt_energy"]["share"] = R["tt_energy"]["translate_j"] / (R["tt_energy"]["translate_j"] + R["tt_energy"]["solver_j"])
R["footprint"] = dict(kwh=float(S.energy_j.sum() / 3.6e6), batch_hours=float(S.secs.sum() / 3600), n_batches=int(len(S)),
                      runs=sorted(S.run.unique()))

# ---------------------------------------------------------------- 8. example reporting rows (Discussion table)
R["report_rows"] = {}
_draws = {}
for c in ("nothink", "think"):
    te, ce = cells(I, "Qwen3-14B-AWQ", c, ["mgsm_en"])
    bCe = (W @ te) / (W @ ce)
    for l in ["mgsm_en", "mgsm_sw", "afri_hau"]:
        g = I[(I.model == "Qwen3-14B-AWQ") & (I.cond == c) & (I.lang == l)]
        t, k = per_id(g, "tok"), per_id(g, "correct")
        with np.errstate(divide="ignore", invalid="ignore"):
            bC = (W @ t) / (W @ k)
        R["report_rows"][f"{l}|{c}"] = dict(
            n=int(len(g)), correct=int(g.correct.sum()), prompt=float(g.prompt_tokens.mean()), out=float(g.out_tokens.mean()),
            C=float(t.sum() / k.sum()), C_ci=ci(bC), S=float((t.sum() / k.sum()) / (te.sum() / ce.sum())), S_ci=ci(bC / bCe),
            length=int((g.outcome == "length").sum()), unparsed=int(g.outcome.isin(["no_answer", "no_final"]).sum()),
            zero_draws=int(((W @ k) == 0).sum()), D=float(t.sum() / k.sum() - te.sum() / ce.sum()), D_ci=ci(bC - bCe))
        _draws[l, c] = (bC, bCe)
R["report_change"] = {}
for l in ["mgsm_sw", "afri_hau"]:  # paired on/off change of the ratio and of the gap, same draws
    (c0, e0), (c1, e1) = _draws[l, "nothink"], _draws[l, "think"]
    off, on = R["report_rows"][f"{l}|nothink"], R["report_rows"][f"{l}|think"]
    R["report_change"][l] = dict(RR=on["S"] / off["S"], RR_ci=ci((c1 / e1) / (c0 / e0)),
                                 W=on["D"] / off["D"], W_ci=ci((c1 - e1) / (c0 - e0)))

# ---------------------------------------------------------------- ledger + coverage
led = I.groupby(["model", "cond", "lang"]).agg(n=("id", "size"), correct=("correct", "sum"), correct_lenient=("correct_lenient", "sum"),
                                               mean_prompt=("prompt_tokens", "mean"), mean_out=("out_tokens", "mean"),
                                               length_stops=("finish", lambda s: int((s == "length").sum()))).reset_index()
led["tier"] = led.lang.map(tier)
led["C"] = (led.mean_prompt + led.mean_out) * led.n / led.correct.replace(0, np.nan)
led.to_csv(os.path.join(H, "core_ledger.csv"), index=False)
R["coverage"] = {m: {c: sorted(full[(full.model == m) & (full.cond == c)].lang) for c in sorted(full[full.model == m].cond.unique())}
                 for m in sorted(full.model.unique())}
R["matched_african"] = {m: matched_langs(m) for m in TOGGLE}


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


json.dump(clean(R), open(os.path.join(H, "core.json"), "w", encoding="utf-8"), indent=1)
g = R["gap"]["Qwen3-14B-AWQ"]["african"]
print("scoring:", R["scoring"])
print(f"14B African ({len(g['langs'])}): C en {g['nothink']['C_en']:.0f}/{g['think']['C_en']:.0f}  "
      f"afr {g['nothink']['C_grp']:.0f}/{g['think']['C_grp']:.0f}  S {g['nothink']['S']:.2f}->{g['think']['S']:.2f}  "
      f"D {g['nothink']['D']:.0f}->{g['think']['D']:.0f}  widening {g['widening']['mult']:.2f} {g['widening']['mult_ci']}")
for m in TOGGLE:
    w = R["gap"][m]["african"]
    print(f"  {m:16s} n={len(w['langs'])} S {w['nothink']['S']:.2f}->{w['think']['S']:.2f}  D {w['nothink']['D']:.0f}->{w['think']['D']:.0f}"
          f"  x{w['widening']['mult']:.2f} [{w['widening']['mult_ci'][0]:.2f},{w['widening']['mult_ci'][1]:.2f}] zero={w['think']['zero_draws']},{w['nothink']['zero_draws']}")
print("decomp 14B think:", {k: round(v, 3) for k, v in R["decomp"]["Qwen3-14B-AWQ"]["think"].items() if k in ("input", "output", "accuracy")})
print("roi split:", R["roi"]["split_a"], R["roi"]["split_b"])
print("trace:", R["trace"])
print("tt:", json.dumps(clean(R["tt"]), indent=0)[:1500])
