"""Early-trace lexical recall (paper, Section 5.4 and Appendix C).

Recall = share of the English source question's content words that occur in the first 120 words of the thinking trace.
The English questions are not redistributed here; they are downloaded from the original MGSM release on first use.
Reads data/outputs.parquet, writes data/trace_diagnostics.parquet. The shipped file was produced by this code.
Run: python analysis/trace_diagnostics.py [--check]   (--check compares with the shipped file instead of writing)"""
import io, os, re, sys, urllib.request
import numpy as np, pandas as pd

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
KEY = ["model", "cond", "lang", "id"]
MGSM_EN = ("https://huggingface.co/datasets/juletxara/mgsm/resolve/b2f13d426afe3be8d69a7e739b36724db8b66bbc/"
           "en/test-00000-of-00001.parquet")
STOP = set("""a an the and or but if then so of to in on at by for with from as is are was were be been being it its this that these
those there here he she they them his her their we our you your i me my mine do does did done have has had having not no
yes can could would should will shall may might must also each every per than very more most much many some any all both
into over under after before about how what which who whom whose when where why let lets let's okay ok first next now
need find total number numbers answer step steps problem question so wait hmm right get got make made one two three four
five six seven eight nine ten""".split())
WORD = re.compile(r"[a-z]+")
gold = pd.read_parquet(io.BytesIO(urllib.request.urlopen(MGSM_EN).read())).question.astype(str)


def content(s):
    return {w[:-1] if w.endswith("s") and len(w) > 4 else w for w in WORD.findall(s.lower()) if len(w) > 2 and w not in STOP}


GOLD_C = {i: content(q) for i, q in gold.items()}
EN_FN = re.compile(r"\b(the|and|so|let|we|need|first|is|of|to)\b")


def trace_stats(text, i):
    th = text.split("</think>")[0]
    words = th.split()
    head = " ".join(words[:120])
    g = GOLD_C.get(i, set())
    rec = len(g & content(head)) / len(g) if g else np.nan
    letters = [ch for ch in th[:4000] if ch.isalpha()]
    ascii_share = sum(ch.isascii() for ch in letters) / max(1, len(letters))
    en_rate = len(EN_FN.findall(th[:4000].lower())) / max(1, len(th[:4000].split()))
    return rec, ascii_share, en_rate


T = pd.read_parquet(os.path.join(D, "outputs.parquet"))
T = T[T.cond.isin(["think", "think_en", "think_tt"])].copy()
T[["recall", "ascii_share", "en_rate"]] = pd.DataFrame([trace_stats(t, i) for t, i in zip(T.text, T.id)], index=T.index)
T["english_trace"] = (T.ascii_share > 0.9) & (T.en_rate > 0.05)
T = T.sort_values(KEY)[KEY + ["recall", "ascii_share", "en_rate", "english_trace"]].reset_index(drop=True)
out = os.path.join(D, "trace_diagnostics.parquet")
if "--check" in sys.argv:
    pd.testing.assert_frame_equal(T, pd.read_parquet(out).reset_index(drop=True))
    print("trace diagnostics reproduce exactly:", len(T), "traces")
else:
    T.to_parquet(out, index=False)
    print("wrote", out, len(T))
