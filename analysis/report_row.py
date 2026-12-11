"""The reporting row proposed in the paper, for any evaluation.

Input : CSV with columns lang, id, tokens, correct (one row per request; tokens = prompt + output; correct = 0/1;
        optional column failed = 0/1 for responses that were cut off or had no answer). The same ids in every language.
Output: Markdown table: correct/requests, tokens per correct answer, ratio and gap to the reference language, with
        95% intervals from a bootstrap over the shared ids (the same draw for every language).
Usage : python analysis/report_row.py my_eval.csv --reference en"""
import argparse
import numpy as np, pandas as pd


def report(df, reference, draws=10000, seed=20261211):
    if df.duplicated(["lang", "id"]).any():
        raise ValueError("each (lang, id) pair must appear once")
    tok = df.pivot(index="id", columns="lang", values="tokens")
    cor = df.pivot(index="id", columns="lang", values="correct")
    if tok.isna().any().any():
        raise ValueError("every language needs the same ids")
    if reference not in tok.columns:
        raise ValueError(f"reference language {reference!r} is not in the file")
    if cor[reference].sum() == 0:
        raise ValueError("the reference language has no correct answer, so its cost is undefined")
    rng, n = np.random.default_rng(seed), len(tok)
    w = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(draws)]).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = {l: (w @ tok[l].to_numpy(float)) / (w @ cor[l].to_numpy(float)) for l in tok}

    def cell(v, b, f):
        if not np.isfinite(b).all():  # some draws have no correct answer: the interval is undefined, so say so
            return f"{f.format(v)} [too few correct]"
        lo, hi = np.percentile(b, [2.5, 97.5])
        return f"{f.format(v)} [{f.format(lo)}, {f.format(hi)}]"

    ref = tok[reference].sum() / cor[reference].sum()
    out = []
    for l in [reference] + [c for c in tok if c != reference]:
        k = int(cor[l].sum())
        row = {"Language": l, "Correct / requests": f"{k} / {len(tok)}"}
        if k == 0:
            row.update({"Tokens per correct": "undefined", "Ratio": "undefined", "Gap": "undefined"})
        else:
            c = tok[l].sum() / k
            row["Tokens per correct"] = cell(c, boot[l], "{:,.0f}")
            row["Ratio"] = "1 (ref.)" if l == reference else cell(c / ref, boot[l] / boot[reference], "{:.1f}")
            row["Gap"] = "0 (ref.)" if l == reference else cell(c - ref, boot[l] - boot[reference], "{:+,.0f}")
        if "failed" in df:
            row["Failed"] = int(df.loc[df.lang == l, "failed"].sum())
        out.append(row)
    return pd.DataFrame(out)


def markdown(t):
    rows = [list(t.columns), ["---"] * len(t.columns)] + t.astype(str).values.tolist()
    return "\n".join("| " + " | ".join(r) + " |" for r in rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv")
    p.add_argument("--reference", default="en")
    a = p.parse_args()
    print(markdown(report(pd.read_csv(a.csv), a.reference)))
