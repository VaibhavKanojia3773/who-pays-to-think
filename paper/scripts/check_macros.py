"""Report macros used in sections/tables that numbers.tex does not define."""
import re, sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]
defined = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", (root / "numbers.tex").read_text(encoding="utf-8")))
files = sys.argv[1:] or ["sections/00_abstract.tex", "sections/01_introduction.tex", "sections/02_background.tex",
                         "sections/03_framework.tex", "sections/04_setup.tex", "sections/05_results.tex",
                         "sections/06_discussion.tex", "sections/12_limitations.tex", "sections/13_conclusion.tex",
                         "sections/A_appendix.tex"]
# heuristic: macro names that look like ours (start with a known prefix, contain a model/tier token, or are listed)
prefixes = ("S", "C", "D", "W", "Acc", "Cor", "Att", "Tok", "Gain", "Roi", "Dec", "Fert", "SLang", "CorLang", "Waste",
            "LenStop", "Pmax", "Wrong", "Tr", "EnTrace", "Rec", "TT", "Instr", "Usd", "Kj", "Foot", "Num", "Sw", "NAfr",
            "SRatio", "SCommon")
latex_known = {"SI", "Cref", "Sec", "Section", "TODO"}
missing = {}
for f in files:
    p = root / f
    if not p.exists():
        continue
    for m in re.findall(r"\\([A-Z][A-Za-z]+)", p.read_text(encoding="utf-8")):
        if m in defined or m in latex_known:
            continue
        if m.startswith(prefixes):
            missing.setdefault(m, set()).add(f)
for m, fs in sorted(missing.items()):
    print(m, sorted(fs))
print(f"{len(missing)} possibly undefined")
