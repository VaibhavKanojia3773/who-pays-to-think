"""Protect capitalisation in BibTeX titles against compling.bst's sentence-casing (idempotent).

Braces (at depth 0 only): words with two or more capitals or a digit after a capital (LLM, NLP, Qwen3, IrokoBench),
listed proper nouns (African, Swahili, English, ...), and the first word after ': ' or '? ', which starts a subtitle.
Usage: python bibcase.py ../references.bib   (rewrites in place; also imported by build_bib.py)."""
import re, sys

PROPER = {"African", "Africa", "Swahili", "English", "Hausa", "Yoruba", "Igbo", "Amharic", "Zulu", "Ewe", "Lingala",
          "Kinyarwanda", "Bengali", "Telugu", "Thai", "Chinese", "Japanese", "European", "Belebele", "Qwen", "Phi",
          "DeepSeek", "Llama", "Gemma", "Kaggle", "Cost-of-Pass", "Pareto", "Smol"}


def protect_title(t):
    out, depth, i, start_of_sub = [], 0, 0, False
    tokens = re.split(r"(\s+)", t)
    for k, tok in enumerate(tokens):
        if tok.isspace() or tok == "":
            out.append(tok)
            continue
        if depth == 0 and not tok.startswith("{"):
            core = re.sub(r"^[^A-Za-z0-9]*|[^A-Za-z0-9]*$", "", tok)
            parts = core.split("-")  # "Test-Time" is title case, not an acronym: judge each hyphen part
            need = (core in PROPER or any(p in PROPER for p in parts)
                    or any(len(re.findall(r"[A-Z]", p)) >= 2 for p in parts) or re.search(r"[A-Z].*\d", core) is not None
                    or (start_of_sub and core[:1].isupper()))
            if need and "\\" not in tok and core:
                a = tok.index(core)
                tok = tok[:a] + "{" + core + "}" + tok[a + len(core):]
        depth += tok.count("{") - tok.count("}")
        start_of_sub = tok.endswith(":") or tok.endswith("?")
        out.append(tok)
    return "".join(out)


def fix_bib(text):
    def rep(m):
        return m.group(1) + protect_title(m.group(2)) + m.group(3)
    text = re.sub(r'(^\s*title\s*=\s*")(.*?)("\s*,?\s*$)', rep, text, flags=re.M)
    text = re.sub(r"(^\s*title\s*=\s*\{)(.*)(\}\s*,?\s*$)", rep, text, flags=re.M)
    # Crossref returns the whole entry on one line; titles that already contain braces are left alone
    text = re.sub(r"((?<![A-Za-z])title=\{)([^{}]*)(\},)", rep, text)
    # corporate author: keep "NLLB Team" whole, or BibTeX cites it as "Team et al."
    return text.replace("author={NLLB Team and ", "author={{NLLB Team} and ")


if __name__ == "__main__":
    p = sys.argv[1]
    s = open(p, encoding="utf-8").read()
    s2 = fix_bib(s)
    assert fix_bib(s2) == s2, "not idempotent"
    open(p, "w", encoding="utf-8").write(s2)
    for a, b in zip(s.splitlines(), s2.splitlines()):
        if a != b:
            print(b.strip())
