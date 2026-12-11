"""Build references.bib from authoritative sources only (never hand-typed): the ACL Anthology's own .bib files,
arXiv's BibTeX export, and Crossref DOI content negotiation. Each key names its source id and the exact title we
expect; the fetched title is compared with the expected one and anything below 0.9 similarity is flagged.
(DBLP's API sits behind a bot wall, so it is not used.) Entries no index holds (blog posts) live in
references_manual.bib and are appended. Writes bib_ledger.csv so every citation can be audited.
Run:  python scripts/build_bib.py      (results are cached in scripts/bib_cache.json)"""
import os, re, json, time, difflib, csv, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(HERE, "..")
# key: (source, id, expected title, optional venue note for arXiv preprints of peer-reviewed papers)
WANT = {
    "adelani2025irokobench": ("acl", "2025.naacl-long.139", "IrokoBench: A New Benchmark for African Languages in the Age of Large Language Models", None),
    "ahia2023languages": ("acl", "2023.emnlp-main.614", "Do All Languages Cost the Same? Tokenization in the Era of Commercial Language Models", None),
    "joshi2020state": ("acl", "2020.acl-main.560", "The State and Fate of Linguistic Diversity and Inclusion in the NLP World", None),
    "strubell2019energy": ("acl", "P19-1355", "Energy and Policy Considerations for Deep Learning in NLP", None),
    "cobbe2021training": ("arxiv", "2110.14168", "Training Verifiers to Solve Math Word Problems", None),
    "erol2026costofpass": ("arxiv", "2504.13359", "Cost-of-Pass: An Economic Framework for Evaluating Language Models", "The Fourteenth International Conference on Learning Representations (ICLR 2026)"),
    "muennighoff2025s1": ("arxiv", "2501.19393", "s1: Simple test-time scaling", None),
    "nllb2022": ("arxiv", "2207.04672", "No Language Left Behind: Scaling Human-Centered Machine Translation", None),
    "petrov2023tokenizers": ("arxiv", "2305.15425", "Language Model Tokenizers Introduce Unfairness Between Languages", "Advances in Neural Information Processing Systems 36 (NeurIPS 2023)"),
    "shi2023language": ("arxiv", "2210.03057", "Language Models are Multilingual Chain-of-Thought Reasoners", "The Eleventh International Conference on Learning Representations (ICLR 2023)"),
    "snell2025scaling": ("arxiv", "2408.03314", "Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters", "The Thirteenth International Conference on Learning Representations (ICLR 2025)"),
    "xu2025phi4minireasoning": ("arxiv", "2504.21233", "Phi-4-Mini-Reasoning: Exploring the Limits of Small Reasoning Language Models in Math", None),
    "yang2025qwen3": ("arxiv", "2505.09388", "Qwen3 Technical Report", None),
    "guo2025deepseekr1": ("doi", "10.1038/s41586-025-09422-z", "DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning", None),
    # ---- 2026 landscape (logbook/reports/Multilingual reasoning tax 2026 landscape.md); "" = print title for review
    "deng2026energy": ("acl", "2026.emnlp-main.2113", "", None),
    "kang2026gaps": ("acl", "2026.findings-acl.1586", "", None),
    "kang2026luar": ("arxiv", "2606.02465", "", None),
    "li2026posttraining": ("arxiv", "2609.37104", "", None),
    "barua2026longcot": ("arxiv", "2508.14828", "", "The Fourteenth International Conference on Learning Representations (ICLR 2026)"),
    "qi2025reason": ("acl", "2025.findings-emnlp.1103", "", None),
    "saji2025linguafranca": ("arxiv", "2510.20647", "", None),
    "zhang2026datg": ("arxiv", "2605.27715", "", None),
    "lundin2026tokentax": ("acl", "2026.africanlp-main.10", "", None),
    "somide2026african": ("arxiv", "2606.24460", "", None),
    "sapenov2026mmpisa": ("acl", "2026.mellm-1.16", "", None),
    "lundin2026swahili": ("arxiv", "2611.16104", "", None),
    "mofakhami2026bridges": ("arxiv", "2609.10445", "", None),
    "goyal2026cap": ("arxiv", "2608.04160", "", None),
    "liu2026copsd": ("arxiv", "2605.09548", "", None),
    "yong2025crosslingual": ("arxiv", "2505.05408", "", None),
    "zhu2026protocol": ("arxiv", "2610.04295", "", None),
    "wani2026reasoningtax": ("arxiv", "2608.26235", "", None),
    "son2025linguistic": ("acl", "2025.acl-long.699", "", None),
    "hakimov2026price": ("acl", "2026.findings-eacl.27", "", None),
    "efficientxlang2025": ("acl", "2025.findings-emnlp.845", "", None),
    "lee2026equity": ("acl", "2026.emnlp-main.1783", "", None),
    "bird2020decolonising": ("acl", "2020.coling-main.313", "", None),
    "tam2025language": ("arxiv", "2505.17407", "", None),
    "wu2026nooneall": ("arxiv", "2604.16937", "", None),
    "mitra2026raai": ("arxiv", "2609.04653", "", None),
    "hossen2026whopays": ("arxiv", "2610.23249", "Who Pays for Efficient Inference? Confidence-Based Small-to-Large LLM Routing Across Tasks and Languages", None),
    "jin2025energy": ("arxiv", "2505.14733", "", None),
    "blodgett2020language": ("acl", "2020.acl-main.485", "Language (Technology) is Power: A Critical Survey of ``Bias'' in NLP", None),
    "bender2021parrots": ("doi", "10.1145/3442188.3445922", "On the Dangers of Stochastic Parrots: Can Language Models Be Too Big?", None),
    "schwartz2020green": ("doi", "10.1145/3381831", "Green AI", None),
    "luccioni2024power": ("crossref", "Power Hungry Processing: Watts Driving the Cost of AI Deployment?", "Power Hungry Processing: Watts Driving the Cost of AI Deployment?", None),
}
UA = {"User-Agent": "paper-bib-builder/1.0 (citation audit script)"}


def get(url, accept=None):
    h = dict(UA, **({"Accept": accept} if accept else {}))
    err = None
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=40) as r:
                return r.read().decode("utf-8")
        except Exception as e:  # noqa: BLE001
            err = e; time.sleep(3 * (k + 1))
    raise err


def norm(s):
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"[{}]", "", s.lower())).strip()


def field(bib, name):
    m = (re.search(r"\b" + name + r"\s*=\s*[{\"](.*?)[}\"],?\s*\n", bib, re.S | re.I)
         or re.search(r"\b" + name + r"\s*=\s*\{(.*?)\},\s*\w+\s*=", bib, re.S | re.I))  # single-line Crossref
    return re.sub(r"\s+", " ", m.group(1)) if m else ""


MAXA = 10  # longer author lists are cut to ten names and "et al.", as in published CL articles


def shorten_authors(bib):
    m = (re.search(r'(\bauthor\s*=\s*")(.*?)("\s*,)', bib, re.S | re.I)
         or re.search(r"(\bauthor\s*=\s*\{)(.*?)(\}\s*,\s*[A-Za-z]+\s*=)", bib, re.S | re.I))
    if not m:
        return bib
    names = re.split(r"\s+and\s+", m.group(2).strip())
    if len(names) <= MAXA + 2:
        return bib
    return bib[:m.start(2)] + " and ".join(names[:MAXA] + ["others"]) + bib[m.end(2):]


def fetch(src, ident):
    if src == "acl":
        return get(f"https://aclanthology.org/{ident}.bib")
    if src == "arxiv":
        return get(f"https://arxiv.org/bibtex/{ident}")
    if src == "doi":
        return get(f"https://api.crossref.org/works/{ident}/transform/application/x-bibtex")
    if src == "crossref":
        import urllib.parse
        js = json.loads(get("https://api.crossref.org/works?rows=5&select=DOI,title&query.bibliographic="
                            + urllib.parse.quote(ident)))
        items = js["message"]["items"]
        best = max(items, key=lambda i: difflib.SequenceMatcher(None, norm(ident), norm((i.get("title") or [""])[0])).ratio())
        return get(f"https://api.crossref.org/works/{best['DOI']}/transform/application/x-bibtex")
    raise ValueError(src)


cache_f = os.path.join(HERE, "bib_cache.json")
cache = json.load(open(cache_f, encoding="utf-8")) if os.path.exists(cache_f) else {}
out, ledger, bad = [], [], 0
for key, (src, ident, title, venue) in WANT.items():
    if key not in cache or cache[key].get("id") != ident:
        cache[key] = dict(id=ident, bib=fetch(src, ident))
        json.dump(cache, open(cache_f, "w", encoding="utf-8"), indent=1)
        time.sleep(1)
    bib = cache[key]["bib"].strip()
    bib = re.sub(r"@(\w+)\s*\{\s*[^,\s]+,", lambda m: "@" + m.group(1) + "{" + key + ",", bib, count=1)
    got = field(bib, "title")
    sim = difflib.SequenceMatcher(None, norm(title), norm(got)).ratio() if title else 1.0
    if not title:
        print(f"   [review] {key}: {got}")
    bib = re.sub(r"[\U00010000-\U0010FFFF]\s?", "", bib)  # emoji in official titles (Stochastic Parrots) break pdflatex
    bib = re.sub(r",\s*month\s*=\s*[A-Za-z]+\b", "", bib)  # bare month macros (June, sept) break compling.bst
    bib = re.sub(r",?\s*\}\s*$", "", bib)  # open the entry to append fields
    bib = re.sub(r"(\bpages\s*=\s*\{\d+)\u2013(\d+)", r"\1--\2", bib)  # Crossref's en dash makes the style print "page"
    bib = shorten_authors(bib)
    doi = field(bib, "doi")
    if doi:  # published CL articles print the DOI; compling.bst has no doi field, so it goes into the note
        bib += f",\n      note={{\\url{{https://doi.org/{doi}}}}}"
    if venue:  # arXiv copy of a peer-reviewed paper: cite the venue, keep the eprint for access
        bib = re.sub(r"^@misc\{", "@inproceedings{", bib)
        bib = re.sub(r"\byear\s*=\s*\{\d{4}\}", "year={" + re.search(r"(\d{4})\)?$", venue).group(1) + "}", bib)
        bib += f",\n      booktitle={{{venue}}}"
    elif src == "arxiv":  # compling.bst ignores eprint/url, so name the preprint in the journal field
        bib = re.sub(r"^@misc\{", "@article{", bib)
        bib += f",\n      journal={{arXiv preprint arXiv:{ident}}}"
    bib += "\n}"
    out.append(bib)
    ledger.append([key, src, ident, f"{sim:.2f}", got])
    flag = "" if sim > .9 else "   <-- CHECK"
    bad += sim <= .9
    print(f"{key:26s} {src:8s} {sim:.2f}  {got[:70]}{flag}")

man = os.path.join(P, "references_manual.bib")
if os.path.exists(man):
    out.append(open(man, encoding="utf-8").read().strip())
from bibcase import fix_bib  # protect proper nouns, acronyms and subtitle capitals from sentence-casing

open(os.path.join(P, "references.bib"), "w", encoding="utf-8", newline="\n").write(fix_bib("\n\n".join(out) + "\n"))
with open(os.path.join(HERE, "bib_ledger.csv"), "w", newline="", encoding="utf-8") as f:
    csv.writer(f).writerows([["key", "source", "id", "title_sim", "fetched_title"]] + ledger)
print(f"wrote references.bib ({len(out)} entries, {bad} flagged)")
