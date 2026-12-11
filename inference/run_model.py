"""Inference worker.

Runs ONE model under ONE condition on ONE GPU over MGSM + AfriMGSM.
For every language it records accuracy, token counts and GPU energy
(NVML power sampling integrated over that language's batch).

usage: python run_model.py <model> <condition> <gpus e.g. 0 or 01> <out_dir> [n_per_lang]
(two GPUs => tensor parallel; energy summed over both)
conditions: think | nothink | think_en | think_tt | nothink_tt (NLLB translate-test) | think_st (self-translate)
            | think_native (reason in the question language) | think_b<B> (budget forcing at B thinking tokens)
Conditions reported in the paper: think, nothink, think_en, think_tt. The other conditions and the mmlu_/mgp_/mpx_
loaders are exploratory and no result from them is reported.
languages: MGSM codes, AfriMGSM codes, or mmlu_<code> (AfriMMLU) via "N@lang1,lang2" (run in that order)
"""
import io
import json
import os
import re
import sys
import threading
import time
import unicodedata
import urllib.request

model_name, cond, gpu_arg, out_dir = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
GPUS = [int(c) for c in gpu_arg]
_n = sys.argv[5] if len(sys.argv) > 5 else "250"
_n, _, _only = _n.partition("@")  # optional "N@lang1,lang2" restricts languages (run in that order)
ONLY_LIST = _only.split(",") if _only else None
ONLY = set(ONLY_LIST) if _only else None
START, N = (int(_n.split(":")[0]), int(_n.split(":")[1])) if ":" in _n else (0, int(_n))
os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, GPUS))
THINK = cond.startswith("think")          # thinking mode on
TT = cond.endswith("_tt")                 # translate-test: question replaced by its NLLB English translation
_b = re.match(r"think_b(\d+)$", cond)     # budget forcing: cap thinking at B tokens, then force an answer
BUDGET = int(_b.group(1)) if _b else None
NATIVE = cond == "think_native"           # ask the model to reason in the question's own language
ST = cond.endswith("_st")                 # self-translate: the model first translates the question into English
os.makedirs(out_dir, exist_ok=True)

import pandas as pd  # noqa: E402
import pynvml  # noqa: E402

MGSM = ["en", "de", "es", "fr", "ru", "zh", "ja", "th", "bn", "te", "sw"]
AFRI = ["amh", "ewe", "hau", "ibo", "kin", "lin", "lug", "orm", "sna", "sot",
        "swa", "twi", "wol", "xho", "yor", "zul"]
HF = "https://huggingface.co/datasets"


def load(lang):
    """Returns tag, [(id, question, gold)]. 'mmlu_xxx' = AfriMMLU (every 5th test item: all 5 subjects equally)."""
    if lang.startswith("mmlu_"):
        import ast
        url = f"{HF}/masakhane/afrimmlu/resolve/refs%2Fconvert%2Fparquet/{lang[5:]}/test/0000.parquet"
        df = pd.read_parquet(io.BytesIO(urllib.request.urlopen(url).read())).reset_index(drop=True)
        items = []
        for i in range(0, len(df), 5):
            ch = df.choices[i]
            ch = ast.literal_eval(ch) if isinstance(ch, str) else list(ch)
            q = str(df.question[i]) + "\n\n" + "\n".join(f"{L}. {c}" for L, c in zip("ABCD", ch))
            items.append((i, q, str(df.answer[i]).strip()))
        return lang, items[START:N]
    if lang.startswith("mgp_"):  # MGSM-Pro (AACL 2026), 'symbolic' config, instance 0; id = original MGSM index
        url = f"https://huggingface.co/api/datasets/McGill-NLP/mgsm-pro/parquet/symbolic/{lang[4:]}/0.parquet"
        df = pd.read_parquet(io.BytesIO(urllib.request.urlopen(url).read()))
        df = df[df.instance.astype(int) == 0].assign(i=lambda d: d.id.astype(int)).sort_values("i")
        df = df[(df.i >= START) & (df.i < N)]
        return lang, [(int(r.i), str(r.question), float(str(r.answer).replace(",", ""))) for r in df.itertuples()]
    if lang.startswith("mpx_"):  # MMLU-ProX-Lite (EMNLP 2025) test, up to 10 options; every 6th question_id -> ~100
        url = f"https://huggingface.co/api/datasets/li-lab/MMLU-ProX-Lite/parquet/{lang[4:]}/test/0.parquet"
        df = pd.read_parquet(io.BytesIO(urllib.request.urlopen(url).read()))
        df = df.assign(i=df.question_id.astype(int)).sort_values("i").reset_index(drop=True)
        items = []
        for k in range(0, len(df), 6):
            r = df.iloc[k]
            opts = [str(r[f"option_{j}"]) for j in range(10) if str(r[f"option_{j}"]) not in ("None", "N/A", "nan", "")]
            q = str(r.question) + "\n\n" + "\n".join(f"{L}. {c}" for L, c in zip("ABCDEFGHIJ", opts))
            items.append((int(r.i), q, str(r.answer).strip()))
        return lang, items[START:N]
    if lang in MGSM:
        url = f"{HF}/juletxara/mgsm/resolve/main/{lang}/test-00000-of-00001.parquet"
        df = pd.read_parquet(io.BytesIO(urllib.request.urlopen(url).read()))
        tag = "mgsm_" + lang
    else:
        url = f"{HF}/masakhane/afrimgsm/resolve/main/data/{lang}/test.tsv"
        raw = urllib.request.urlopen(url).read().decode("utf-8")
        df = pd.read_csv(io.StringIO(raw), sep="\t")
        tag = "afri_" + lang
    df = df.reset_index(drop=True)
    return tag, [(i, str(q), float(a)) for i, (q, a) in enumerate(zip(df["question"], df["answer_number"]))][START:N]


NLLB = {"en": "eng_Latn", "de": "deu_Latn", "es": "spa_Latn", "fr": "fra_Latn", "ru": "rus_Cyrl", "zh": "zho_Hans",
        "ja": "jpn_Jpan", "th": "tha_Thai", "bn": "ben_Beng", "te": "tel_Telu", "sw": "swh_Latn", "amh": "amh_Ethi",
        "ewe": "ewe_Latn", "hau": "hau_Latn", "ibo": "ibo_Latn", "kin": "kin_Latn", "lin": "lin_Latn", "lug": "lug_Latn",
        "orm": "gaz_Latn", "sna": "sna_Latn", "sot": "sot_Latn", "swa": "swh_Latn", "twi": "twi_Latn", "wol": "wol_Latn",
        "xho": "xho_Latn", "yor": "yor_Latn", "zul": "zul_Latn"}


def translate_all(langs, out_dir):
    """translate-test: NLLB-200 1.3B (distilled) -> English, energy metered per language."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    name = "facebook/nllb-200-distilled-1.3B"
    tk = AutoTokenizer.from_pretrained(name)
    mdl = AutoModelForSeq2SeqLM.from_pretrained(name, torch_dtype=torch.float16).cuda().eval()
    meter = Meter(GPUS)
    res = {}
    for lang in langs:
        tag, items = load(lang)
        tk.src_lang = NLLB[lang]
        outs = []
        with meter:
            for i in range(0, len(items), 16):
                batch = [q for _, q, _ in items[i:i + 16]]
                enc = tk(batch, return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda")
                with torch.no_grad():
                    gen = mdl.generate(**enc, forced_bos_token_id=tk.convert_tokens_to_ids("eng_Latn"), max_new_tokens=400,
                                       num_beams=2)
                outs += tk.batch_decode(gen, skip_special_tokens=True)
        res[tag] = dict(texts=outs, energy_j=meter.j, secs=meter.secs)
        print("translated", tag, round(meter.j), "J", flush=True)
    json.dump(res, open(f"{out_dir}/translations.json", "w"), ensure_ascii=False)
    del mdl
    torch.cuda.empty_cache()
    return res


LANGNAME = {"en": "English", "de": "German", "es": "Spanish", "fr": "French", "ru": "Russian", "zh": "Chinese",
            "ja": "Japanese", "th": "Thai", "bn": "Bengali", "te": "Telugu", "sw": "Swahili", "amh": "Amharic",
            "ewe": "Ewe", "hau": "Hausa", "ibo": "Igbo", "kin": "Kinyarwanda", "lin": "Lingala", "lug": "Luganda",
            "orm": "Oromo", "sna": "Shona", "sot": "Sesotho", "swa": "Swahili", "twi": "Twi", "wol": "Wolof",
            "xho": "Xhosa", "yor": "Yoruba", "zul": "Zulu"}
BASE = "Solve the following math problem. Give the final numeric answer in \\boxed{}."
NATIVE_T = ("Solve the following math problem. Think and write all of your reasoning in {name} only, not in English. "
            "Then give the final numeric answer in \\boxed{{}}.")
FORCE = ("\n\nConsidering the limited time by the user, I have to give the solution based on the thinking "
         "directly now.\n</think>\n\n")


MC = ("Answer the following multiple-choice question. Give the final answer as a single letter "
      "(A, B, C or D) in \\boxed{}.")
MC_NATIVE_T = ("Answer the following multiple-choice question. Think and write all of your reasoning in {name} only, "
               "not in English. Then give the final answer as a single letter (A, B, C or D) in \\boxed{{}}.")
MC10 = ("Answer the following multiple-choice question. Give the final answer as a single letter "
        "(A to J) in \\boxed{}.")
ST_PROMPT = "Translate the following text into English. Output only the English translation.\n\n"
LANGNAME.update({"eng": "English", "fra": "French"})


def instr(lang):
    mc = lang.startswith(("mmlu_", "mpx_"))
    short = lang.split("_")[-1] if mc else lang
    if NATIVE:
        return (MC_NATIVE_T if mc else NATIVE_T).format(name=LANGNAME[short])
    if lang.startswith("mpx_"):
        return MC10
    if mc:
        return MC
    return INSTR.get(cond, BASE)


INSTR = {
    "think_tt": "Solve the following math problem. Give the final numeric answer in \\boxed{}.",
    "think": "Solve the following math problem. Give the final numeric answer in \\boxed{}.",
    "nothink": "Solve the following math problem. Give the final numeric answer in \\boxed{}.",
    "think_en": "Solve the following math problem. Reason step by step in English, "
                "then give the final numeric answer in \\boxed{}.",
}

# ---------------- answer extraction ----------------
NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def to_ascii_digits(s):
    out = []
    for ch in s:
        if ch.isdigit() and not ("0" <= ch <= "9"):
            try:
                out.append(str(unicodedata.digit(ch)))
                continue
            except (TypeError, ValueError):
                pass
        out.append(ch)
    return "".join(out)


def extract_letter(text, letters="ABCD"):
    t = text.split("</think>")[-1]
    boxed = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", t)  # allows one nested level, e.g. \boxed{\text{B}}
    for b in reversed(boxed):
        m = re.search(f"[{letters}]", re.sub(r"\\[a-z]+", "", b))
        if m:
            return m.group(0)
    m = re.findall(r"(?:answer|Answer|ANSWER)[^A-Za-z]{0,20}\(?([" + letters + r"])\b", t)
    return m[-1] if m else None


def extract(text):
    t = to_ascii_digits(text.split("</think>")[-1])
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", t)
    cand = boxed[-1] if boxed else t
    nums = NUM.findall(cand.replace(" ", "")) if boxed else NUM.findall(cand)
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", "").rstrip("."))
    except ValueError:
        return None


# ---------------- energy meter ----------------
class Meter:
    def __init__(self, idx):
        pynvml.nvmlInit()
        self.hs = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in idx]
        self.j = 0.0
        self._run = False

    def __enter__(self):
        self.j, self._run = 0.0, True
        try:  # hardware energy counter if supported (Volta+)
            self.e0 = sum(pynvml.nvmlDeviceGetTotalEnergyConsumption(h) for h in self.hs)
        except pynvml.NVMLError:
            self.e0 = None
        self.t0 = time.time()
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()
        return self

    def _loop(self):
        last = time.time()
        while self._run:
            time.sleep(0.1)
            now = time.time()
            self.j += sum(pynvml.nvmlDeviceGetPowerUsage(h) for h in self.hs) / 1000.0 * (now - last)
            last = now

    def __exit__(self, *a):
        self._run = False
        self.th.join()
        self.secs = time.time() - self.t0
        self.hw_j = None
        if self.e0 is not None:
            self.hw_j = (sum(pynvml.nvmlDeviceGetTotalEnergyConsumption(h) for h in self.hs) - self.e0) / 1000.0


def main():
    from vllm import LLM, SamplingParams

    trans = None
    if TT:
        tf = os.path.join(os.path.dirname(os.path.abspath(__file__)), "translations.json")
        trans = json.load(open(tf, encoding="utf-8")) if os.path.exists(tf) else translate_all(MGSM + AFRI, out_dir)
    max_new = 8192 if THINK else 2048
    base_kw = dict(dtype="float16", max_model_len=max_new + 1024, gpu_memory_utilization=0.90, seed=0,
                   enable_prefix_caching=False, tensor_parallel_size=len(GPUS))
    mm = any(s in model_name.lower() for s in ("qwen3.5", "qwen3.6", "gemma-4"))  # natively multimodal checkpoints
    try:  # text-only use: skip image/video encoder memory profiling
        # hybrid (Gated DeltaNet) models: one Mamba-style cache block per sequence; T4 fits ~200, default is 256
        llm = LLM(model_name, **base_kw, **({"limit_mm_per_prompt": {"image": 0, "video": 0}, "max_num_seqs": 128}
                                             if mm else {}))
    except (TypeError, ValueError) as e:
        if not mm:
            raise
        print("retry without limit_mm_per_prompt:", e, flush=True)
        llm = LLM(model_name, **base_kw)
    import vllm, torch
    print(json.dumps({"vllm": vllm.__version__, "torch": torch.__version__, "model": model_name}), flush=True)
    tok = llm.get_tokenizer()
    sp = SamplingParams(max_tokens=BUDGET or max_new, temperature=0.6 if THINK else 0.7,
                        top_p=0.95 if THINK else 0.8, top_k=20, seed=0)
    sp_ans = SamplingParams(max_tokens=1024, temperature=0.6, top_p=0.95, top_k=20, seed=0)
    sp_st = SamplingParams(max_tokens=768, temperature=0.0)  # greedy self-translation
    meter = Meter(GPUS)  # NVML ignores CUDA_VISIBLE_DEVICES, so use the physical indices
    idle_w = sum(pynvml.nvmlDeviceGetPowerUsage(h) for h in meter.hs) / 1000.0

    summary = []
    tag_safe = model_name.split("/")[-1]
    for lang in (ONLY_LIST if ONLY else MGSM + AFRI):
        try:
            tag, items = load(lang)
            if trans is not None:
                items = [(i, t, g) for (i, _, g), t in zip(items, trans[tag]["texts"])]
        except Exception as e:  # noqa: BLE001
            print("LOAD FAIL", lang, e, flush=True)
            continue

        def build(qs, lang=lang):
            return [tok.apply_chat_template([{"role": "user", "content": instr(lang) + "\n\n" + q}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=THINK) for q in qs]
        st_texts, st_tok = [None] * len(items), [0] * len(items)
        with meter:
            if ST:  # the model's own translation (no thinking, greedy), then the normal prompt on that translation
                tp = [tok.apply_chat_template([{"role": "user", "content": ST_PROMPT + q}], tokenize=False,
                                              add_generation_prompt=True, enable_thinking=False) for _, q, _ in items]
                so = llm.generate(tp, sp_st, use_tqdm=False)
                st_texts = [o.outputs[0].text.split("</think>")[-1].strip() for o in so]
                st_tok = [len(o.outputs[0].token_ids) for o in so]
                prompts = build(st_texts)
            else:
                prompts = build([q for _, q, _ in items])
            outs = llm.generate(prompts, sp, use_tqdm=False)
            gen = [[o.outputs[0].text, len(o.outputs[0].token_ids), o.outputs[0].finish_reason, False] for o in outs]
            if BUDGET:  # traces still thinking at the cap: close the thought and ask for the answer
                todo = [k for k, g in enumerate(gen) if g[2] == "length"]
                conts = [prompts[k] + gen[k][0] + ("" if "</think>" in gen[k][0] else FORCE) for k in todo]
                if conts:
                    outs2 = llm.generate(conts, sp_ans, use_tqdm=False)
                    for k, c, o2 in zip(todo, conts, outs2):
                        added = c[len(prompts[k]) + len(gen[k][0]):] + o2.outputs[0].text
                        gen[k] = [gen[k][0] + added, gen[k][1] + len(tok(added)["input_ids"]),
                                  o2.outputs[0].finish_reason, True]
        rows = []
        mc = lang.startswith(("mmlu_", "mpx_"))
        letters = "ABCDEFGHIJ" if lang.startswith("mpx_") else "ABCD"
        for (i, q, gold), p, o, g, stt, stn in zip(items, prompts, outs, gen, st_texts, st_tok):
            text, n_out, finish, forced = g
            think_part = text.split("</think>")[0] if "</think>" in text else (text if THINK else "")
            pred = extract_letter(text, letters) if mc else extract(text)
            rows.append(dict(
                lang=tag, id=i, gold=gold, pred=pred,
                correct=(pred == gold) if mc else (pred is not None and abs(pred - gold) < 1e-6),
                q_tokens=len(tok(q)["input_ids"]), prompt_tokens=len(o.prompt_token_ids),
                out_tokens=n_out + stn, think_tokens=len(tok(think_part)["input_ids"]) if think_part else 0,
                finish=finish, forced=forced, st_tokens=stn, st_text=stt, text=text))
        df = pd.DataFrame(rows)
        df.to_json(f"{out_dir}/{tag_safe}__{cond}__{tag}__{START}-{N}.jsonl", orient="records", lines=True, force_ascii=False)
        s = dict(model=model_name, cond=cond, lang=tag, n=len(df), acc=df.correct.mean(),
                 mean_q_tokens=df.q_tokens.mean(), mean_out_tokens=df.out_tokens.mean(),
                 mean_think_tokens=df.think_tokens.mean(), trunc_rate=(df.finish == "length").mean(),
                 total_out_tokens=int(df.out_tokens.sum()), secs=meter.secs, energy_j=meter.j,
                 energy_hw_j=meter.hw_j, idle_w=idle_w, n_correct=int(df.correct.sum()),
                 forced_rate=float(df.forced.mean()))
        s["j_per_q"] = s["energy_j"] / max(1, s["n"])
        s["j_per_correct"] = s["energy_j"] / max(1, s["n_correct"])
        s["tok_per_correct"] = s["total_out_tokens"] / max(1, s["n_correct"])
        summary.append(s)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}), flush=True)
        pd.DataFrame(summary).to_csv(f"{out_dir}/summary__{tag_safe}__{cond}__{START}-{N}.csv", index=False)


if __name__ == "__main__":
    main()
