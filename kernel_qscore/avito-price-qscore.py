import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "bitsandbytes", "peft"], check=False)

import os, glob, json, math, random, time
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model

MODEL = "Qwen/Qwen2.5-7B-Instruct"
D = os.path.dirname(glob.glob("/kaggle/input/**/train.csv", recursive=True)[0])
A = os.path.dirname(glob.glob("/kaggle/input/**/adapter_config.json", recursive=True)[0])
C = os.path.dirname(glob.glob("/kaggle/input/**/cands_val.jsonl", recursive=True)[0])
OUT = "/kaggle/working"
MAX_PROMPT = 1200          # tokens of dialogue kept
BS, ACCUM, LR, EPOCHS = 4, 4, 2e-4, 1
TRAIN_BUDGET_S = 5.5 * 3600
T0 = time.time()
random.seed(0); torch.manual_seed(0)
def log(*a): print(f"[{time.time()-T0:7.0f}s]", *a, flush=True)

def load(f): return pd.read_csv(f"{D}/{f}.csv", dtype=str, keep_default_na=False)

tok = AutoTokenizer.from_pretrained(MODEL)
tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token

SYS = ("Ты извлекаешь из чата Авито максимальную цену, за которую ПОКУПАТЕЛЬ готов купить товар или услугу: "
       "его предложение, бюджет или приемлемая для него сумма. Если цен несколько, бери самую высокую; для диапазона — верхнюю границу. "
       "Цены продавца, скидки, доставка и доплаты не считаются. Верни цену ровно так, как она написана в сообщении покупателя "
       "(без слов 'за', 'до', 'максимум' и завершающего '?'), или NONE, если такой цены нет.")

def dialog_text(payload):
    lines = []
    for m in json.loads(payload):
        t = (m.get("text") or "").strip()
        lines.append(("Продавец: " if m["side"] else "Покупатель: ") + t)
    return "\n".join(lines)

def prompt_ids(vertical, payload):
    d = dialog_text(payload)
    ids = tok(d, add_special_tokens=False)["input_ids"]
    if len(ids) > MAX_PROMPT:   # keep head and tail
        h = MAX_PROMPT // 3
        d = tok.decode(ids[:h]) + "\n...\n" + tok.decode(ids[-(MAX_PROMPT - h):])
    msgs = [{"role": "system", "content": SYS},
            {"role": "user", "content": f"Категория: {vertical}\n\nЧат:\n{d}\n\nОтвет:"}]
    text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    return list(tok(text, add_special_tokens=False)["input_ids"])


from peft import PeftModel
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.float16)
base = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, dtype=torch.float16,
                                            device_map={"": 0}, attn_implementation="sdpa")
model = PeftModel.from_pretrained(base, A); model.eval()
log("model+adapter loaded from", A)
IM_END = tok.convert_tokens_to_ids("<|im_end|>")
PAD = tok.pad_token_id

def cand_ids(c): return list(tok(c, add_special_tokens=False)["input_ids"]) + [IM_END]

@torch.no_grad()
def score_full(p, cands):
    """Reference: full sequences prompt+cand."""
    res = []
    for c in cands:
        ci = cand_ids(c); ids = torch.tensor([p + ci]).cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            lg = model(input_ids=ids).logits[0].float().log_softmax(-1)
        res.append(sum(lg[len(p) - 1 + j, t].item() for j, t in enumerate(ci)))
    return res

@torch.no_grad()
def score_cache(p, cands):
    ids = torch.tensor([p]).cuda()
    with torch.autocast("cuda", dtype=torch.float16):
        out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
    first = out.logits[0, -1].float().log_softmax(-1)
    pkv = out.past_key_values
    cis = [cand_ids(c) for c in cands]; n = len(cis); Lc = max(map(len, cis)); Lp = len(p)
    pkv.batch_repeat_interleave(n)
    x = torch.full((n, Lc), PAD); m = torch.zeros((n, Lp + Lc), dtype=torch.long); m[:, :Lp] = 1
    for i, ci in enumerate(cis):
        x[i, :len(ci)] = torch.tensor(ci); m[i, Lp:Lp + len(ci)] = 1
    pos = torch.arange(Lp, Lp + Lc).unsqueeze(0).expand(n, -1)
    with torch.autocast("cuda", dtype=torch.float16):
        lg = model(input_ids=x.cuda(), attention_mask=m.cuda(), past_key_values=pkv, position_ids=pos.cuda(),
                   cache_position=torch.arange(Lp, Lp + Lc).cuda()).logits.float().log_softmax(-1)
    res = []
    for i, ci in enumerate(cis):
        s = first[ci[0]].item() + sum(lg[i, j - 1, ci[j]].item() for j in range(1, len(ci)))
        res.append(s)
    return res

def load_split(split):
    df = pd.read_csv(f"{D}/{split}.csv", dtype=str, keep_default_na=False).set_index("chat_id")
    cands = [json.loads(l) for l in open(f"{C}/cands_{split}.jsonl")]
    return df, cands

# --- self-test: cache vs full on a few chats
dfv, cv = load_split("val")
mode = "cache"
try:
    diffs = []
    for item in cv[:6]:
        r = dfv.loc[item["chat_id"]]; p = prompt_ids(r.vertical, r.payload)
        a, b = score_cache(p, item["cands"]), score_full(p, item["cands"])
        diffs += [abs(x - y) for x, y in zip(a, b)]
        log("selftest", item["cands"][:4], [round(x, 2) for x in a[:4]], [round(y, 2) for y in b[:4]])
    log("selftest max abs diff", max(diffs))
    if max(diffs) > 0.3: mode = "full"
except Exception as e:
    log("cache mode failed:", repr(e)); mode = "full"
log("MODE", mode)
scorer = score_cache if mode == "cache" else score_full

for split in ["val", "test"]:
    df, cands = (dfv, cv) if split == "val" else load_split(split)
    rows = []; t1 = time.time()
    for k, item in enumerate(cands):
        r = df.loc[item["chat_id"]]; p = prompt_ids(r.vertical, r.payload)
        try:
            sc = scorer(p, item["cands"])
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); sc = score_full(p, item["cands"])
        for c, s in zip(item["cands"], sc):
            rows.append({"chat_id": item["chat_id"], "cand": c, "lp": s})
        if k % 500 == 0: log(split, k, "/", len(cands), f"{time.time()-t1:.0f}s")
    pd.DataFrame(rows).to_csv(f"{OUT}/qscore_{split}.csv", index=False)
    log("saved", split, len(rows))
log("all done")
