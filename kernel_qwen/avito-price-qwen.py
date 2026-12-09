import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "bitsandbytes", "peft"], check=False)

import os, glob, json, math, random, time
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model

MODEL = "Qwen/Qwen2.5-7B-Instruct"
D = os.path.dirname(glob.glob("/kaggle/input/**/train.csv", recursive=True)[0])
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

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.float16)
model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, torch_dtype=torch.float16,
                                             device_map={"": 0}, attn_implementation="sdpa")
log("model loaded")
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                       target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
model.print_trainable_parameters()

# ---------------- data
tr = load("train")
items = []
for r in tr.itertuples():
    p = prompt_ids(r.vertical, r.payload)
    a = tok(r.target, add_special_tokens=False)["input_ids"] + [tok.convert_tokens_to_ids("<|im_end|>")]
    items.append((p, a))
log("train encoded", len(items), "mean len", np.mean([len(p) + len(a) for p, a in items]))
assert isinstance(items[0][0], list) and len(items[0][0]) > 50, type(items[0][0])

def train_batches():
    idx = sorted(range(len(items)), key=lambda i: len(items[i][0]) + len(items[i][1]))
    ch = [idx[i:i + BS] for i in range(0, len(idx), BS)]; random.shuffle(ch)
    for c in ch:
        seqs = [items[i][0] + items[i][1] for i in c]
        labs = [[-100] * len(items[i][0]) + items[i][1] for i in c]
        L = max(map(len, seqs))
        ids = torch.full((len(c), L), tok.pad_token_id); lab = torch.full((len(c), L), -100); att = torch.zeros((len(c), L), dtype=torch.long)
        for j, (s, l) in enumerate(zip(seqs, labs)):   # right pad for training
            ids[j, :len(s)] = torch.tensor(s); lab[j, :len(l)] = torch.tensor(l); att[j, :len(s)] = 1
        yield ids, att, lab

params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
total = math.ceil(len(items) / BS) * EPOCHS // ACCUM
warm = int(0.03 * total)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * max(0.0, 0.5 * (1 + math.cos(math.pi * s / total))))
scaler = torch.amp.GradScaler("cuda")
model.train(); step = 0; run = None; k = 0; stop = False
for ep in range(EPOCHS):
    for ids, att, lab in train_batches():
        with torch.autocast("cuda", dtype=torch.float16):
            inner = model.base_model.model
            h = inner.model(input_ids=ids.cuda(), attention_mask=att.cuda()).last_hidden_state
            lab = lab.cuda(); sel = lab[:, 1:] != -100          # position t predicts token t+1
            hs = h[:, :-1][sel]; tg = lab[:, 1:][sel]
            loss = torch.nn.functional.cross_entropy(inner.lm_head(hs).float(), tg)
        if not torch.isfinite(loss): log("non-finite loss, skip"); opt.zero_grad(); continue
        scaler.scale(loss / ACCUM).backward(); k += 1
        run = loss.item() if run is None else 0.98 * run + 0.02 * loss.item()
        if k % ACCUM == 0:
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(); step += 1
            if step % 25 == 0: log(f"step {step}/{total} loss {run:.4f}")
            if time.time() - T0 > TRAIN_BUDGET_S: log("time budget hit"); stop = True; break
    if stop: break
model.save_pretrained(f"{OUT}/adapter")
log("training done, adapter saved")

# ---------------- inference
model.eval(); model.config.use_cache = True
NONE_FIRST = tok("NONE", add_special_tokens=False)["input_ids"][0]
IM_END = tok.convert_tokens_to_ids("<|im_end|>")

@torch.no_grad()
def infer(df, name):
    ps = [prompt_ids(r.vertical, r.payload) for r in df.itertuples()]
    order = np.argsort([len(p) for p in ps]); res = [None] * len(ps)
    B = 16
    for bi in range(0, len(order), B):
        b = order[bi:bi + B]; L = max(len(ps[i]) for i in b)
        ids = torch.full((len(b), L), tok.pad_token_id); att = torch.zeros((len(b), L), dtype=torch.long)
        for j, i in enumerate(b):
            ids[j, L - len(ps[i]):] = torch.tensor(ps[i]); att[j, L - len(ps[i]):] = 1
        with torch.autocast("cuda", dtype=torch.float16):
            out = model.generate(input_ids=ids.cuda(), attention_mask=att.cuda(), max_new_tokens=20, do_sample=False,
                                 output_scores=True, return_dict_in_generate=True, eos_token_id=IM_END, pad_token_id=tok.pad_token_id)
        seq = out.sequences[:, L:]
        lps = [torch.log_softmax(s.float(), -1) for s in out.scores]
        for j, i in enumerate(b):
            toks, lp = [], 0.0
            for t in range(seq.shape[1]):
                tid = seq[j, t].item()
                if tid in (IM_END, tok.pad_token_id): break
                toks.append(tid); lp += lps[t][j, tid].item()
            lp_none = lps[0][j, NONE_FIRST].item()
            res[i] = dict(gen=tok.decode(toks).strip(), lp=lp, lp_none_first=lp_none)
        if (bi // B) % 20 == 0: log(name, bi, "/", len(order))
    o = df[["chat_id", "vertical"] + (["target"] if "target" in df else [])].copy()
    o["gen"] = [r["gen"] for r in res]; o["lp"] = [r["lp"] for r in res]; o["lp_none_first"] = [r["lp_none_first"] for r in res]
    o.to_csv(f"{OUT}/qwen_pred_{name}.csv", index=False)
    if "target" in o:
        V = ["Goods", "Transport", "Realty", "Services"]; f = {}
        for v in V:
            g = o[o.vertical == v]; P = (g.gen != "NONE").sum(); T = (g.target != "NONE").sum(); C = ((g.gen != "NONE") & (g.gen == g.target)).sum()
            f[v] = round(2 * C / (P + T), 4)
        log("VAL F1", f, "macro", round(np.mean(list(f.values())), 4))

infer(load("val"), "val")
infer(load("test"), "test")
log("all done")
