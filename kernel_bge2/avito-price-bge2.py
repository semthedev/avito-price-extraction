import sys, glob, os
_d = os.path.dirname(glob.glob("/kaggle/input/**/train.csv", recursive=True)[0])
print("data dir", _d, flush=True)
sys.argv = ["train.py", "--data", _d, "--out", "/kaggle/working", "--train", "train", "--eval", "val",
            "--predict", "val,test", "--epochs", "2", "--bs", "8", "--accum", "2", "--maxlen", "768", "--freeze_emb", "1", "--seed", "7"]
import json, re, csv
import pandas as pd

def load(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)

def build(payload):
    """Return text with speaker markers and list of (start,end,side) for each message's text."""
    msgs = json.loads(payload)
    parts, spans, pos = [], [], 0
    for m in msgs:
        t = m.get("text") or ""
        tag = "Продавец: " if m["side"] else "Покупатель: "
        parts.append(tag); pos += len(tag)
        spans.append((pos, pos + len(t), bool(m["side"])))
        parts.append(t); pos += len(t)
        parts.append("\n"); pos += 1
    return "".join(parts), spans

def target_occ(text, spans, tgt):
    """All char occurrences of tgt inside buyer messages."""
    occ = []
    if tgt == "NONE" or not tgt: return occ
    for s, e, side in spans:
        if side: continue
        i = text.find(tgt, s)
        while i != -1 and i + len(tgt) <= e:
            occ.append((i, i + len(tgt)))
            i = text.find(tgt, i + 1)
    return occ

def f1_macro(df, pred_col="pred", tgt_col="target"):
    res = {}
    for v, g in df.groupby("vertical"):
        P = (g[pred_col] != "NONE").sum(); T = (g[tgt_col] != "NONE").sum()
        C = ((g[pred_col] != "NONE") & (g[pred_col] == g[tgt_col])).sum()
        res[v] = 2 * C / (P + T) if P + T else 1.0
    res["score"] = sum(res[v] for v in ["Goods", "Transport", "Realty", "Services"]) / 4
    return res

import sys, os, math, time, random, argparse, json
import numpy as np, torch, torch.nn as nn, pandas as pd
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--train", default="train")          # comma list
ap.add_argument("--eval", default="val")             # file to score (has target) or ""
ap.add_argument("--predict", default="val,test")     # files to dump raw predictions for
ap.add_argument("--model", default="BAAI/bge-m3")
ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=float, default=2)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--accum", type=int, default=2)
ap.add_argument("--maxlen", type=int, default=1024)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--maxans", type=int, default=16)
ap.add_argument("--freeze_emb", type=int, default=0)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
use_amp = dev.type == "cuda"
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
print("device", dev, flush=True)
tok = AutoTokenizer.from_pretrained(args.model)

def encode(df, with_target):
    items = []
    for r in df.itertuples():
        text, spans = build(r.payload)
        prefix = f"Категория: {r.vertical}\n"
        full = prefix + text
        spans = [(s + len(prefix), e + len(prefix), side) for s, e, side in spans]
        enc = tok(full, return_offsets_mapping=True, truncation=True, max_length=args.maxlen)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        n = len(ids)
        buyer = np.zeros(n, bool); msg = np.full(n, -1)
        for k, (s, e, side) in enumerate(spans):
            for t, (a, b) in enumerate(offs):
                if b > a and a < e and b > s:
                    msg[t] = k
                    if not side: buyer[t] = True
        it = dict(id=r.chat_id, vertical=r.vertical, text=full, ids=ids, offs=offs, buyer=buyer, msg=msg)
        if with_target:
            occ = target_occ(full, spans, r.target)
            st, en = set(), set()
            for s, e in occ:
                ts = [t for t, (a, b) in enumerate(offs) if b > a and (a == s or (a + 1 == s and full[a] == " "))]
                te = [t for t, (a, b) in enumerate(offs) if b > a and b == e]
                if ts and te and te[0] >= ts[0]:
                    st.add(ts[0]); en.add(te[0])
            it["target"] = r.target
            it["st"] = sorted(st) or [0]; it["en"] = sorted(en) or [0]
            if r.target != "NONE" and not st: it["skip"] = True   # unalignable / truncated positive
        items.append(it)
    return items

def batches(items, bs, shuffle):
    idx = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))
    chunks = [idx[i:i + bs] for i in range(0, len(idx), bs)]
    if shuffle: random.shuffle(chunks)
    for ch in chunks:
        b = [items[i] for i in ch]
        L = max(len(x["ids"]) for x in b)
        ids = torch.full((len(b), L), tok.pad_token_id); att = torch.zeros((len(b), L), dtype=torch.long)
        allow = torch.zeros((len(b), L), dtype=torch.bool)
        for i, x in enumerate(b):
            n = len(x["ids"]); ids[i, :n] = torch.tensor(x["ids"]); att[i, :n] = 1
            allow[i, :n] = torch.from_numpy(x["buyer"]); allow[i, 0] = True
        yield b, ids, att, allow

class QA(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = AutoModel.from_pretrained(args.model)
        self.head = nn.Linear(self.enc.config.hidden_size, 2)
    def forward(self, ids, att, allow):
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            h = self.enc(input_ids=ids, attention_mask=att).last_hidden_state
            lg = self.head(h)
        lg = lg.float()
        lg = lg.masked_fill(~allow.unsqueeze(-1), -1e4)
        return lg[..., 0], lg[..., 1]

def mloss(logits, targets):
    lp = torch.log_softmax(logits, -1)
    out = []
    for i, t in enumerate(targets):
        out.append(-torch.logsumexp(lp[i, t], 0))
    return torch.stack(out).mean()

model = QA()
if args.freeze_emb: model.enc.embeddings.word_embeddings.weight.requires_grad_(False)
model.to(dev)

def predict(items):
    model.eval(); res = []
    with torch.no_grad():
        for b, ids, att, allow in batches(items, 16, False):
            s, e = model(ids.to(dev), att.to(dev), allow.to(dev))
            s, e = s.cpu().numpy(), e.cpu().numpy()
            for i, x in enumerate(b):
                n = len(x["ids"]); si, ei = s[i, :n], e[i, :n]
                null = si[0] + ei[0]
                cand = np.where(x["buyer"])[0]
                best, bs_, be_ = -1e9, 0, 0
                # top starts for speed
                for a in cand[np.argsort(-si[cand])[:20]]:
                    for c in range(a, min(n, a + args.maxans)):
                        if not x["buyer"][c] or x["msg"][c] != x["msg"][a]: break
                        sc = si[a] + ei[c]
                        if sc > best: best, bs_, be_ = sc, a, c
                span = x["text"][x["offs"][bs_][0]:x["offs"][be_][1]].strip() if best > -1e8 else ""
                res.append(dict(chat_id=x["id"], vertical=x["vertical"], span=span, margin=float(best - null),
                                target=x.get("target")))
    model.train()
    return pd.DataFrame(res)

def evaluate(df):
    best = {}
    for v, g in df.groupby("vertical"):
        bt, bf = 0.0, -1
        for th in np.arange(-6, 6.01, 0.25):
            p = np.where((g.margin > th) & (g.span != ""), g.span, "NONE")
            P = (p != "NONE").sum(); T = (g.target != "NONE").sum(); C = ((p != "NONE") & (p == g.target)).sum()
            f = 2 * C / (P + T)
            if f > bf: bf, bt = f, th
        p0 = np.where((g.margin > 0) & (g.span != ""), g.span, "NONE")
        P = (p0 != "NONE").sum(); T = (g.target != "NONE").sum(); C = ((p0 != "NONE") & (p0 == g.target)).sum()
        best[v] = dict(f1_at0=round(2 * C / (P + T), 4), best_f1=round(bf, 4), th=float(bt))
    best["score_at0"] = round(np.mean([best[v]["f1_at0"] for v in ["Goods", "Transport", "Realty", "Services"]]), 4)
    best["score_tuned"] = round(np.mean([best[v]["best_f1"] for v in ["Goods", "Transport", "Realty", "Services"]]), 4)
    return best

t0 = time.time()
tr = pd.concat([load(f"{args.data}/{f}.csv") for f in args.train.split(",")])
if args.limit: tr = tr.sample(args.limit, random_state=0)
train_items = [x for x in encode(tr, True) if not x.get("skip")]
print(f"train items {len(train_items)} enc {time.time()-t0:.0f}s", flush=True)
ev_items = encode(load(f"{args.data}/{args.eval}.csv"), True) if args.eval else None
if ev_items and args.limit: ev_items = ev_items[:1000]

steps_per_epoch = math.ceil(len(train_items) / args.bs)
total = int(steps_per_epoch * args.epochs / args.accum)
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW([{"params": [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("head")], "lr": args.lr},
                         {"params": model.head.parameters(), "lr": args.lr * 20}], weight_decay=0.01)
sch = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
model.train(); step = 0; done = False; ep = 0; t0 = time.time(); run = 0
while not done:
    for k, (b, ids, att, allow) in enumerate(batches(train_items, args.bs, True)):
        s, e = model(ids.to(dev), att.to(dev), allow.to(dev))
        loss = (mloss(s, [x["st"] for x in b]) + mloss(e, [x["en"] for x in b])) / 2
        scaler.scale(loss / args.accum).backward(); run = 0.98 * run + 0.02 * loss.item()
        if (k + 1) % args.accum == 0:
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0); scaler.step(opt); scaler.update(); sch.step(); opt.zero_grad(); step += 1
            if step % 50 == 0:
                print(f"ep {ep} step {step}/{total} loss {run:.4f} {time.time()-t0:.0f}s", flush=True)
            if step >= total: done = True; break
    ep += 1
    if ev_items and not done:
        r = evaluate(predict(ev_items)); print("EVAL ep", ep, json.dumps(r), flush=True)

if os.environ.get("SAVE_MODEL"): torch.save(model.state_dict(), f"{args.out}/model.pt")
for f in [x for x in args.predict.split(",") if x]:
    d = load(f"{args.data}/{f}.csv")
    if args.limit: d = d.head(1000)
    df = predict(encode(d, "target" in d.columns))
    df.to_csv(f"{args.out}/pred_{f}.csv", index=False)
    if "target" in d.columns:
        print("FINAL", f, json.dumps(evaluate(df)), flush=True)
print("done", time.time() - t0, flush=True)
