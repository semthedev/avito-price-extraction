"""combine.py DATA BGE_RUN QWEN_RUN SPLIT [OUT]: vote bge-m3 span + Qwen generation (+boundary rules)"""
import sys, re, json, csv, numpy as np, pandas as pd
D, B, Q, split = sys.argv[1:5]; out = sys.argv[5] if len(sys.argv) > 5 else None
src = pd.read_csv(f"{D}/{split}.csv", dtype=str, keep_default_na=False).set_index("chat_id")
b = pd.read_csv(f"{B}/pred_{split}.csv", dtype={"chat_id": str, "span": str, "target": str}, keep_default_na=False).set_index("chat_id").loc[src.index]
q = pd.read_csv(f"{Q}/qwen_pred_{split}.csv", dtype={"chat_id": str, "gen": str, "target": str}, keep_default_na=False).set_index("chat_id").loc[src.index]
sig = lambda x: 1 / (1 + np.exp(-np.clip(x, -50, 50)))
def bt(cid): return "\n".join((m.get("text") or "") for m in json.loads(src.loc[cid, "payload"]) if not m["side"])
def fix(s, cid):
    if s == "NONE": return s
    s = re.sub(r"[)\]]+$", "", s); s = re.sub(r"(?<=\d)\.$", "", s)
    m = re.match(r"^(\d+(?:[.,]\d+)?)\s*-\s*(\d.*)$", s)
    if m: s = m.group(2)
    if s and s[0] in ".,":
        t = bt(cid); i = t.find(s)
        while i > 0 and t[i - 1].isdigit(): s = t[i - 1] + s; i -= 1
    return s.strip() or "NONE"
pb_ = sig(b.margin.values); sb = np.where(b.span.str.strip() != "", b.span.str.strip(), "NONE")
pb = np.where(sb != "NONE", pb_, 0.0)
gq = q.gen.str.strip().replace("", "NONE").values
pq_raw = np.exp(q.lp.values)
pq = np.where(gq != "NONE", pq_raw, 1 - pq_raw)
# Qwen output must be in buyer text
inb = np.array([g == "NONE" or g in bt(c) for g, c in zip(gq, src.index)])
def vote(wb=1.0, wq=1.0):
    res = []
    for i in range(len(src)):
        sup = {"NONE": wb * (1 - pb[i]) + wq * (1 - pq[i])}
        if sb[i] != "NONE": sup[sb[i]] = sup.get(sb[i], 0) + wb * pb[i]
        if gq[i] != "NONE" and inb[i]: sup[gq[i]] = sup.get(gq[i], 0) + wq * pq[i]
        res.append(max(sup.items(), key=lambda kv: kv[1])[0])
    return np.array(res)
V = ["Goods", "Transport", "Realty", "Services"]
def score(pred):
    t = src.target.values; f = []
    for v in V:
        m = src.vertical.values == v; p = pred[m]; tt = t[m]
        P = (p != "NONE").sum(); T = (tt != "NONE").sum(); C = ((p != "NONE") & (p == tt)).sum(); f.append(2 * C / (P + T))
    return round(np.mean(f), 4), [round(x, 3) for x in f]
cands = {
  "bge": np.where(pb > 0.5, sb, "NONE"), "qwen": np.where(inb, gq, "NONE"),
  "vote": vote(), "vote_q1.2": vote(1, 1.2), "vote_b1.2": vote(1.2, 1),
}
if "target" in src:
    print("qwen output not in buyer text:", (~inb).sum(), " models agree:", (np.where(pb > .5, sb, "NONE") == gq).mean().round(4))
    for k, p in cands.items():
        pf = np.array([fix(s, c) for s, c in zip(p, src.index)])
        print(f"{k:10s} raw {score(p)}   +rules {score(pf)}")
if out:
    p = np.array([fix(s, c) for s, c in zip(cands["vote_q1.2"], src.index)])
    pd.DataFrame({"chat_id": src.index, "target_price": p}).to_csv(out, index=False, quoting=csv.QUOTE_MINIMAL, encoding="utf-8")
    c = pd.read_csv(out, dtype=str, keep_default_na=False); assert len(c) == len(src) and (c.target_price != "").all()
    print("written", out, len(c), "price share", (c.target_price != "NONE").mean().round(3))
