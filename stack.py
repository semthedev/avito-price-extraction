"""Stage 1 stacker: choose between bge-m3 span, Qwen answer and NONE with a logistic regression.

usage: python stack.py DATA_DIR BGE_RUN QWEN_RUN [OUT_ANSWER]
  - trains on val (bge v1 and Qwen were trained on train only), evaluates with 5x5 grouped CV,
    compares to the bge+Qwen vote with a paired bootstrap, then writes answer.csv for test.
"""
import sys, re, json, csv
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold

D, B, Q = sys.argv[1:4]
OUT = sys.argv[4] if len(sys.argv) > 4 else None
MODE = sys.argv[5] if len(sys.argv) > 5 else "f1half"   # f1half | hybrid
V = ["Goods", "Transport", "Realty", "Services"]
sig = lambda x: 1 / (1 + np.exp(-np.clip(x, -50, 50)))


def fix(s, buyer):
    """Boundary rules (validated on train labels)."""
    if s == "NONE": return s
    s = re.sub(r"[)\]]+$", "", s); s = re.sub(r"(?<=\d)\.$", "", s)
    m = re.match(r"^(\d+(?:[.,]\d+)?)\s*-\s*(\d.*)$", s)
    if m: s = m.group(2)
    if s and s[0] in ".,":
        i = buyer.find(s)
        while i > 0 and buyer[i - 1].isdigit(): s = buyer[i - 1] + s; i -= 1
    return s.strip() or "NONE"


def load_split(split):
    src = pd.read_csv(f"{D}/{split}.csv", dtype=str, keep_default_na=False).set_index("chat_id")
    b = pd.read_csv(f"{B}/pred_{split}.csv", dtype={"chat_id": str, "span": str}, keep_default_na=False).set_index("chat_id").loc[src.index]
    q = pd.read_csv(f"{Q}/qwen_pred_{split}.csv", dtype={"chat_id": str, "gen": str}, keep_default_na=False).set_index("chat_id").loc[src.index]
    chats = []
    for cid in src.index:
        buyer = "\n".join((m.get("text") or "") for m in json.loads(src.loc[cid, "payload"]) if not m["side"])
        sb = b.loc[cid, "span"].strip(); mb = float(b.loc[cid, "margin"])
        gq = q.loc[cid, "gen"].strip() or "NONE"; lq = float(q.loc[cid, "lp"]); lqn = float(q.loc[cid, "lp_none_first"])
        bs = fix(sb, buyer) if sb else "NONE"
        qs = fix(gq, buyer) if gq != "NONE" and gq in buyer else "NONE"
        pq = np.exp(lq)
        chats.append(dict(id=cid, vertical=src.loc[cid, "vertical"], target=src.loc[cid].get("target", None),
                          bs=bs, pb=sig(mb), mb=mb, qs=qs, pq=pq if gq != "NONE" else 0.0,
                          q_none=float(gq == "NONE"), pq_none=pq if gq == "NONE" else 0.0, lqn=lqn))
    return chats


def candidates(c):
    """One row per distinct candidate string of a chat."""
    out = {}
    for s in {c["bs"], c["qs"]} - {"NONE"}:
        fb, fq = s == c["bs"], s == c["qs"]
        other = c["qs"] if fb and not fq else (c["bs"] if fq and not fb else None)
        nested = float(other not in (None, "NONE") and (s in other or other in s))
        f = [c["pb"] * fb, c["mb"] * fb, float(fb), c["pq"] * fq, float(fq), float(fb and fq),
             c["q_none"], c["pq_none"], c["lqn"], nested, len(s), float(bool(re.search(r"[^\d\s.,]", s))),
             float(" " in s)] + [float(c["vertical"] == v) for v in V]
        out[s] = f
    return out


def build(chats):
    X, y, g, s_ = [], [], [], []
    for i, c in enumerate(chats):
        for s, f in candidates(c).items():
            X.append(f); y.append(int(s == c["target"])); g.append(i); s_.append(s)
    return np.array(X), np.array(y), np.array(g), np.array(s_, dtype=object)


def decide(chats, p, g, s_, tau):
    ans = np.array(["NONE"] * len(chats), dtype=object); best = np.full(len(chats), -1.0)
    for pi, gi, si in zip(p, g, s_):
        if pi > best[gi]: best[gi], ans[gi] = pi, si
    th = np.array([tau[c["vertical"]] for c in chats])
    return np.where(best > th, ans, "NONE")


def f1s(chats, pred, idx=None):
    idx = np.arange(len(chats)) if idx is None else idx
    vert = np.array([c["vertical"] for c in chats]); t = np.array([c["target"] for c in chats], dtype=object)
    out = {}
    for v in V:
        m = idx[vert[idx] == v]; pp, tt = pred[m], t[m]
        P = (pp != "NONE").sum(); T = (tt != "NONE").sum(); C = ((pp != "NONE") & (pp == tt)).sum()
        out[v] = 2 * C / (P + T) if P + T else 1.0
    return out


macro = lambda d: float(np.mean([d[v] for v in V]))


def vote(chats, wq=1.2):
    res = []
    for c in chats:
        pb = c["pb"] if c["bs"] != "NONE" else 0.0
        pqv = (1 - c["pq_none"]) if c["q_none"] else c["pq"]      # P(Qwen says "a price")
        sup = {"NONE": (1 - pb) + wq * (1 - pqv)}
        if c["bs"] != "NONE": sup[c["bs"]] = sup.get(c["bs"], 0) + c["pb"]
        if c["qs"] != "NONE": sup[c["qs"]] = sup.get(c["qs"], 0) + wq * c["pq"]
        res.append(max(sup.items(), key=lambda kv: kv[1])[0])
    return np.array(res, dtype=object)


def fit(X, y):
    sc = StandardScaler().fit(X)
    m = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X), y)
    return lambda Z: m.predict_proba(sc.transform(Z))[:, 1]


val = load_split("val")
X, y, g, S = build(val)
base = vote(val)
print("vote baseline val:", round(macro(f1s(val, base)), 4), {k: round(v, 3) for k, v in f1s(val, base).items()})
print("candidates:", len(X), " chats with a candidate:", len(set(g)), " candidate==target rate:", round(y.mean(), 3))

vert = np.array([c["vertical"] for c in val]); haspos = np.array([c["target"] != "NONE" for c in val])
strat = np.array([f"{v}_{h}" for v, h in zip(vert, haspos)])
rng = np.random.default_rng(0)
res = {"half": [], "f1half": [], "hybrid": []}; gains = {"half": [], "f1half": [], "hybrid": []}; pv = {v: [] for v in V}; oof_f1 = []
for rep in range(5):
    oof = np.zeros(len(X))
    for tr_c, te_c in StratifiedKFold(5, shuffle=True, random_state=rep).split(np.zeros(len(val)), strat):
        trm, tem = np.isin(g, tr_c), np.isin(g, te_c)
        oof[tem] = fit(X[trm], y[trm])(X[tem])
    # tau = 0.5 vs tau_v = F1_v/2 (F1 of the OOF stacker at 0.5, so no peak-hunting)
    p_half = decide(val, oof, g, S, {v: 0.5 for v in V})
    f_half = f1s(val, p_half); oof_f1.append(f_half)
    tau = {v: f_half[v] / 2 for v in V}
    p_f1 = decide(val, oof, g, S, tau)
    p_h = np.where(vert == "Services", p_f1, base)
    for v in V:
        pv[v].append(f1s(val, p_f1)[v] - f1s(val, base)[v])
    for name, p in [("half", p_half), ("f1half", p_f1), ("hybrid", p_h)]:
        res[name].append(macro(f1s(val, p)))
        idxs = [rng.integers(0, len(val), len(val)) for _ in range(300)]
        d = [macro(f1s(val, p, ix)) - macro(f1s(val, base, ix)) for ix in idxs]
        gains[name].append(np.mean(np.array(d) > 0))
for name in res:
    print(f"stacker tau={name:7s} CV macro {np.mean(res[name]):.4f} ± {np.std(res[name]):.4f}   P(better than vote) {np.mean(gains[name]):.3f}")
print("per-vertical F1 change stacker(f1half) - vote:", {v: round(np.mean(x), 4) for v, x in pv.items()})
fm = {v: np.mean([f[v] for f in oof_f1]) for v in V}
print("OOF per-vertical F1 at 0.5:", {v: round(x, 3) for v, x in fm.items()})

if OUT:
    tau = {v: fm[v] / 2 for v in V}
    model = fit(X, y)
    test = load_split("test")
    Xt, _, gt, St = build(test)
    pt = decide(test, model(Xt), gt, St, tau)
    if MODE == "hybrid":
        pt = np.where(np.array([c["vertical"] for c in test]) == "Services", pt, vote(test))
    ids = [c["id"] for c in test]
    pd.DataFrame({"chat_id": ids, "target_price": pt}).to_csv(OUT, index=False, quoting=csv.QUOTE_MINIMAL, encoding="utf-8")
    chk = pd.read_csv(OUT, dtype=str, keep_default_na=False)
    src = pd.read_csv(f"{D}/test.csv", dtype=str, keep_default_na=False)
    assert list(chk.columns) == ["chat_id", "target_price"] and len(chk) == len(src) and set(chk.chat_id) == set(src.chat_id) and (chk.target_price != "").all()
    print("tau:", {v: round(x, 3) for v, x in tau.items()}, " written", OUT)
