"""Stage 2 stacker: all candidates (regex + bge span + LLM answers) scored by features incl. Qwen candidate log-likelihood.

usage: python stack2.py DATA_DIR --bge runs/v1 --gen runs/qwen [--gen runs/tlite] [--qscore runs/qscore]
                        [--out answer.csv] [--model lr|gb]
Trains on val (all base models were trained on train only), 5x5 grouped CV, paired bootstrap vs the vote,
then fits on all of val and writes answer.csv for test.
"""
import sys, os, re, json, csv, argparse
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cands import gen as regex_cands

ap = argparse.ArgumentParser()
ap.add_argument("data"); ap.add_argument("--bge", required=True); ap.add_argument("--gen", action="append", default=[])
ap.add_argument("--qscore", action="append", default=[]); ap.add_argument("--out", default=None); ap.add_argument("--model", default="lr")
ap.add_argument("--reps", type=int, default=5); ap.add_argument("--dump_oof", default=None)
ap.add_argument("--bge2", action="append", default=[]); ap.add_argument("--strip_period", type=int, default=0)
args = ap.parse_args()
V = ["Goods", "Transport", "Realty", "Services"]
sig = lambda x: 1 / (1 + np.exp(-np.clip(x, -50, 50)))


def fix(s, buyer):
    if s == "NONE": return s
    s = re.sub(r"[)\]]+$", "", s); s = re.sub(r"(?<=\d)\.$", "", s)
    m = re.match(r"^(\d+(?:[.,]\d+)?)\s*-\s*(\d.*)$", s)
    if m: s = m.group(2)
    if s and s[0] in ".,":
        i = buyer.find(s)
        while i > 0 and buyer[i - 1].isdigit(): s = buyer[i - 1] + s; i -= 1
    return s.strip() or "NONE"


def value(s):
    """Rough numeric value in rubles (for 'is max' features)."""
    t = s.lower().replace(" ", " ")
    m = re.search(r"\d+(?:[ ]\d{3})*(?:[.,]\d+)?", t)
    if not m:
        return 1e6 if re.search(r"милл?ион|лям|лимон", t) else (1e3 if "тысяч" in t else np.nan)
    x = m.group(0).replace(" ", "")
    if re.fullmatch(r"\d{1,3}([.,]\d{3})+", x): x = re.sub(r"[.,]", "", x)
    try: v = float(x.replace(",", "."))
    except ValueError: return np.nan
    rest = t[m.end():]
    if re.match(r"\s?(млн|милл?ион|лям|кк|мил)", rest): v *= 1e6
    elif re.match(r"\s?(к\b|т\b|тыс|тр|т\.р|т р|тыщ|тыч|косар)", rest): v *= 1e3
    return v


def load_split(split):
    src = pd.read_csv(f"{args.data}/{split}.csv", dtype=str, keep_default_na=False).set_index("chat_id")
    b = pd.read_csv(f"{args.bge}/pred_{split}.csv", dtype={"chat_id": str, "span": str}, keep_default_na=False).set_index("chat_id")
    b2 = [pd.read_csv(f"{d}/pred_{split}.csv", dtype={"chat_id": str, "span": str}, keep_default_na=False).set_index("chat_id") for d in args.bge2]
    gens = [pd.read_csv(f"{g}/qwen_pred_{split}.csv", dtype={"chat_id": str, "gen": str}, keep_default_na=False).set_index("chat_id") for g in args.gen]
    qsl = []
    for qd in args.qscore:
        q = pd.read_csv(f"{qd}/qscore_{split}.csv", dtype={"chat_id": str, "cand": str}, keep_default_na=False)
        qsl.append({k: dict(zip(g.cand, g.lp)) for k, g in q.groupby("chat_id")})
    chats = []
    for cid in src.index:
        msgs = json.loads(src.loc[cid, "payload"])
        bmsgs = [(i, m.get("text") or "") for i, m in enumerate(msgs) if not m["side"]]
        buyer = "\n".join(t for _, t in bmsgs); seller = "\n".join((m.get("text") or "") for m in msgs if m["side"])
        sb = b.loc[cid, "span"].strip(); bs = fix(sb, buyer) if sb else "NONE"
        gl = []
        for g in gens:
            gq = g.loc[cid, "gen"].strip() or "NONE"; pq = float(np.exp(g.loc[cid, "lp"]))
            s = fix(gq, buyer) if gq != "NONE" and gq in buyer else "NONE"
            gl.append(dict(s=s, p=pq if gq != "NONE" else 0.0, none=float(gq == "NONE"), pnone=pq if gq == "NONE" else 0.0))
        cands = set(regex_cands(src.loc[cid, "payload"]))
        bl = []
        for bb in b2:
            sp = bb.loc[cid, "span"].strip(); mg = float(bb.loc[cid, "margin"])
            bl.append(dict(s=fix(sp, buyer) if sp else "NONE", p=sig(mg), m=mg))
        cands |= {bs} | {x["s"] for x in gl} | {x["s"] for x in bl}
        for qs in qsl: cands |= set(qs.get(cid, {}).keys())
        cands = sorted(c for c in cands if c and c != "NONE" and c in buyer)
        chats.append(dict(id=cid, vertical=src.loc[cid, "vertical"], target=src.loc[cid].get("target", None),
                          buyer=buyer, seller=seller, bmsgs=bmsgs, n=len(msgs), bs=bs, bl=bl, pb=sig(float(b.loc[cid, "margin"])),
                          mb=float(b.loc[cid, "margin"]), gl=gl, cands=cands, qs=[qs.get(cid, {}) for qs in qsl]))
    return chats


def feats(c):
    rows, names = [], []
    vals = {s: value(s) for s in c["cands"]}
    vv = np.array([v for v in vals.values() if not np.isnan(v)])
    qst = []
    for qd in c["qs"]:
        qn = qd.get("NONE", np.nan)
        qlps = np.array([qd.get(s, np.nan) for s in c["cands"]] + ([qn] if not np.isnan(qn) else []))
        lse = np.log(np.nansum(np.exp(qlps))) if len(qlps) and not np.all(np.isnan(qlps)) else np.nan
        qst.append((qd, qn, qlps, lse))
    for s in c["cands"]:
        v = vals[s]
        pos = [i for i, t in c["bmsgs"] if s in t]
        last = max(pos) if pos else -1
        core = re.match(r"\d+", s.replace(" ", ""))
        f = [c["pb"] * (s == c["bs"]), c["mb"] * (s == c["bs"]), float(s == c["bs"]),
             float(s != c["bs"] and c["bs"] != "NONE" and (s in c["bs"] or c["bs"] in s))]
        for g in c["gl"]:
            f += [g["p"] * (s == g["s"]), float(s == g["s"]), g["none"], g["pnone"],
                  float(s != g["s"] and g["s"] != "NONE" and (s in g["s"] or g["s"] in s))]
        for x in c["bl"]:
            f += [x["p"] * (s == x["s"]), x["m"] * (s == x["s"]), float(s == x["s"]),
                  float(s != x["s"] and x["s"] != "NONE" and (s in x["s"] or x["s"] in s))]
        agree = sum([s == c["bs"]] + [s == g["s"] for g in c["gl"]] + [s == x["s"] for x in c["bl"]])
        f += [agree]
        for qd, qn, qlps, lse in qst:
            lp = qd.get(s, np.nan)
            f += [lp, lp - qn, np.exp(lp - lse) if not np.isnan(lse) else np.nan,
                  float(np.nansum(qlps > lp)) if not np.isnan(lp) else np.nan, qn - lse if not np.isnan(lse) else np.nan]
        f += [float(not np.isnan(v) and len(vv) > 0 and v >= vv.max()), float(len(vv) > 1 and not np.isnan(v) and v <= vv.min()),
              len(c["cands"]), float(bool(core) and core.group(0) in c["seller"]), c["buyer"].count(s),
              (c["n"] - 1 - last) / max(c["n"], 1), float(last == max([i for i, _ in c["bmsgs"]], default=-1)),
              len(s), float(bool(re.search(r"[^\d\s.,]", s))), float(" " in s), float(bool(re.search(r"\d", s)))]
        f += [float(c["vertical"] == v_) for v_ in V]
        rows.append(f)
    return rows


def build(chats):
    X, y, g, S = [], [], [], []
    for i, c in enumerate(chats):
        for s, f in zip(c["cands"], feats(c)):
            X.append(f); y.append(int(s == c["target"])); g.append(i); S.append(s)
    X = np.array(X, dtype=float)
    return X, np.array(y), np.array(g), np.array(S, dtype=object)


def fit(X, y):
    if args.model == "avg":
        a = _fit(X, y, "lr"); b = _fit(X, y, "gb")
        return lambda Z: (a(Z) + b(Z)) / 2
    return _fit(X, y, args.model)


def _fit(X, y, kind):
    if kind == "gb":
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                           min_samples_leaf=30, random_state=0).fit(X, y)
        return lambda Z: m.predict_proba(Z)[:, 1]
    med = np.nanmedian(X, 0); med = np.where(np.isnan(med), 0, med)
    Xf = np.where(np.isnan(X), med, X); sc = StandardScaler().fit(Xf)
    m = LogisticRegression(C=0.5, max_iter=5000).fit(sc.transform(Xf), y)
    return lambda Z: m.predict_proba(sc.transform(np.where(np.isnan(Z), med, Z)))[:, 1]


PER = re.compile(r"\s*(?:/\s*|в\s+|за\s+)(?:мес(?:яц)?|сутки|сут|час)\.?$", re.I)


def decide(chats, p, g, S, tau):
    ans = np.array(["NONE"] * len(chats), dtype=object); best = np.full(len(chats), -1.0)
    for pi, gi, si in zip(p, g, S):
        if pi > best[gi]: best[gi], ans[gi] = pi, si
    th = np.array([tau[c["vertical"]] for c in chats])
    out = np.where(best > th, ans, "NONE")
    if args.strip_period: out = np.array([PER.sub("", x) or x for x in out], dtype=object)
    return out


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
        g = c["gl"][0]; pb = c["pb"] if c["bs"] != "NONE" else 0.0
        pqv = (1 - g["pnone"]) if g["none"] else g["p"]
        sup = {"NONE": (1 - pb) + wq * (1 - pqv)}
        if c["bs"] != "NONE": sup[c["bs"]] = sup.get(c["bs"], 0) + pb
        if g["s"] != "NONE": sup[g["s"]] = sup.get(g["s"], 0) + wq * g["p"]
        res.append(max(sup.items(), key=lambda kv: kv[1])[0])
    return np.array(res, dtype=object)


val = load_split("val")
X, y, g, S = build(val)
base = vote(val)
print(f"features {X.shape[1]}, candidates {len(X)}, positives covered {y.sum()} / {sum(c['target'] != 'NONE' for c in val)}")
print("vote baseline val:", round(macro(f1s(val, base)), 4))
vert = np.array([c["vertical"] for c in val]); strat = np.array([f"{c['vertical']}_{c['target'] != 'NONE'}" for c in val])
rng = np.random.default_rng(0)
scores, probs, oof_f1, perv = [], [], [], {v: [] for v in V}
for rep in range(args.reps):
    oof = np.zeros(len(X))
    for tr_c, te_c in StratifiedKFold(5, shuffle=True, random_state=rep).split(np.zeros(len(val)), strat):
        trm, tem = np.isin(g, tr_c), np.isin(g, te_c)
        oof[tem] = fit(X[trm], y[trm])(X[tem])
    fh = f1s(val, decide(val, oof, g, S, {v: 0.5 for v in V})); oof_f1.append(fh)
    p = decide(val, oof, g, S, {v: fh[v] / 2 for v in V})
    fp = f1s(val, p); scores.append(macro(fp))
    for v in V: perv[v].append(fp[v])
    d = [macro(f1s(val, p, ix)) - macro(f1s(val, base, ix)) for ix in (rng.integers(0, len(val), len(val)) for _ in range(300))]
    probs.append(np.mean(np.array(d) > 0))
if args.dump_oof:
    pd.DataFrame({"chat_id": [c["id"] for c in val], "vertical": vert, "target": [c["target"] for c in val], "pred": p,
                  "bge": [c["bs"] for c in val], "gens": ["|".join(x["s"] for x in c["gl"]) for c in val],
                  "covered": [c["target"] in c["cands"] for c in val]}).to_csv(args.dump_oof, index=False)
print(f"STACK2[{args.model}] CV macro {np.mean(scores):.4f} ± {np.std(scores):.4f}   P(better than vote) {np.mean(probs):.3f}")
print("  per vertical:", {v: round(np.mean(x), 3) for v, x in perv.items()})

if args.out:
    fm = {v: np.mean([f[v] for f in oof_f1]) for v in V}
    tau = {v: fm[v] / 2 for v in V}
    model = fit(X, y)
    test = load_split("test")
    Xt, _, gt, St = build(test)
    pt = decide(test, model(Xt), gt, St, tau)
    pd.DataFrame({"chat_id": [c["id"] for c in test], "target_price": pt}).to_csv(args.out, index=False, quoting=csv.QUOTE_MINIMAL, encoding="utf-8")
    chk = pd.read_csv(args.out, dtype=str, keep_default_na=False)
    src = pd.read_csv(f"{args.data}/test.csv", dtype=str, keep_default_na=False)
    assert list(chk.columns) == ["chat_id", "target_price"] and len(chk) == len(src) and set(chk.chat_id) == set(src.chat_id) and (chk.target_price != "").all()
    print("tau", {v: round(x, 3) for v, x in tau.items()}, "written", args.out, "price share", round((chk.target_price != "NONE").mean(), 3))
