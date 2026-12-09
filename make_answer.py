"""usage: make_answer.py DATA_DIR RUN_DIR [RUN_DIR ...]  -> tunes per-vertical thresholds on val, writes answer.csv"""
import sys, os, csv, json
import numpy as np, pandas as pd
D, runs = sys.argv[1], sys.argv[2:]
def rd(f): return pd.read_csv(f, dtype={"chat_id": str, "span": str, "target": str}, keep_default_na=False)
def merge(kind):
    dfs = [rd(f"{r}/pred_{kind}.csv") for r in runs]
    base = dfs[0].copy()
    if len(dfs) > 1:   # ensemble: average margin; span by vote weighted by margin
        base["margin"] = np.mean([d.set_index("chat_id").loc[base.chat_id, "margin"].values for d in dfs], 0)
        spans = pd.concat([d[["chat_id", "span", "margin"]] for d in dfs])
        best = spans.groupby(["chat_id", "span"]).margin.sum().reset_index().sort_values("margin").groupby("chat_id").tail(1)
        base["span"] = best.set_index("chat_id").loc[base.chat_id, "span"].values
    return base
val, test = merge("val"), merge("test")
V = ["Goods", "Transport", "Realty", "Services"]
def f1(g, th):
    p = np.where((g.margin > th) & (g.span != ""), g.span, "NONE")
    P = (p != "NONE").sum(); T = (g.target != "NONE").sum(); C = ((p != "NONE") & (p == g.target)).sum()
    return 2 * C / (P + T)
ths = {}
for v in V:
    g = val[val.vertical == v]
    grid = np.arange(-8, 8.01, 0.1)
    fs = np.array([f1(g, t) for t in grid])
    # smooth over neighbours to avoid overfitting to a spike (esp. Services)
    sm = np.convolve(fs, np.ones(9) / 9, mode="same")
    ths[v] = float(grid[sm.argmax()])
    print(f"{v:10s} f1@0={f1(g,0):.4f} f1@th={f1(g,ths[v]):.4f} th={ths[v]:.1f}  span-acc(pos)={(g[g.target!='NONE'].span==g[g.target!='NONE'].target).mean():.4f}")
print("val score @0:", round(np.mean([f1(val[val.vertical == v], 0) for v in V]), 4),
      " tuned:", round(np.mean([f1(val[val.vertical == v], ths[v]) for v in V]), 4))
te = load = pd.read_csv(f"{D}/test.csv", dtype=str, keep_default_na=False)
test = test.set_index("chat_id").loc[te.chat_id].reset_index()
th = test.vertical.map(ths)
test["target_price"] = np.where((test.margin > th) & (test.span.str.strip() != ""), test.span, "NONE")
out = os.path.join(runs[0], "answer.csv")
test[["chat_id", "target_price"]].to_csv(out, index=False, quoting=csv.QUOTE_MINIMAL, encoding="utf-8")
chk = pd.read_csv(out, dtype=str, keep_default_na=False)
assert list(chk.columns) == ["chat_id", "target_price"] and len(chk) == len(te) and set(chk.chat_id) == set(te.chat_id)
assert (chk.target_price != "").all() and (chk.target_price.values == test.target_price.values).all()
print("written", out, "rows", len(chk), "price share by vertical:", test.assign(h=test.target_price != "NONE").groupby("vertical").h.mean().round(3).to_dict())
json.dump(ths, open(os.path.join(runs[0], "thresholds.json"), "w"))
