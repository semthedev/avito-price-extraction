import sys, os, json, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load, build
D=sys.argv[1]; p=pd.read_csv(sys.argv[2],dtype=str,keep_default_na=False); p["margin"]=p.margin.astype(float)
va=load(f"{D}/val.csv").set_index("chat_id")
p["pred"]=[s if m>0 and s else "NONE" for s,m in zip(p.span,p.margin)]
e=p[p.pred!=p.target]
print("errors by type:", e.assign(t=["FP" if t=="NONE" else ("FN" if q=="NONE" else "WRONG") for t,q in zip(e.target,e.pred)]).groupby(["vertical","t"]).size().unstack(fill_value=0).to_string())
w=e[(e.target!="NONE")&(e.pred!="NONE")]
print("\nWRONG span examples (target | pred):"); 
for r in w.head(40).itertuples(): print(f"  {r.vertical[:4]} {r.target!r:22} | {r.pred!r}")
s=e[e.vertical=="Services"]
print("\nServices errors:")
for r in s.head(12).itertuples():
    print("====",r.target,"| pred",r.pred, round(r.margin,2))
    for x in json.loads(va.loc[r.chat_id,"payload"])[:8]: print("  S:" if x["side"] else "  B:",(x["text"] or "")[:200].replace("\n"," | "))
