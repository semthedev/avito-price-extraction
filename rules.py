import sys, os, re, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load, build
D=sys.argv[1]
tr=load(f"{D}/train.csv"); pos=tr[tr.target!="NONE"].target
for pat,name in [(r"\.$","ends ."),(r"[)\]]$","ends )]"),(r"\d\s*-\s*\d","has range -"),(r"^[.,]","starts .,"),(r"[?!]$","ends ?!")]:
    print(f"train targets {name}: {pos.str.contains(pat).sum()}")
va=load(f"{D}/val.csv").set_index("chat_id")
p=pd.read_csv(sys.argv[2],dtype={"chat_id":str,"span":str,"target":str},keep_default_na=False)
def buyer_text(cid):
    return "\n".join((m.get("text") or "") for m in json.loads(va.loc[cid,"payload"]) if not m["side"])
def fix(span,cid):
    s=span
    s=re.sub(r"[)\]]+$","",s)
    s=re.sub(r"(?<=\d)\.$","",s)
    m=re.match(r"^(\d+(?:[.,]\d+)?)\s*-\s*(\d.*)$",s)     # range -> upper bound
    if m: s=m.group(2)
    if s and s[0] in ".,":                                  # extend left digits
        bt=buyer_text(cid); i=bt.find(s)
        while i>0 and bt[i-1].isdigit(): s=bt[i-1]+s; i-=1
    return s
V=["Goods","Transport","Realty","Services"]
def sc(col):
    f=[]
    for v in V:
        g=p[p.vertical==v]; pr=np.where((g.margin>0)&(g[col]!=""),g[col],"NONE")
        P=(pr!="NONE").sum();T=(g.target!="NONE").sum();C=((pr!="NONE")&(pr==g.target)).sum(); f.append(2*C/(P+T))
    return round(np.mean(f),4), [round(x,4) for x in f]
p["fixed"]=[fix(s,c) for s,c in zip(p.span,p.chat_id)]
print("base",sc("span")," fixed",sc("fixed"))
ch=p[p.fixed!=p.span]
print("changed",len(ch)," now correct",(ch.fixed==ch.target).sum()," were correct",(ch.span==ch.target).sum())
print(ch[ch.span==ch.target][["span","fixed","target"]].head(10).to_string())
