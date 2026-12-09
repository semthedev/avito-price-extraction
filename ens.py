import sys, numpy as np, pandas as pd
V=["Goods","Transport","Realty","Services"]
runs=sys.argv[1:]
def rd(f): return pd.read_csv(f,dtype={"chat_id":str,"span":str,"target":str},keep_default_na=False)
ds=[rd(f"{r}/pred_val.csv").set_index("chat_id") for r in runs]
base=ds[0]
def f1(pred,g):
    P=(pred!="NONE").sum();T=(g.target!="NONE").sum();C=((pred!="NONE")&(pred==g.target)).sum();return 2*C/(P+T)
def score(pred):
    return {v:round(f1(pred[base.vertical==v],base[base.vertical==v]),4) for v in V}
sig=lambda x:1/(1+np.exp(-x))
for name,rule in [("sumprob",0),("max",1)]:
    pr=[]
    for cid in base.index:
        sc={}
        for d in ds:
            r=d.loc[cid]; p=sig(r.margin)
            if r.span: sc[r.span]=sc.get(r.span,0)+p if rule==0 else max(sc.get(r.span,0),p)
        if not sc: pr.append("NONE");continue
        s,v=max(sc.items(),key=lambda kv:kv[1])
        pr.append(s if (v/len(ds) if rule==0 else v)>0.5 else "NONE")
    pr=np.array(pr); r=score(pr); print(name,r,"score",round(np.mean(list(r.values())),4))
for i,d in enumerate(ds):
    pr=np.where((d.margin>0)&(d.span!=""),d.span,"NONE"); r=score(pr); print("single",runs[i],round(np.mean(list(r.values())),4))
