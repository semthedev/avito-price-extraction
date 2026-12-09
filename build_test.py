import sys, csv, numpy as np, pandas as pd
D, out, runs = sys.argv[1], sys.argv[2], sys.argv[3:]
rd=lambda f: pd.read_csv(f,dtype={"chat_id":str,"span":str},keep_default_na=False).set_index("chat_id")
te=pd.read_csv(f"{D}/test.csv",dtype=str,keep_default_na=False)
ds=[rd(f"{r}/pred_test.csv") for r in runs]
sig=lambda x:1/(1+np.exp(-np.clip(x,-50,50)))
pred=[]
for cid in te.chat_id:
    sc={}
    for d in ds:
        r=d.loc[cid]
        if r.span.strip(): sc[r.span.strip()]=sc.get(r.span.strip(),0)+sig(r.margin)
    if not sc: pred.append("NONE"); continue
    s,v=max(sc.items(),key=lambda kv:kv[1]); pred.append(s if v/len(ds)>0.5 else "NONE")
te["target_price"]=pred
te[["chat_id","target_price"]].to_csv(out,index=False,quoting=csv.QUOTE_MINIMAL,encoding="utf-8")
chk=pd.read_csv(out,dtype=str,keep_default_na=False)
assert list(chk.columns)==["chat_id","target_price"] and len(chk)==len(te) and (chk.chat_id.values==te.chat_id.values).all() and (chk.target_price!="").all() and (chk.target_price.values==te.target_price.values).all()
print(out, "rows",len(chk), te.assign(h=te.target_price!="NONE").groupby("vertical").h.mean().round(3).to_dict())
