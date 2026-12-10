"""Candidate files for kernel_qscore/: cands_{val,test}.jsonl.

Candidates = regex price-like spans (cands.py) + bge-m3 span + Qwen answer (raw and after boundary rules), + NONE.
usage: python make_cands.py DATA_DIR runs/v1 runs/qwen OUT_DIR
"""
import sys, os, json, re
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cands import gen

D, BGE, QWEN, OUT = sys.argv[1:5]


def fix(s, buyer):
    if s == "NONE": return s
    s = re.sub(r"[)\]]+$", "", s); s = re.sub(r"(?<=\d)\.$", "", s)
    m = re.match(r"^(\d+(?:[.,]\d+)?)\s*-\s*(\d.*)$", s)
    if m: s = m.group(2)
    if s and s[0] in ".,":
        i = buyer.find(s)
        while i > 0 and buyer[i - 1].isdigit(): s = buyer[i - 1] + s; i -= 1
    return s.strip() or "NONE"


os.makedirs(OUT, exist_ok=True)
for split in ["val", "test"]:
    src = pd.read_csv(f"{D}/{split}.csv", dtype=str, keep_default_na=False)
    b = pd.read_csv(f"{BGE}/pred_{split}.csv", dtype={"chat_id": str, "span": str}, keep_default_na=False).set_index("chat_id")
    q = pd.read_csv(f"{QWEN}/qwen_pred_{split}.csv", dtype={"chat_id": str, "gen": str}, keep_default_na=False).set_index("chat_id")
    rows, hits = [], []
    for r in src.itertuples():
        buyer = "\n".join((m.get("text") or "") for m in json.loads(r.payload) if not m["side"])
        c = gen(r.payload)
        for s in [b.loc[r.chat_id, "span"].strip(), (q.loc[r.chat_id, "gen"].strip() or "NONE")]:
            for v in [s, fix(s, buyer) if s else ""]:
                if v and v != "NONE" and v in buyer and v not in c: c.append(v)
        rows.append({"chat_id": r.chat_id, "cands": c + ["NONE"]})
        if split == "val" and r.target != "NONE": hits.append(r.target in c)
    with open(f"{OUT}/cands_{split}.jsonl", "w") as f:
        for x in rows: f.write(json.dumps(x, ensure_ascii=False) + "\n")
    n = [len(x["cands"]) for x in rows]
    print(split, "chats", len(rows), "mean cands", round(np.mean(n), 2), ("val recall %.4f" % np.mean(hits)) if hits else "")
