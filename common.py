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
