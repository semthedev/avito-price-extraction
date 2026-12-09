"""postfix.py DATA_DIR IN_ANSWER OUT_ANSWER : apply boundary rules to an answer.csv"""
import sys, re, json, csv, pandas as pd
D, inp, out = sys.argv[1:4]
te = pd.read_csv(f"{D}/test.csv", dtype=str, keep_default_na=False).set_index("chat_id")
a = pd.read_csv(inp, dtype=str, keep_default_na=False)
def bt(cid): return "\n".join((m.get("text") or "") for m in json.loads(te.loc[cid, "payload"]) if not m["side"])
def fix(s, cid):
    if s == "NONE": return s
    s = re.sub(r"[)\]]+$", "", s)
    s = re.sub(r"(?<=\d)\.$", "", s)
    m = re.match(r"^(\d+(?:[.,]\d+)?)\s*-\s*(\d.*)$", s)
    if m: s = m.group(2)
    if s and s[0] in ".,":
        t = bt(cid); i = t.find(s)
        while i > 0 and t[i - 1].isdigit(): s = t[i - 1] + s; i -= 1
    return s.strip() or "NONE"
a["new"] = [fix(s, c) for s, c in zip(a.target_price, a.chat_id)]
print("changed", (a.new != a.target_price).sum()); print(a[a.new != a.target_price][["target_price", "new"]].head(8).to_string())
a["target_price"] = a.new; a[["chat_id", "target_price"]].to_csv(out, index=False, quoting=csv.QUOTE_MINIMAL, encoding="utf-8")
c = pd.read_csv(out, dtype=str, keep_default_na=False); assert len(c) == len(te) and (c.target_price != "").all() and set(c.chat_id) == set(te.index)
