import sys; sys.path.insert(0, sys.argv[2])
from common import *
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("BAAI/bge-m3")
tr = load(sys.argv[1] + "/train.csv")
n = ok = 0; lens = []
for p, t in zip(tr.payload, tr.target):
    text, spans = build(p)
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=True)
    lens.append(len(enc["input_ids"]))
    occ = target_occ(text, spans, t)
    if not occ: continue
    n += 1
    offs = enc["offset_mapping"]
    starts = {a for a, b in offs if b > a}; ends = {b for a, b in offs if b > a}
    # xlmr offsets for '▁x' tokens may start at the space; accept start at a or a-1 region
    starts |= {a + 1 for a, b in offs if b > a and text[a:a+1] == " "}
    if any(s in starts and e in ends for s, e in occ): ok += 1
import numpy as np
lens = np.array(lens)
print("aligned", ok, "/", n, round(ok / n, 4))
print("token len pct50/90/99/max", np.percentile(lens, [50, 90, 99]).round(), lens.max(), " >512:", (lens > 512).mean().round(4), " >1024:", (lens > 1024).mean().round(4))
