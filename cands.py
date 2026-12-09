"""Price-like candidate spans from buyer messages (for Qwen scoring / stacker)."""
import re, json
NUM = r"\d+(?:[  ]\d{3})*(?:[.,]\d+)*"
UNIT = (r"(?:тыс(?:яч[аиу]?|\.)?|т\.?\s?р\.?|тр|тыщ|тыч|мил|рэ|т|к|кк|косар[ьяей]*|млн|миллион(?:а|ов)?|лям(?:а|ов)?|"
        r"руб(?:лей|ля|ль|\.)?|р\.?|₽|\$|долл(?:аров)?|евро)")
PAT = re.compile(rf"(?<![\d.,]){NUM}(?:\s?{UNIT}(?![а-яё\w]))?(?:\s?{UNIT}(?![а-яё\w]))?", re.I)
WORDS = re.compile(r"(?i)\b(?:миллион|милион|лям|лимон|полтинник|сотк[уа]|тысяч[уа]|полтора(?:\s\w+)?)\b")

def buyer_msgs(payload):
    return [(m.get("text") or "") for m in json.loads(payload) if not m["side"]]

def gen(payload, cap=24):
    out = []
    for t in buyer_msgs(payload):
        for m in PAT.finditer(t):
            s = m.group(0).strip()
            core = re.match(NUM, s).group(0)
            for v in {s, core, s.rstrip(".")}:
                v = v.strip()
                if v and v not in out: out.append(v)
        for m in WORDS.finditer(t):
            if m.group(0) not in out: out.append(m.group(0))
    return out[-cap:] if len(out) > cap else out
