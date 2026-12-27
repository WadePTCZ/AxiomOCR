"""Phase 33（217）：標籤字典 → 每個 token 的提示旗標，直接給模型看（之前字典只有事後規則 post33 用到）。
為什麼：驗證頁 56–76% 的標籤在字典裡，但模型沒看過的標籤常常被當成一般文字；探測（gazprobe）：加上旗標，逐段角色的錯 14.15% → 13.41%。
旗標（0 = 不在字典裡）：字典標籤的位置分四種，各分第一個 token / 後面的 token → 1–8；標籤後面的第一個 token（可能是值的開頭）= 9
  1,2 整行就是標籤　3,4 後面是冒號　5,6 在行首、後面還有字　7,8 在行的中間
訓練時字典不能「剛好每個標籤都有」：
  我們自己標的文件 → 只有這一份用過的標籤先拿掉（留一）；換標籤的文件（標籤就是從字典抽的）與照片池的弱標籤 → 每份隨機拿掉 0–70% 的標籤
python -I gaz33.py build      掃一次訓練答案，存「只有一份文件用過的標籤」→ D:/p33/tw/gaz_loo.json
python -I gaz33.py show <pages.jsonl> [文件開頭]      印出旗標、統計答案標籤有多少在字典裡"""
import json
import random
import re
import sys
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "webapp"))
from metric33 import nk                                   # noqa: E402
LOO, N, MAXC = Path("D:/p33/tw/gaz_loo.json"), 10, 48


@lru_cache(None)
def norm(c):
    return nk(c).lower()


@lru_cache(None)
def words():
    """→ (標籤, 所有標籤的開頭, {標籤: 唯一用過它的文件})；不分大小寫"""
    from post33 import labels
    L = {k.lower() for k in labels()}
    return L, {k[:i] for k in L for i in range(1, len(k) + 1)}, json.loads(LOO.read_text(encoding="utf-8")) if LOO.exists() else {}


def hidden(r):
    """訓練文件：這一份不能看到的標籤"""
    own = {nk("".join(r["lines"][s[0]]["text"][s[1]:s[2]] for s in r["spans"] if s[5] == e and s[3] == 2)).lower() for e in {s[5] for s in r["spans"] if s[3] == 2}}
    if "~w" in str(r["id"]) or r["ds"] == "pl":            # 弱標籤的標籤多半本來就在字典裡 → 也隨機拿掉
        g = random.Random(str(r["id"])); u = g.uniform(0, .7); return {k for k in sorted(own) if g.random() < u}
    one = words()[2]; return {k for k in own if one.get(k) == r["doc"]}


def spans(t, drop=()):
    """一行裡的字典標籤 → [(起, 迄)]：由左到右、最長的優先、不重疊，起迄都在詞界"""
    from post33 import edge
    L, P, _ = words(); out, p = [], 0
    while p < len(t):
        best, s = None, ""
        if norm(t[p]) and (p == 0 or edge(t, p)):
            for i in range(p, min(len(t), p + MAXC)):
                s += norm(t[i])
                if s not in P:
                    break
                if s in L and s not in drop and (i + 1 == len(t) or edge(t, i + 1)):
                    best = i + 1
        if best:
            out.append((p, best)); p = best
        else:
            p += 1
    return out


def codes(r, e, train=False):
    """→ 完整序列（encode_page 的 fids）每個位置的旗標"""
    import torch
    drop, S, c = hidden(r) if train else (), {}, [0] * len(e["fids"]); done = set()
    for q, (li, a, b) in enumerate(zip(e["tl"], e["ta"], e["tb"])):
        t = r["lines"][li]["text"]
        if li not in S:
            S[li] = []
            for x, y in spans(t, drop):
                rest = t[y:].lstrip(); S[li].append((x, y, 0 if not t[:x].strip() and not rest.strip(" :：") else 1 if rest[:1] in (":", "：") else 2 if not t[:x].strip() else 3))
        for x, y, k in S[li]:
            if a < y and b > x:
                c[e["keep"][q]] = 1 + 2 * k + ((li, x) in done); done.add((li, x)); break
            if a >= y and (li, y, "v") not in done and re.search(r"[^\s:：]", t[a:b]) and not re.search(r"[^\s:：]", t[y:a]):
                done.add((li, y, "v")); c[e["keep"][q]] = 9                         # 後面緊接著另一個標籤時會被蓋成那個標籤的旗標
    return torch.tensor(c)


def build():
    from collections import defaultdict
    import lex33
    import types33
    from post33 import KEY
    from vlm33 import answers
    val = {json.loads(l)["doc"] for l in open("D:/p33/tw/intl_val.jsonl", encoding="utf-8")}; own, df = defaultdict(set), defaultdict(set)
    for i, p in answers().items():
        if not i.startswith("b3_") and i not in val:
            for k, _ in p:
                own[nk(k).lower()].add(i)
    for f in ("D:/p33/aligned/train.jsonl", "D:/p33/extra/kvp10k/aligned/train.jsonl", "D:/p33/extra/sibr/aligned/train.jsonl"):
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            for s in r["spans"]:
                if s[3] == KEY:
                    df[nk(r["lines"][s[0]]["text"][s[1]:s[2]]).lower()].add(str(r["doc"])[:20])
    gen = {nk(w).lower() for ws in (*lex33.words(), types33.words(more=True)) for w in ws}
    one = {k: next(iter(d)) for k, d in own.items() if len(d) == 1 and k not in gen and len(df.get(k, ())) < 5}
    LOO.write_text(json.dumps(one, ensure_ascii=False), encoding="utf-8"); print("自己標的標籤", len(own), "種，只有一份用過、別處也沒有的", len(one))


if __name__ == "__main__":
    a, sys.argv = sys.argv[1:], sys.argv[:1]; sys.stdout.reconfigure(encoding="utf-8")
    if a[0] == "build":
        build()
    else:
        from collections import Counter
        n = Counter()
        for l in open(a[1], encoding="utf-8"):
            r = json.loads(l); L, tr = words()[0], r["split"] == "train"; drop = hidden(r) if tr else ()
            for e in {s[5] for s in r["spans"] if s[3] == 2}:
                k = nk("".join(r["lines"][s[0]]["text"][s[1]:s[2]] for s in r["spans"] if s[5] == e and s[3] == 2)).lower(); n["答案的標籤"] += 1; n["在字典裡"] += k in L and k not in drop
            if len(a) > 2 and r["doc"].startswith(a[2]):
                for x in r["lines"]:
                    print(x["text"], "｜", [x["text"][p:q] for p, q in spans(x["text"], drop)])
        print(dict(n))
