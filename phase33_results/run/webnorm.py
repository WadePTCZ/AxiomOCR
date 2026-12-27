"""老師看的版本：1 234,56 → 1.234,56、1 234.56 → 1,234.56（字數不變 → 段落位置可以直接套回原文）"""
import sys, json, re
sys.stdout.reconfigure(encoding="utf-8")
sp = re.compile(r"(?<![\d.,])(\d{1,3}(?: \d{3})+)([.,])(\d{2})(?!\d)"); n = p = 0
f = lambda m: m[1].replace(" ", "," if m[2] == "." else ".") + m[2] + m[3]
for i in range(4):
    a = f"D:/p33/x/webpl/p_0{i}"
    with open(a + ".norm.jsonl", "w", encoding="utf-8") as o:
        for l in open(a + ".jsonl", encoding="utf-8"):
            r = json.loads(l); c = 0
            for q in r["lines"]:
                t = sp.sub(f, q["text"]); assert len(t) == len(q["text"]); c += t != q["text"]; q["text"] = t
            n += c; p += c > 0; o.write(json.dumps(r, ensure_ascii=False) + "\n")
print("改了", n, "行", p, "頁")
