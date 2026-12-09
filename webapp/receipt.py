"""收銀機發票 / 收據的算術約束（E4 的明細表求解器管不到：這類單據沒有格線表格，金額是一行一行的文字）。
角色（依同一橫帶的文字）：(單價)*數量、小計、合計 / 總計、現金、收錢 / 實收、找零。
約束：Σ 單價 × 數量 = 每一個小計 = 合計 = 現金；找零 = 收錢 − 現金。
候選 = 欄位 rec 的 N-best（成本 = −Δlogp）；收錢 / 找零可以推導（成本 DERIVE）；有任何一條約束不成立就不改。
例（n04 收銀機發票）：熱感紙的 0 有斜線，「$40」讀成「$48」、「($20)*2」讀成「($28)*2」，第二候選才對
→ 20×2 = 40 = 小計 = 現金、找 960 → 選第二候選；「收錢 $1000」讀成「81588」→ 由 40 + 960 推導。"""
import itertools
import re
from typing import Any, Dict, List

QP = re.compile(r"\(\s*\$?\s*(\d{1,6})\s*\)\s*[*xX×]\s*(\d{1,4})")
MONEY = re.compile(r"\$\s*(\d[\d,]{0,8})")
NUM = re.compile(r"(?<![\d.])(\d[\d,]{0,8})(?![\d.])")
ROLES = [("subtotal", re.compile(r"小\s*計")), ("total", re.compile(r"[合總]\s*計")), ("cash", re.compile(r"現\s*金")),
         ("received", re.compile(r"收\s*[錢現款]|實\s*收")), ("change", re.compile(r"找\s*[零錢]?"))]
DERIVE = 4.0
MAX_CHANGE = 2000                                  # 新台幣最大面額 2000 元：付現的找零一定小於它
BANKNOTE = 1.0                                     # 收錢是 100 的倍數（整張鈔票）的先驗獎勵


def _nbest(f, fallback):
    nb = f["tracks"][0]["nbest"] if f.get("tracks") else []
    return nb or [(fallback or "", 0.0)]


def _bands(fields):
    hs = sorted(f["roi"][3] - f["roi"][1] for f in fields) or [20]
    tol = 0.5 * hs[len(hs) // 2]
    order = sorted(range(len(fields)), key=lambda i: (fields[i]["roi"][1] + fields[i]["roi"][3]) / 2)
    bands, last = [], None
    for i in order:
        yc = (fields[i]["roi"][1] + fields[i]["roi"][3]) / 2
        if last is None or yc - last > tol:
            bands.append([])
        bands[-1].append(i); last = yc
    return [sorted(b, key=lambda i: fields[i]["roi"][0]) for b in bands]


def solve_receipt(fields: List[Dict[str, Any]], value_of) -> Dict[int, Dict[str, Any]]:
    """fields：一般文字欄位（含 tracks、roi）；value_of(f) = 目前顯示值。
    回傳 {欄位索引: {"value", "derived", "changed"}}；不像收據、或找不到一致的解 → 空。"""
    items = []
    for i, f in enumerate(fields):
        if QP.search(value_of(f) or ""):
            c = []
            for txt, dlp in _nbest(f, value_of(f)):
                m = QP.search(txt or "")
                if m and (int(m.group(1)), int(m.group(2))) not in [x[0] for x in c]:
                    c.append(((int(m.group(1)), int(m.group(2))), -dlp))
            items.append({"i": i, "c": c[:4]})
    if not items:
        return {}
    slots = []                                     # [{"role", "i", "c": [(值, 成本)], "label_end"}]
    for band in _bands(fields):
        for role, rx in ROLES:
            lab = next((k for k, i in enumerate(band) if rx.search(value_of(fields[i]) or "")), None)
            if lab is None:
                continue
            for i in band[lab:]:                   # 值：標籤同一欄位的後半段，或右邊的欄位
                v = value_of(fields[i]) or ""
                m = rx.search(v) if i == band[lab] else None
                if not (MONEY.search(v[m.end():] if m else v) or NUM.search(v[m.end():] if m else v)):
                    continue
                c, seen = [], set()
                for txt, dlp in _nbest(fields[i], v):
                    mm = rx.search(txt or "") if i == band[lab] else None
                    rest = (txt or "")[mm.end():] if mm else (txt or "")
                    n = MONEY.search(rest) or NUM.search(rest)
                    if n:
                        x = int(n.group(1).replace(",", ""))
                        if x not in seen:
                            seen.add(x); c.append((x, -dlp))
                slots.append({"role": role, "i": i, "c": c[:4], "label_end": m.end() if m else 0})
                break
    if not any(s["role"] in ("subtotal", "total", "cash") for s in slots):
        return {}
    best = None
    for qp in itertools.product(*[it["c"] for it in items]):
        amount = sum(p * q for (p, q), _ in qp)
        cost0 = sum(c for _, c in qp)
        choices = []
        for s in slots:
            if s["role"] in ("subtotal", "total", "cash"):
                ok = [(v, c) for v, c in s["c"] if v == amount]
                if not ok:
                    break                          # 這組單價 × 數量和小計 / 現金對不起來
                choices.append(ok[:1])
            else:
                choices.append(s["c"] + [(None, DERIVE)])
        else:
            for combo in itertools.product(*choices):
                val = {k: v for k, (v, _) in enumerate(combo)}
                cost = cost0 + sum(c for _, c in combo)
                R = next((k for k, s in enumerate(slots) if s["role"] == "received"), None)
                X = next((k for k, s in enumerate(slots) if s["role"] == "change"), None)
                C = next((k for k, s in enumerate(slots) if s["role"] == "cash"), None)
                if R is not None and X is not None and C is not None:
                    if val[R] is None and val[X] is not None:
                        val[R] = val[C] + val[X]
                    elif val[X] is None and val[R] is not None:
                        val[X] = val[R] - val[C]
                    elif val[R] is None or val[X] is None or val[R] - val[C] != val[X]:
                        continue
                    if not 0 <= val[X] < MAX_CHANGE:       # 找零不會超過最大面額的鈔票（收錢讀成 81588 → 找 81548 不合理）
                        continue
                    if val[R] % 100 == 0:                  # 付現通常是整張鈔票：收錢 1000（找 960）比 1008（找 968）合理
                        cost -= BANKNOTE
                elif any(v is None for v in val.values()):
                    continue
                if best is None or cost < best[0]:
                    best = (cost, qp, val, {k for k, (v, _) in enumerate(combo) if v is None})
    if best is None:
        return {}
    _, qp, val, der = best
    out = {}
    for it, ((p, q), _) in zip(items, qp):
        old = value_of(fields[it["i"]]) or ""
        m = QP.search(old)
        new = old[:m.start(1)] + str(p) + old[m.end(1):m.start(2)] + str(q) + old[m.end(2):]
        out[it["i"]] = {"value": new, "derived": False, "changed": new != old}
    for k, s in enumerate(slots):
        old = value_of(fields[s["i"]]) or ""
        head, rest = old[:s["label_end"]], old[s["label_end"]:]
        if k in der:
            new = (head.rstrip() + " " if head.strip() else "") + f"${val[k]}"
        else:
            m = MONEY.search(rest) or NUM.search(rest)
            new = head + rest[:m.start(1)] + str(val[k]) + rest[m.end(1):]
        out[s["i"]] = {"value": new, "derived": k in der, "changed": new != old}
    return out
