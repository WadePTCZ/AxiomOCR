"""[Phase 22] 學習的 key → value 連結：規則（kv_link）找不到的 key —— 沒有冒號的問句、表格欄頭、值在下一行。
依據：Glean（先產生候選、再用學到的分數指派）、KVPFormer（明確的幾何特徵讓配對跨語言 / 跨版型）。
訓練：XFUND-zh train（149 份表單的官方 question → answer 連結；phase22_results/train_kv_linker.py）
  1. key 文字分類（字元 1–3 gram ＋ 邏輯迴歸）：P(這一段是 key)
  2. 配對分數（梯度提升樹）：相對位置（同列右邊 / 下方）、對齊、重疊、名次、中間隔幾段、大小比、兩段的 key 機率、值的型別
推論：OCR 行 → 片段（「X：Y」切成 key ＋ 值兩段）→ 每個 key（P ≥ tk）的鄰近候選值 → 全域貪婪一對一（分數高的先，≥ tl）
     → 只補規則沒有用到的 key 與值（規則的配對不動）。資料：data/kv_linker.pkl；KV_LEARNED=0 關閉。"""
import os
import pickle
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

_M: Any = None
INLINE = re.compile(r"^(.{1,30}?)\s*[:：]\s*(.+)$")
DATE = re.compile(r"\d{2,4}\s*[-/.年]\s*\d{1,2}|\d{1,2}\s*[月/]\s*\d{1,2}")


def model():
    global _M
    if _M is None:
        p = Path(__file__).parent / "data" / "kv_linker.pkl"
        try:
            _M = pickle.load(open(p, "rb")) if p.exists() and os.environ.get("KV_LEARNED", "1") == "1" else False
        except Exception:                                # noqa: BLE001
            _M = False
        if _M and os.environ.get("KV_LEARNED_TL"):       # 實驗用：覆寫門檻
            _M["tl"] = float(os.environ["KV_LEARNED_TL"])
        if _M and os.environ.get("KV_LEARNED_TK"):
            _M["tk"] = float(os.environ["KV_LEARNED_TK"])
    return _M or None


def nt(t: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", t or ""))


def segments(lines: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """OCR 行 → 片段：「X：Y」切成 key 段（inline=True）＋ 值段；其他整行一段。框依字元比例切。"""
    segs = []
    for ln in lines:
        t, b = (ln.get("text") or "").strip(), ln.get("box")
        if not t or not b:
            continue
        m = INLINE.match(t)
        if m and re.search(r"[A-Za-z一-鿿]", m.group(1)) and len(m.group(2).strip()) > 0:
            k = m.end(1) / max(1, len(t))
            v0 = m.start(2) / max(1, len(t))
            x0, y0, x1, y1 = b
            segs.append({"text": m.group(1) + "：", "box": [x0, y0, x0 + (x1 - x0) * k, y1], "inline": True})
            segs.append({"text": m.group(2), "box": [x0 + (x1 - x0) * v0, y0, x1, y1], "inline_value": True})
        else:
            segs.append({"text": t, "box": list(b)})
    return segs


def text_feats(t: str) -> List[float]:
    s = nt(t)
    n = max(1, len(s))
    return [len(s), sum(c.isdigit() for c in s) / n, float(bool(re.search(r"[:：]$", s))), float(bool(DATE.search(s))),
            float(bool(re.search(r"[?？]", s))), float(bool(re.fullmatch(r"[\d,.$¥￥]+", s))), float(len(s) <= 2)]


def pair_feats(q, a, u, pk_q, pk_a, n_between, rank_r, rank_b, rank_k) -> List[float]:
    qx0, qy0, qx1, qy1 = q["box"]
    ax0, ay0, ax1, ay1 = a["box"]
    hq, ha = max(1.0, qy1 - qy0), max(1.0, ay1 - ay0)
    yov = max(0.0, min(qy1, ay1) - max(qy0, ay0)) / min(hq, ha)
    xov = max(0.0, min(qx1, ax1) - max(qx0, ax0)) / max(1.0, min(qx1 - qx0, ax1 - ax0))
    return [(ax0 - qx1) / u, ((ay0 + ay1) - (qy0 + qy1)) / 2 / u, (ay0 - qy1) / u, (ax0 - qx0) / u, ((ax0 + ax1) - (qx0 + qx1)) / 2 / u,
            yov, xov, ha / hq, (ax1 - ax0) / max(1.0, qx1 - qx0), pk_q, pk_a, n_between, rank_r, rank_b, rank_k,
            float(bool(q.get("inline"))), float(bool(a.get("inline_value")))] + text_feats(a["text"]) + text_feats(q["text"])[:3]


def candidates(segs, u, pk, max_c=12):
    """每個段落 i 的候選值 j：同列右邊（垂直重疊 ≥ 0.4、40 個字高以內）或下方（8 個字高以內、水平重疊或左緣對齊）；最近的 max_c 個。
    回傳 {i: [(j, 特徵向量)]}。"""
    n = len(segs)
    cx = np.array([(s["box"][0] + s["box"][2]) / 2 for s in segs])
    cy = np.array([(s["box"][1] + s["box"][3]) / 2 for s in segs])
    out = {}
    for i in range(n):
        q = segs[i]
        qx0, qy0, qx1, qy1 = q["box"]
        hq = max(1.0, qy1 - qy0)
        cand = []
        for j in range(n):
            if j == i:
                continue
            ax0, ay0, ax1, ay1 = segs[j]["box"]
            yov = max(0.0, min(qy1, ay1) - max(qy0, ay0)) / max(1.0, min(hq, ay1 - ay0))
            xov = max(0.0, min(qx1, ax1) - max(qx0, ax0))
            right = yov >= 0.4 and ax0 >= qx1 - 0.6 * u and (ax0 - qx1) <= 40 * u
            below = ay0 >= qy1 - 0.4 * u and (ay0 - qy1) <= 8 * u and (xov > 0 or abs(ax0 - qx0) <= 4 * u)
            if right or below:
                cand.append((j, right, below, float(np.hypot(cx[j] - cx[i], cy[j] - cy[i]))))
        cand.sort(key=lambda c: c[3])
        cand = cand[:max_c]
        rr = {j: r for r, (j, *_) in enumerate(sorted([c for c in cand if c[1]], key=lambda c: segs[c[0]]["box"][0]))}
        rb = {j: r for r, (j, *_) in enumerate(sorted([c for c in cand if c[2]], key=lambda c: segs[c[0]]["box"][1]))}
        feats = []
        for j, right, below, d in cand:
            x0, y0 = min(q["box"][0], segs[j]["box"][0]), min(q["box"][1], segs[j]["box"][1])
            x1, y1 = max(q["box"][2], segs[j]["box"][2]), max(q["box"][3], segs[j]["box"][3])
            between = sum(1 for k in range(n) if k not in (i, j) and x0 <= cx[k] <= x1 and y0 <= cy[k] <= y1)
            # 值 j 的「競爭 key」：比 i 更近、key 機率 ≥ 0.5 的段落有幾個（左邊或上面）
            rk = sum(1 for k in range(n) if k not in (i, j) and pk[k] >= 0.5 and cx[k] <= cx[j] + u and cy[k] <= cy[j] + u
                     and np.hypot(cx[j] - cx[k], cy[j] - cy[k]) < d)
            feats.append((j, pair_feats(q, segs[j], u, pk[i], pk[j], min(between, 10), rr.get(j, 9), rb.get(j, 9), min(rk, 10))))
        out[i] = feats
    return out


def key_probs(m, segs) -> np.ndarray:
    if not segs:
        return np.zeros(0)
    X = m["vec"].transform([nt(s["text"]) for s in segs])
    return m["lr"].predict_proba(X)[:, 1]


def unit(segs) -> float:
    hs = sorted(s["box"][3] - s["box"][1] for s in segs)
    return float(max(8.0, hs[len(hs) // 2])) if hs else 20.0


def _ov(a, b) -> float:
    if not a or not b:
        return 0.0
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1.0, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])))


def learned_pairs(lines: List[Dict[str, Any]], rule_pairs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """規則配對之外的配對（how = "learned"）。規則已經用到的 key / 值（框重疊 ≥ 0.5）不再用。"""
    m = model()
    if not m:
        return []
    segs = segments(lines)
    if len(segs) < 2:
        return []
    u = unit(segs)
    pk = key_probs(m, segs)
    used_k = [p.get("key_box") for p in rule_pairs if p.get("key_box")]
    used_v = [p.get("value_box") for p in rule_pairs if p.get("value_box")]
    taken = lambda b, used: any(_ov(b, x) >= 0.5 for x in used)   # noqa: E731
    cand = candidates(segs, u, pk)
    rows, meta = [], []
    for i, fs in cand.items():
        if pk[i] < m["tk"] or segs[i].get("inline_value") or taken(segs[i]["box"], used_k):
            continue
        for j, f in fs:
            if segs[j].get("inline") or taken(segs[j]["box"], used_v) or taken(segs[j]["box"], used_k):
                continue
            rows.append(f)
            meta.append((i, j))
    if not rows:
        return []
    sc = m["gbdt"].predict_proba(np.array(rows, dtype=np.float32))[:, 1]
    order = np.argsort(-sc)
    out, uk, uv = [], set(), set()
    for r in order:
        i, j = meta[r]
        if sc[r] < m["tl"] or i in uk or j in uv or j in uk or i in uv:
            continue
        uk.add(i); uv.add(j)
        key = re.sub(r"[\s:：]+$", "", segs[i]["text"]).strip()
        out.append({"key": key, "slot": "other", "value": segs[j]["text"].strip(), "key_box": [round(v) for v in segs[i]["box"]],
                    "value_box": [round(v) for v in segs[j]["box"]], "score": round(float(sc[r]), 3), "how": "learned"})
    return out
