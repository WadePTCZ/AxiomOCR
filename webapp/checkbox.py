"""[Phase 21] 勾選框（零 VLM，純幾何）→ 「群組標籤 → 勾選的選項」。
1) 墨水：先縮到字高約 16 px（大圖才縮），比局部背景（灰階閉運算）暗 > 25 灰階的像素（淡灰色的印刷方框也抓得到）。
2) 方框候選：四條邊（厚 ≈ 12% 邊長）各 ≥ 60% 是墨水、邊的內側一條 ≤ 50%（細線框）、框外上下各一條 ≤ 50%（獨立的框），邊長 0.45–1.0 個字高（印好的勾選框比字小；更大的是表格格子 / 章框）。
3) 成組：空框（內部「筆畫墨水」≤ 8%；筆畫墨水用較嚴的門檻：暗 > 40，照片陰影處的紙也會暗 20 左右）沿同一列（|dy| ≤ 0.4 邊長、相鄰 1.5–12 邊長）
   或同一欄（|dx| ≤ 0.4 邊長、相鄰 1.2–3 邊長）串成組，大小在組內空框中位數的 0.75–1.33 倍；一組至少 2 個空框（選項一定成組；單獨像「口」的字不算）。
4) 勾了沒（只在組內判斷）：
   ① 框內墨水比同組中位數多 ≥ 10%，而且有「手畫」的證據：框內墨水與框線的色度不同（Lab 的 a、b 距離 ≥ 12；只比色度，黑字與淡灰框的深淺差不算），
      或框內的筆畫連到框上緣以上 ≥ 0.4 邊長、而且那一段不在任何 OCR 文字行的框裡（勾往右上拉出框外）—— 沒有證據的是有外框的字（園、國），不算方框；
   ② 框看起來是空的，但框的左側 / 上方 / 框上有「筆的顏色」的墨水（與印刷框線的色度距離 ≥ 12、佔該區 ≥ 6%）：勾畫在框的左邊（高鐵證明單）。
5) 選項文字：方框右邊、同一列、到下一個方框的中心（沒有就 8 個字高）為止、框後第一個 OCR 行的文字（一行裡有好幾個選項時依字寬比例切），
   正下方緊鄰、在選項範圍內的英文 / 代碼行（雙語：「板橋 / BAQ」）併成「板橋 BAQ」；選項要有文字（≥ 1 個中文字或 ≥ 2 個英文字母）。
6) 群組標籤由 schema.kv_pairs 用 kv_link 的 key 決定（assign）：組的第一個框左邊同一帶、或正上方（間隔 ≤ 1.5 個框高）最近的 key，
   而且要是選項型的欄位（起程站、票種、付款方式、…別 / …種 / …類 / …方式）。
開關 CHECKBOX=0。"""
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

EMPTY, EXCESS, DE, PEN_FRAC = 0.08, 0.10, 12.0, 0.06


def enabled() -> bool:
    return os.environ.get("CHECKBOX", "1") == "1"


def _cw(ch: str) -> float:
    """字寬（相對於中文字）：英數 ≈ 0.55、空白 ≈ 0.35。"""
    if ch.isspace():
        return 0.35
    return 1.0 if ord(ch) > 0x2E80 else 0.55


def _slice(line: Dict[str, Any], x0: float, x1: float) -> str:
    """一行 OCR 文字裡，字的中心落在 [x0, x1] 的那一段（依字寬比例估計每個字的位置）。"""
    t, b = line["text"], line["box"]
    ws = [_cw(c) for c in t]
    scale = (b[2] - b[0]) / (sum(ws) or 1.0)
    out, acc = [], 0.0
    for c, w in zip(t, ws):
        cx = b[0] + (acc + w / 2) * scale
        acc += w
        if x0 <= cx <= x1:
            out.append(c)
    return "".join(out).strip()


def _yov(a, b) -> float:
    return max(0, min(a[3], b[3]) - max(a[1], b[1])) / max(1, min(a[3] - a[1], b[3] - b[1]))


def _ink_map(img: np.ndarray, th: float):
    """→ (框線用的墨水 M（暗 > 25）, 筆畫用的墨水 K（暗 > 40；照片陰影處的紙也會暗 20 左右，框內「空不空」要用嚴一點的門檻）,
    Lab 影像, 縮放倍率 f)。"""
    import cv2
    bgr = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    f = min(1.0, 16.0 / th)
    if f < 1.0:
        bgr = cv2.resize(bgr, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    k = int(2 * th * f) | 1
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    D = cv2.subtract(bg, gray)
    return (D > 25).astype(np.int32), (D > 40).astype(np.int32), cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32), f


def find_frames(M: np.ndarray, th: float) -> List[List[int]]:
    """方框候選（M 的座標）；重疊的留分數高的。"""
    I = np.pad(M, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    H, W = M.shape
    def S(y0, x0, y1, x1):
        y0, y1 = np.clip(y0, 0, H), np.clip(y1, 0, H)
        x0, x1 = np.clip(x0, 0, W), np.clip(x1, 0, W)
        return (I[y1, x1] - I[y0, x1] - I[y1, x0] + I[y0, x0]) / np.maximum(1, (y1 - y0) * (x1 - x0))
    cands = []
    for s in range(max(6, round(0.45 * th)), round(1.0 * th) + 1):
        r = max(1, round(0.12 * s))
        if s - 4 * r < 2 or H <= s or W <= s:
            continue
        h, w = H - s, W - s
        # 上邊：每個左上角 (y, x)（y < h、x < w）一次算完（積分影像平移切片，不用索引陣列）；大部分位置在這裡就淘汰，其餘條件只算留下來的
        top = (I[r:r + h, s:s + w] - I[0:h, s:s + w] - I[r:r + h, 0:w] + I[0:h, 0:w]) / (r * s)
        ys, xs = np.nonzero(top >= 0.6)
        B = np.minimum(np.minimum(top[ys, xs], S(ys + s - r, xs, ys + s, xs + s)),
                       np.minimum(S(ys, xs, ys + s, xs + r), S(ys, xs + s - r, ys + s, xs + s)))
        keep_ = B >= 0.6
        ys, xs, B = ys[keep_], xs[keep_], B[keep_]
        inner = (S(ys + r, xs + r, ys + 2 * r, xs + s - r) + S(ys + s - 2 * r, xs + r, ys + s - r, xs + s - r) +
                 S(ys + r, xs + r, ys + s - r, xs + 2 * r) + S(ys + r, xs + s - 2 * r, ys + s - r, xs + s - r)) / 4
        ok = (inner <= 0.5) & (S(ys - 2 * r, xs, ys - r, xs + s) <= 0.5) & (S(ys + s + r, xs, ys + s + 2 * r, xs + s) <= 0.5)
        cands += [(float(b), int(x), int(y), s) for b, x, y in zip(B[ok], xs[ok], ys[ok])]
    cands.sort(key=lambda c: (-c[0], -c[3]))
    keep: List[List[int]] = []
    grid: Dict[Tuple[int, int], List[List[int]]] = {}
    for _, x, y, s in cands:
        b = [x, y, x + s, y + s]
        near = [o for gx in range(x // 16 - 2, x // 16 + 3) for gy in range(y // 16 - 2, y // 16 + 3) for o in grid.get((gx, gy), ())]
        if any(max(0, min(b[2], o[2]) - max(b[0], o[0])) * max(0, min(b[3], o[3]) - max(b[1], o[1])) >= 0.3 * min(s, o[2] - o[0]) ** 2
               for o in near):
            continue
        keep.append(b)
        grid.setdefault((x // 16, y // 16), []).append(b)
    return keep


def _inner(M, b) -> float:
    s = b[2] - b[0]
    m = max(1, round(0.22 * s))
    a = M[b[1] + m:b[3] - m, b[0] + m:b[2] - m]
    return float(a.mean()) if a.size else 0.0


def _frame_lab(M, lab, b) -> Optional[np.ndarray]:
    s = b[2] - b[0]
    r = max(1, round(0.12 * s))
    msk = np.zeros(M.shape, bool)
    msk[b[1]:b[3], b[0]:b[2]] = True
    msk[b[1] + r:b[3] - r, b[0] + r:b[2] - r] = False
    msk &= M > 0
    return lab[msk].mean(0) if msk.sum() >= 3 else None


def _hand_inside(M, lab, b, frame_lab, text_mask) -> bool:
    """框內的墨水是手畫的：色度（Lab 的 a、b）與印刷框線不同（筆的顏色；只比色度，黑字與淡灰框的深淺差不算），
    或連到框上緣以上 ≥ 0.4 邊長、而且那一段不在任何 OCR 文字行的框裡（字的上半部在自己的行框裡；勾往右上拉到空白處）。"""
    import cv2
    x0, y0, x1, y1 = b
    s = x1 - x0
    m = max(1, round(0.22 * s))
    H, W = M.shape
    ii = np.zeros(M.shape, bool)
    ii[y0 + m:y1 - m, x0 + m:x1 - m] = True
    ii &= M > 0
    if frame_lab is not None and ii.sum() >= 3 and float(np.linalg.norm(lab[ii][:, 1:].mean(0) - frame_lab[1:])) >= DE:
        return True
    wx0, wy0, wx1, wy1 = max(0, x0 - s), max(0, y0 - 2 * s), min(W, x1 + 2 * s), min(H, y1 + s // 2)
    _, lbl = cv2.connectedComponents(M[wy0:wy1, wx0:wx1].astype(np.uint8), connectivity=8)
    ids = set(np.unique(lbl[ii[wy0:wy1, wx0:wx1]])) - {0}
    lim = y0 - wy0 - 0.4 * s
    free = ~text_mask[wy0:wy1, wx0:wx1]
    return any(np.any((lbl == i) & free & (np.arange(wy1 - wy0)[:, None] <= lim)) for i in ids)


def _pen_near(M, lab, b, frame_lab) -> float:
    """框的左側（半個邊長）、上方（0.4 邊長）與框上，色度與印刷框線不同的墨水比例（勾畫在框左邊 / 壓在框上）。"""
    if frame_lab is None:
        return 0.0
    x0, y0, x1, y1 = b
    s = x1 - x0
    H, W = M.shape
    wx0, wy0, wx1, wy1 = max(0, x0 - s // 2), max(0, y0 - round(0.4 * s)), min(W, x1), min(H, y1)
    win = M[wy0:wy1, wx0:wx1] > 0
    if not win.any():
        return 0.0
    d = np.linalg.norm(lab[wy0:wy1, wx0:wx1, 1:] - frame_lab[1:], axis=2)
    return float((win & (d >= DE)).sum() / win.size)


def _groups(boxes, empty, th):
    """空框沿列 / 欄串成組（union-find），非空的候選框只能掛在有空框的組上。"""
    n = len(boxes)
    par = list(range(n))
    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    def link(i, j):
        a, b = boxes[i], boxes[j]
        si, sj = a[2] - a[0], b[2] - b[0]
        if not (0.75 <= sj / si <= 1.33):
            return False
        s = (si + sj) / 2
        dx, dy = abs((a[0] + a[2]) - (b[0] + b[2])) / 2, abs((a[1] + a[3]) - (b[1] + b[3])) / 2
        return (dy <= 0.4 * s and 1.5 * s <= dx <= 12 * s) or (dx <= 0.4 * s and 1.2 * s <= dy <= 3 * s)
    for i in range(n):
        for j in range(i + 1, n):
            if (empty[i] or empty[j]) and link(i, j):
                par[find(i)] = find(j)
    g: Dict[int, List[int]] = {}
    for i in range(n):
        g.setdefault(find(i), []).append(i)
    return [m for m in g.values() if sum(empty[i] for i in m) >= 2]


def detect(img: np.ndarray, lines: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """→ [{"group", "box", "checked", "label", "label_box", "how"}]（原圖座標；沒有成組的方框 → 空清單）。lines：E1 行 {"box","text"}。"""
    if not enabled():
        return []
    hs = [ln["box"][3] - ln["box"][1] for ln in lines if ln.get("box") and ln["box"][2] - ln["box"][0] >= ln["box"][3] - ln["box"][1]]
    if not hs:
        return []
    th = float(np.median(hs))
    M, K, lab, f = _ink_map(img, th)
    text_mask = np.zeros(M.shape, bool)
    for ln in lines:
        if ln.get("box"):
            x0, y0, x1, y1 = (round(v * f) for v in ln["box"])
            text_mask[max(0, y0):y1, max(0, x0):x1] = True
    frames = find_frames(M, th * f)
    ink = [_inner(K, b) for b in frames]
    empty = [v <= EMPTY for v in ink]
    out = []
    for gi, mem in enumerate(_groups(frames, empty, th * f)):
        e = [i for i in mem if empty[i]]
        s_med = float(np.median([frames[i][2] - frames[i][0] for i in e]))
        base = float(np.median([ink[i] for i in e]))
        flab = np.median(np.array([v for v in (_frame_lab(M, lab, frames[i]) for i in e) if v is not None] or [np.zeros(3)]), axis=0)
        flab = flab if np.any(flab) else None
        rows = []
        for i in mem:
            b = frames[i]
            if not (0.75 <= (b[2] - b[0]) / s_med <= 1.33):
                continue
            how = None
            if not empty[i]:
                if ink[i] - base < EXCESS or not _hand_inside(K, lab, b, flab, text_mask):
                    continue                             # 框裡有筆畫、沒有手畫的證據 → 有外框的字，不是方框
                how = "inside"
            elif _pen_near(K, lab, b, flab) >= PEN_FRAC:
                how = "pen_near"
            rows.append((b, how))
        ob = [[round(v / f) for v in b] for b, _ in rows]
        lab_ = [_label(ob[k], ob, lines, th) for k in range(len(rows))]
        # 選項要有文字標籤（≥ 1 個中文字或 ≥ 2 個英文字母）：後面接數字的是金額 / 數字格（三聯式的手寫金額），不是選項
        keep = [k for k in range(len(rows)) if len(re.findall(r"[一-鿿]", lab_[k]["label"])) >= 1 or
                len(re.findall(r"[A-Za-z]", lab_[k]["label"])) >= 2]
        if sum(rows[k][1] is None for k in keep) < 2:
            continue
        for k in keep:
            out.append({"group": gi, "box": ob[k], "checked": rows[k][1] is not None, "how": rows[k][1], **lab_[k]})
    return out


def _label(b, boxes, lines, th) -> Dict[str, Any]:
    s = b[2] - b[0]
    nxt = [(o[0] + o[2]) / 2 for o in boxes if o is not b and o[0] > b[2] and abs((o[1] + o[3]) - (b[1] + b[3])) / 2 <= 0.5 * s]
    x0, x1 = b[2] - 0.2 * s, min(nxt) if nxt else b[2] + 8 * th      # 到下一個框的中心（OCR 行框有外擴，會蓋到下一個框的左緣）
    row = [ln for ln in lines if _yov(ln["box"], b) >= 0.5 and ln["box"][2] > x0 and ln["box"][0] < x1]
    parts = [(ln, _slice(ln, x0, x1)) for ln in sorted(row, key=lambda l: l["box"][0])]
    parts = [(ln, t.lstrip("□口 ").strip()) for ln, t in parts]
    parts = [(ln, t) for ln, t in parts if t][:1]        # 只取框後的第一個 OCR 行（下一個框沒偵測到時，不會吃進下一個選項）
    if not parts:
        return {"label": "", "label_box": None}
    label = parts[0][1]
    ln0 = parts[0][0]
    lb = [max(ln0["box"][0], round(x0)), ln0["box"][1], min(ln0["box"][2], round(x1)), ln0["box"][3]]
    x1 = lb[2] + 0.2 * s
    for ln in lines:                                     # 雙語：正下方緊鄰的英文 / 代碼（「板橋」下面的「BAQ」）
        if -0.3 * th <= ln["box"][1] - lb[3] <= 0.7 * th and x0 <= (ln["box"][0] + ln["box"][2]) / 2 <= x1:
            t = _slice(ln, x0, x1)
            if t and re.fullmatch(r"[A-Za-z0-9 .'/()-]+", t):
                label += " " + t.strip()
                lb = [min(lb[0], ln["box"][0]), lb[1], max(lb[2], ln["box"][2]), max(lb[3], ln["box"][3])]
                break
    return {"label": label, "label_box": lb}


_CHOICE_SLOTS = ("from", "to", "ticket_type", "payment_method", "tax_type")
_CHOICE_ZH = re.compile(r"(?:別|種|類|方式|站|是否|狀態)$")
_CHOICE_EN = re.compile(r"\b(?:type|method|class|category|station|mode)\b", re.I)


def is_choice_key(k: Dict[str, Any]) -> bool:
    """群組標籤要是「選項型」的欄位（起程站、票種、付款方式、課稅別、…別 / …種 / …類 / …方式）：
    章框、表格格子被當成勾選框時，不會蓋掉地址、統編這類一般欄位。"""
    if k.get("slot") in _CHOICE_SLOTS:
        return True
    zh = "".join(re.findall(r"[一-鿿]", k["key"]))
    return bool(_CHOICE_ZH.search(zh)) if zh else bool(_CHOICE_EN.search(k["key"]))


def assign(cbs: List[Dict[str, Any]], keys: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """每一組勾選框 → 群組標籤（kv_link 的 key：{"key","key_box","slot"}）→ [{"key","key_box","value","value_box","group"}]，只回有勾的組。
    標籤：組的第一個框（最左 / 最上）左邊同一帶（框的中心在 key 上下 1 個框高內）的 key，或正上方（間隔 ≤ 1.5 個框高）、
    左緣不超過第一個框右邊 1 個框寬的 key，取最近的；最近的 key 不是選項型（is_choice_key）→ 這組不接（保守：寧可不填）。"""
    out = []
    for g in sorted({c["group"] for c in cbs}):
        mem = [c for c in cbs if c["group"] == g]
        chk = [c for c in mem if c["checked"] and c["label"]]
        if not chk:
            continue
        first = min(mem, key=lambda c: (c["box"][0] + c["box"][1]))
        b = first["box"]
        s = b[2] - b[0]
        cy = (b[1] + b[3]) / 2
        cand = []
        for k in keys:
            kb = k["key_box"]
            if kb[2] <= b[0] + 0.5 * s and kb[1] - s <= cy <= kb[3] + s:
                cand.append((b[0] - kb[2], k))
            elif 0 <= b[1] - kb[3] + 0.5 * s <= 2.0 * s and kb[0] <= b[2] + s:
                cand.append((b[1] - kb[3] + abs(kb[0] - b[0]), k))
        if not cand:
            continue
        k = min(cand, key=lambda t: t[0])[1]
        if not is_choice_key(k):
            continue
        vb = [min(c["label_box"][0] for c in chk), min(c["label_box"][1] for c in chk),
              max(c["label_box"][2] for c in chk), max(c["label_box"][3] for c in chk)]
        out.append({"key": k["key"], "key_box": k["key_box"], "value": "、".join(c["label"] for c in chk), "value_box": vb, "group": g})
    return out
