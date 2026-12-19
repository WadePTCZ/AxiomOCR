"""[Phase 21] key 本身讀錯的容錯（零 VLM、不需要訓練）：讓辨識模型自己的 CTC 機率決定「這是不是詞庫裡的 key」。

台灣 15 張剩下的配對錯誤裡，有一類是 key 本身讀錯（「單價」→「早價」、「金額」→「全額」、「統一編號」→「統一編就」），
詞庫的正規式找不到，這組 key → value 就整個不見（或 key 的字是錯的）。
探測（phase21_results/probe_alts.py）：讀錯的位置上，正確的字常常就在辨識模型的候選裡
（早 0.42 / 單 0.13、全 0.52 / 金 0.47、就 0.83 / 號 0.12）；讀錯得離譜的不在（地 0.985、總 不在前 5 名）。
做法（只動「詞庫找不到 key」的短中文）：
  1. runner（有影像與引擎）：一行開頭的 1–8 個中文字、詞庫不認得、而且是 1–2 字（拉開的 key 的一部分）或有候選 key 的 →
     裁切重新辨識（rec_only），每個輸出字在它機率最高的那一格記下前 8 名（簡繁合併）→ line["alts"]。
  2. kv_link（只用文字 ＋ 框）：候選 key c = 標準寫法裡與讀到的字串 r 同長度、至少一半的字位置相同的（替換而已，不補字）；
       LLR(c) = Σ_{i: cᵢ ≠ rᵢ} ln( pᵢ(cᵢ) / pᵢ(rᵢ) )，pᵢ(x) = 第 i 個字的候選裡 x 的機率（不在候選 → 0 → 不接受）
     接受條件：LLR(c) ≥ −τ，τ = ln 10（詞庫的 key 至少要有讀到的字串 1/10 的機率）；
     兩個不同欄位的候選都通過時，最好的要比第二名多 ln 2，否則不猜。
  3. 拉開的 key（「品　名」「總　　計」）被拆成單字框：合起來時用兩個框的候選一起驗證；
     兩個單字框中間沒有別的框時，距離放寬到 14 個字高（原本 6）。
顯示：key 用標準寫法，讀到的原字放在 key_raw。KEY_FUZZY=0 關閉。"""
import math
import os
import re
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

# 常見 key 的標準寫法（台灣單據為主）；載入時用 kv_link._key_spans 檢查：整串都要被詞庫認成同一個 key，否則丟掉
CANON = ["統一編號", "統編", "買受人", "賣方", "買方", "地址", "電話", "日期", "中華民國", "品名", "數量", "單價", "金額", "總計", "合計",
         "小計", "銷售額", "銷售額合計", "營業稅", "稅額", "總金額", "備註", "摘要", "負責人", "發票號碼", "收據號碼", "單號", "編號", "時間",
         "付款方式", "起程站", "到達站", "車次", "車號", "座位", "票價", "票款", "票種", "經辦人", "收款人", "開立日期", "乘車日期",
         "列印日期", "營利事業名稱", "總計新臺幣", "合計新臺幣", "交易日期", "消費日期", "開票日期", "稅率", "項目名稱", "規格型號", "單位",
         "訂單號", "採購單號", "交貨日期", "到期日", "付款日期", "找零", "折扣", "優惠", "服務費", "收銀員", "客戶", "廠商", "供應商",
         "名稱", "序號", "票號", "證明單號", "里程", "車資", "車費", "進站時間", "出站時間", "發車時間", "車廂", "價稅合計", "應付"]
TAU = math.log(10)
MARGIN = math.log(2)
TOPK = 8
_RUN = re.compile(r"^\s*([一-鿿]{1,8})(?=$|[\s:：\dA-Za-z(（$＄])")


def enabled() -> bool:
    return os.environ.get("KEY_FUZZY", "1") == "1"


@lru_cache(maxsize=1)
def _canon() -> Tuple[Tuple[str, str], ...]:
    """((標準寫法, slot), …)：只留詞庫認得、而且整串是同一個 key 的。"""
    import kv_link
    out = []
    for c in CANON:
        sp = kv_link._key_spans(c)
        if len(sp) == 1 and sp[0][0] == 0 and sp[0][1] == len(c):
            out.append((c, sp[0][2]))
    return tuple(out)


def lead_run(t: str) -> Optional[str]:
    """一行開頭的 1–8 個中文字（後面是行尾 / 冒號 / 空白 / 數字 / 英文 / 括號 / 幣別）。"""
    m = _RUN.match(t or "")
    return m.group(1) if m else None


@lru_cache(maxsize=4096)
def candidates(run: str) -> Tuple[Tuple[str, str], ...]:
    """同長度、至少一半的字位置相同、但不完全一樣的標準 key。"""
    return tuple((c, slot) for c, slot in _canon()
                 if len(c) == len(run) and c != run and sum(a == b for a, b in zip(c, run)) >= (len(c) + 1) // 2)


def _peak_alts(P, chars, to_trad) -> List[List[List[Any]]]:
    """CTC 貪婪解碼的每個輸出字：在它連續出現的幾格裡取最高的一格，記前 TOPK 名（簡繁合併、機率相加）。"""
    import numpy as np
    idx = P.argmax(-1)
    runs, prev = [], 0
    for t, i in enumerate(idx):
        i = int(i)
        if i != 0 and i != prev:
            runs.append([t])
        elif i != 0 and i == prev:
            runs[-1].append(t)
        prev = i
    out = []
    for fr in runs:
        t = max(fr, key=lambda f: float(P[f].max()))
        top = np.argsort(-P[t])[:TOPK * 2]
        acc: Dict[str, float] = {}
        for j in top:
            j = int(j)
            if j == 0 or j >= len(chars):
                continue
            ch = to_trad(chars[j])
            acc[ch] = acc.get(ch, 0.0) + float(P[t, j])
        out.append([[c, round(p, 4)] for c, p in sorted(acc.items(), key=lambda x: -x[1])[:TOPK]])
    return out


def annotate(engine, img, lines: List[Dict[str, Any]]) -> int:
    """runner：短中文行（可能是讀錯的 key，或拉開的 key 的一個字）→ 裁切重新辨識 → line["alts"]。回傳處理的行數。"""
    if not enabled():
        return 0
    import kv_link
    from trad import to_trad
    H, W = img.shape[:2]
    idx, crops = [], []
    for i, ln in enumerate(lines):
        t = kv_link.norm(ln.get("text") or "")
        r = lead_run(t)
        if not r:
            continue                                       # 不是中文開頭
        sp0 = [s for s in kv_link._key_spans(t) if s[0] == 0]
        if sp0:                                            # 詞庫本來就認得 → 不用候選；但 [Phase 23] 認得的只是形近誤讀的寫法（「全額」由
            k = t[:sp0[0][1]]                              # [金全]\s*額 接受）時也要候選，kv_link.segment 才能換成標準寫法
            if not (re.fullmatch(r"[一-鿿]{2,8}", k) and k not in CANON and candidates(k)):   # （行重組先把「全」「額」併成一行，
                continue                                                                      #  兩個單字框各自的候選就沒有了）
        elif len(r) > 2 and not candidates(r):
            continue
        x0, y0, x1, y1 = [int(v) for v in ln["box"]]
        c = img[max(0, y0 - 2):min(H, y1 + 2), max(0, x0 - 2):min(W, x1 + 2)]
        if c.size and c.shape[0] >= 4 and c.shape[1] >= 4:
            idx.append(i)
            crops.append(c)
    if not crops:
        return 0
    for i, o in zip(idx, engine.rec_only(crops)):
        lines[i]["alts"] = _peak_alts(o["probs"], engine.chars, to_trad)
    return len(idx)


def _p(alt: List[List[Any]], ch: str) -> float:
    return next((float(p) for c, p in alt if c == ch), 0.0)


def fix(run: str, alts: List[List[List[Any]]]) -> Optional[Tuple[str, str, float]]:
    """讀到的一段中文 run（與 alts 逐字對齊）→ (標準寫法, slot, LLR) 或 None。"""
    if not enabled() or not run or not alts or len(alts) < len(run):
        return None
    if any(_p(alts[i], run[i]) <= 0 for i in range(len(run))):
        return None                                        # 原本讀到的字不在重新辨識的候選裡 → 對不齊，不猜
    ok = []
    for c, slot in candidates(run):
        s = 0.0
        for i, (a, b) in enumerate(zip(run, c)):
            if a != b:
                pb, pa = _p(alts[i], b), _p(alts[i], a)
                if pb <= 0 or pa <= 0:
                    s = -math.inf
                    break
                s += math.log(pb / pa)
        if s >= -TAU:
            ok.append((s, c, slot))
    if not ok:
        return None
    ok.sort(key=lambda x: -x[0])
    rival = [o for o in ok[1:] if o[2] != ok[0][2]]
    if rival and ok[0][0] - rival[0][0] < MARGIN:
        return None
    s, c, slot = ok[0]
    return c, slot, round(s, 3)


def fix_text(t: str, alts: List[List[List[Any]]]) -> Optional[Tuple[str, str]]:
    """一行文字開頭的中文若是讀錯的 key → (原本讀到的, 換成標準寫法後的整行)；否則 None。"""
    r = lead_run(t)
    if not r:
        return None
    lead = len(t) - len(t.lstrip())
    f = fix(r, alts)
    if not f:
        return None
    return r, t[:lead] + f[0] + t[lead + len(r):]
