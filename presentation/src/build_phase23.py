"""第 24 節：Phase 23（2026-12-17 ～ 12-18）—— 完全不用 VLM：字盡可能讀出來、key → value 都要配對、沒看過的國內 / 國外版型也要讀對；
「電」「話」被拆散、「電」被迫和下方的「傳」框在一起不允許。先派 5 個子代理查文獻、讀完判斷可行，再做實驗。
數字來源：phase23_results/eval_*.json（使用者 GT 的評分）、cmp/*.json（成對比較）、reg/strict_b2_*.json（第二批回歸）、
unseen/eval/compare.json（未見測試：XFUND 四種語言、國內第三批）。文獻的數字取自 5 個子代理的報告（已對照原文），以常數記錄。"""
import json

from deck_lib import *          # noqa: F401,F403
from build_phase18_19 import _section, _box

PROJ = ROOT.parent
P23 = PROJ / "phase23_results"


def _j(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _pc(x, d=1):
    return "—" if x is None else f"{x * 100:.{d}f}%"


def _p(x):
    return "—" if x is None else (f"{x:.2g}" if x >= 0.001 else f"{x:.1e}")


EB = _j(P23 / "eval_base.json") or {"agg": {}}
ED = _j(P23 / "eval_d4.json") or {"agg": {}}
CMP = {k: _j(P23 / "cmp" / f"{k}.json") or {} for k in ("base__d1b", "d1b__d2_bt050", "d1b__d3", "d3__d3_detmodel", "d3__d3_slow",
                                                         "d3__d3_k1b", "base__d4")}
REG = {v: _j(P23 / "reg" / f"strict_b2_{v}.json") or {} for v in ("p22", "p23")}
UN = _j(P23 / "unseen" / "eval" / "compare.json") or {}
B3GT = _j(P23 / "unseen" / "commons3" / "gt.json") or {}
LANGS = ("ja", "fr", "it", "pt")


def xf_ready():
    return all(f"xfund_{L}" in UN for L in LANGS)


def b3_ready():
    return "b3" in UN


def _agg(E, s):
    return (E.get("agg") or {}).get(s) or {}


def _rate(a, k, n="n_kv"):
    return a.get(k, 0) / a[n] if a.get(n) else None


def _cr(a):
    num = sum(a.get(f"cr_{k}", 0) for k in ("kv", "title", "stamp", "long"))
    den = sum(a.get(f"ncr_{k}", 0) for k in ("kv", "title", "stamp", "long"))
    return num / den if den else None


def _pp(a):
    return a.get("pp_ok", 0) / a["pp_n"] if a.get("pp_n") else None


def _kv(c, key="kv"):
    return (c or {}).get(key) or {}


# ------------------------------------------------------------------------- 一頁摘要與時間線（build_deck.py 用）
def onepage_title():
    if xf_ready() and b3_ready() and UN["xfund_all"]["pair"]["fixed"] == UN["xfund_all"]["pair"]["broken"] == 0 \
            and UN["b3"]["pair"]["fixed"] == UN["b3"]["pair"]["broken"] == 0:
        return "一頁摘要：開發集的配對大幅進步，但沒看過的單據上與 Phase 22 完全相同"
    return "一頁摘要：開發集的配對大幅進步；沒看過的單據要看凍結後只跑一次的數字"


def onepage_stats():
    d = _kv(CMP["base__d4"])
    s = [(f"{d.get('a', 0) * 100:.1f} → {d.get('b', 0) * 100:.1f}%" if d else "—", "使用者 GT 24 份：key → value",
          f"開發集（看著它改）；+{d.get('fixed')} / −{d.get('broken')}"),
         ("電話 / 傳真", "環境檢驗報告", "偵測之後的行重組：E1 行就是「電話：…」「傳真：…」"),
         ("執行中", "XFUND 四種語言（沒看過）", "日 / 法 / 義 / 葡 val 200 份；凍結、只跑一次"),
         ("執行中", "國內第三批（沒看過）", "Commons；GT 由子代理只看圖建立")]
    if xf_ready():
        a = UN["xfund_all"]
        s[2] = (f"{a['p22']['pair_recall_strict'] * 100:.1f} → {a['p23']['pair_recall_strict'] * 100:.1f}%", "XFUND 四語：配對（嚴格）",
                f"Phase 22 → 23；+{a['pair']['fixed']} / −{a['pair']['broken']}，p = {_p(a['pair']['p'])}")
    if b3_ready():
        b = UN["b3"]
        s[3] = (f"{b['p22']['pair_recall_strict'] * 100:.1f} → {b['p23']['pair_recall_strict'] * 100:.1f}%", "國內第三批：配對（嚴格）",
                f"Phase 22 → 23；+{b['pair']['fixed']} / −{b['pair']['broken']}，p = {_p(b['pair']['p'])}")
    return s


def onepage_bullet():
    d = _kv(CMP["base__d4"])
    b = (f"**結論 10（Phase 23，零 VLM）**：行重組修好「電」「傳」、一圖多張切分、車票判型；開發集配對 {d.get('a', 0) * 100:.1f} → "
         f"{d.get('b', 0) * 100:.1f}%（+{d.get('fixed')} / −{d.get('broken')}）")
    if xf_ready() and b3_ready():
        a, c = UN["xfund_all"], UN["b3"]
        b += (f"，沒看過的 XFUND 四語 {a['p23']['pair_recall_strict'] * 100:.1f}%、國內第三批 {c['p23']['pair_recall_strict'] * 100:.1f}%"
              f"（與 Phase 22 相同，+{a['pair']['fixed'] + c['pair']['fixed']} / −{a['pair']['broken'] + c['pair']['broken']}）")
    return b


def timeline_result():
    d = _kv(CMP["base__d4"])
    return f"開發集配對\n{d.get('a', 0) * 100:.1f} →\n{d.get('b', 0) * 100:.1f}%" if d else "行重組\n一圖多張"


def tradeoff_row():
    d = _kv(CMP["base__d4"])
    res = f"使用者 GT {d.get('a', 0) * 100:.1f} → {d.get('b', 0) * 100:.1f}%（開發集）"
    if xf_ready():
        a = UN["xfund_all"]
        res += f"；XFUND 四語 {a['p22']['pair_recall_strict'] * 100:.1f} → {a['p23']['pair_recall_strict'] * 100:.1f}%"
    if b3_ready():
        c = UN["b3"]
        res += f"；第三批 {c['p22']['pair_recall_strict'] * 100:.1f} → {c['p23']['pair_recall_strict'] * 100:.1f}%"
    return ["Phase 23", "行重組（跨列直框、字距標籤）、一圖多張切分（沿用整張的 E1 行）、交通票證內容判型、買受人地址、電話分機",
            "偵測參數（box_thresh 0.5、模型預設、score_mode slow 都變差）", res]


# ------------------------------------------------------------------------- 第 24 節
def part_p23(D, S):
    _section(D, "24", "Phase 23：零 VLM 的 key → value", "Phase 23：完全不用 VLM，字讀出來、key → value 配對、沒看過的版型（文獻 → 實驗 → 未見測試）",
             "使用者要求（2026-12-17）：使用者寫好 24 張的 GT；不用 VLM；「電」「話」被拆散、與下方「傳」框在一起不允許；先查文獻再實驗",
             ["要求與協定", "文獻：5 個子代理、可行性", "使用者 GT 的評分器與基準", "「電」「傳」：根因與行重組", "偵測參數",
              "一圖多張切分", "交通票證：沒有 key 的值", "開發集合計與回歸", "沒看過的國外表單（XFUND 四種語言）", "沒看過的國內單據（第三批）"],
             notes="Phase 23 回應使用者 2026-12-17 的要求：使用者為師大 10 張、台灣發票收據 14 張寫好了 GT（巢狀的語意 JSON）。"
                   "要求在完全不使用 VLM 的條件下，把單據上的字盡可能辨識出來，key → value 都要配對成功，沒看過的國內 / 國外版型也要讀對；"
                   "之前「電」和「話」被拆散、「電」被迫和下方的「傳」框選在一起，這是不允許的。順序：先派多個 agent 查文獻（近三年為主），"
                   "仔細讀完判斷可行，再做實驗。這一節依序報告：文獻、評分器與基準、每一個實驗的成對比較，最後是凍結之後只跑一次的未見測試。")

    # ---------------------------------------------------------------- 1 要求與協定
    s = S("要求與協定：先查文獻、再實驗；「沒看過的版型」只看凍結後的新資料", "24", tag="原創",
          notes="左邊是使用者的要求。右邊是這一節的流程：文獻（5 個子代理）→ 使用者 GT 的評分器與基準 → 實驗（每一步都在使用者 GT 上做成對比較，"
                "也在 Commons 第二批做回歸）→ 凍結 Phase 22 與 Phase 23 兩個版本 → 未見測試只跑一次。資料的角色如實標示："
                "使用者的 24 張、環境檢驗報告、Commons 第一 / 二批都是開發資料（一圖多張的切分規則也看過第一 / 二批）；"
                "沒看過的只有 XFUND 的日 / 法 / 義 / 葡 val 與國內第三批，兩者都在跑之前寫好協定（PROTOCOL3 / 4）。")
    _box(s, 0.55, 1.3, 5.7, 3.1, "使用者的要求（12-17）", [
        "完全不使用 VLM，把單據上的字盡可能辨識出來",
        "key → value 都要配對成功（使用者寫好 24 張的 GT：師大 10 ＋ 台灣 14）",
        "沒看過的單據（國內 / 國外）版型也要讀對",
        "「電」「話」被拆散、「電」被迫和下方的「傳」框在一起：不允許",
        "先派多個 agent 查文獻（近三年；太少放寬到十年）→ 讀完判斷可行 → 再實驗"], size=11)
    _box(s, 0.55, 4.55, 5.7, 2.4, "資料的角色", [
        "{{開發}}：使用者 GT 24 份、環境檢驗報告、Commons 第一 / 二批（切分規則看過）",
        "{{測試}}：XFUND ja / fr / it / pt val 200 份（任何 Phase 都沒用過）",
        "{{測試}}：國內 Commons 第三批（GT 由子代理只看圖建立）",
        "零 VLM：E5 決策模型、E6 OCRia-1 都不用；也不用生成式 LLM"], size=11, fill=PALE_BLUE)
    steps = [("文獻", "5 個子代理平行查；本機驗證關鍵說法"), ("評分器", "使用者 GT：讀得到、字元召回、配對"),
             ("實驗", "每一步成對比較 ＋ 第二批回歸"), ("凍結", "P22、P23 兩個版本：sha256 清單"), ("未見測試", "XFUND 四語、第三批：各跑一次")]
    for i, (h, b) in enumerate(steps):
        y = 1.35 + i * 1.12
        r = rect(s, 6.55, y, 2.1, 0.88, fill=SEAL if i in (3, 4) else NAVY, radius=0.1)
        shape_text(r, h, size=12, color=WHITE, bold=True)
        text(s, 8.8, y + 0.08, 4.0, 0.75, b, size=11.5, color=SLATE, anchor="m")

    # ---------------------------------------------------------------- 2 文獻
    s = S("文獻：5 個子代理的結論（可行性）", "24", tag="文獻",
          notes="5 個子代理各自查一個主題（2022–2026 為主；偵測方面放寬到 2019），回報表格、可行性、建議的實驗與未解決的問題。"
                "我對照本機的程式驗證了兩個關鍵說法：PaddleX 只看長寬比就把高框轉 90°（crop_image_regions.py 第 206 行），"
                "以及 PaddleX 的 OCR.yaml 把模型自帶的偵測參數 0.2 / 0.45 / 1.4 蓋成 0.3 / 0.6 / 1.5。")
    rows = [["主題", "證據（摘要）", "可行性 → 採用"],
            ["偵測 / 成行", "沒有公開評估「在 DB 機率圖上拆跨列框」；Tesseract 用鄰域 / 頁面多數決判直橫；Google 行 / 段落 GCN 的 2-hop 邊處理「行距小、字距大」",
             "規則版行重組（頁面脈絡 ＋ 詞庫）；偵測參數掃描"],
            ["繁中辨識", "CPU 可跑、授權寬鬆的模型中 PP-OCRv6_medium 繁中最高（78.6）；繁中合成 ＋ 真實行微調有效（84.75 → 89.64）但要 GPU",
             "簡體機率併到繁體（E2–E4 已有；E1 可選）；微調列為下一步"],
            ["未見版型的 key → value", "可商用 ＋ CPU ＋ 中文只有 LiLT ＋ XLM-R；換成預測框，LayoutXLM 連結 83.99 → 46.71（SIBR）；KVPFormer 的 box-delta 43.88 → 75.52",
             "規則 ＋ 內容判型（沒有 key 的值）；學習的連結器沿用 Phase 22"],
            ["表格 / 一圖多張", "SLANet_plus 6.9 MB、CPU 42 ms，但無框 78.4、旋轉 25.2；一圖多張用空白溝 ＋ 錨點",
             "一圖多張切分（空白溝 ＋ 重複結構）"],
            ["合成 / 弱監督 / 評估", "只換內容的合成資料幾乎沒用（DocILE +0.005；FATURA 未見模板 88 → 56）；約束過濾的自訓練有直接證據",
             "不做合成；評估用版型不重疊 ＋ 文件 bootstrap"]]
    table(s, rows, 0.55, 1.3, 12.2, col_w=[2.0, 6.6, 3.6], size=10.5, row_h=0.88, align=["l", "l", "l"])

    # ---------------------------------------------------------------- 3 評分器與基準
    a = {k: _agg(EB, k) for k in ("ntnu", "tw", "all")}
    miss = {}
    multi = ("tw/台鐵車票", "tw/日本乘車證明", "tw/郵局購買票品證明單", "tw/高鐵票", "tw/高鐵票2")   # 一張照片裡好幾張單據的 5 份
    n_multi = 0
    for m in EB.get("misses") or []:
        miss[m["why"]] = miss.get(m["why"], 0) + 1
        n_multi += m["doc"] in multi
    s = S(f"使用者 GT 的評分器與基準：讀得到 {_pc(_rate(a['all'], 'read_kv'))}，但 key → value 只有 {_pc(_rate(a['all'], 'kv_ok'))}", "24", tag="原創",
          notes="使用者 GT 是巢狀的語意 JSON（661 個葉節點、210 種路徑）。每個葉節點分類：kv、標題、章 / 手寫、長說明、推論值（iso 日期、幣別、"
                "日文站名的中文翻譯…不算）。讀得到 = GT 的值出現在系統輸出的任何文字；字元召回 = 1 − 編輯距離 / 長度（近似子字串）；"
                "配對對 = 系統的固定欄位或印出來的 key → value 裡，key 符合這個 GT 路徑、值也相同。評分器的幾個規則是看過基準之後才定的（標為事後），"
                "但在任何系統改動之前，而且所有系統一律適用。錯的大多是「讀到了但沒有成為任何欄位的值」。")
    rows = [["集合", "kv 欄位", "讀得到（嚴格）", "字元召回", "配對 寬鬆（嚴格）", "配對精確率"]]
    for k, nm in (("ntnu", "師大 10"), ("tw", "台灣 14"), ("all", "全部 24")):
        x = a[k]
        rows.append([nm, str(x.get("n_kv", "—")), f"{_pc(_rate(x, 'read_kv'))}（{_pc(_rate(x, 'read_strict_kv'))}）", _pc(_cr(x)),
                     f"{_pc(_rate(x, 'kv_ok'))}（{_pc(_rate(x, 'kv_ok_strict'))}）", _pc(_pp(x))])
    table(s, rows, 0.55, 1.3, 12.2, col_w=[1.8, 1.3, 2.4, 1.8, 2.8, 2.1], size=11.5, row_h=0.5, hl_rows=(3,))
    tot = sum(miss.values()) or 1
    text(s, 0.55, 3.55, 12.2, 3.4, bullets([
        f"錯的 {tot} 個：**讀到了但沒有成為任何欄位的值 {miss.get('讀到了但沒有成為任何欄位的值', 0)}**、OCR 沒讀到 {miss.get('OCR 沒讀到', 0)}、"
        f"抽成別的 key {miss.get('抽成別的 key 的值', 0)} → 瓶頸是連結，不是辨識",
        f"沒成為欄位的大多是{{{{沒有印 key 的值}}}}（車票的英文站名、票種、付款方式、有效期限）與{{{{一張照片裡好幾張單據}}}}（5 份、14 張，佔錯誤 {tot} 個中的 {n_multi} 個）",
        "評分：讀得到看系統的全部輸出；字元召回 CR = 1 − Lev(g, 最像的一段) / |g|；配對寬鬆 = 去標點相等或互相包含（長度差 ≤ 20%）、嚴格 = NFKC ＋ 去空白後相同",
        "事後的評分規則（基準之後、任何系統改動之前，所有系統一律適用）：「X (Y)」與中英並列取任一段、NT 金額以數值比、期別比語意、iso / 翻譯當推論值；另加配對精確率（防止多補配對灌分）"],
        size=12), space=6)

    # ---------------------------------------------------------------- 4 電 / 傳
    s = S("「電」「傳」：偵測器自己認定是一個直書框 → 改在偵測之後用頁面脈絡重組行", "24", tag="原創",
          notes="環境檢驗報告的「電　　話：」「傳　　真：」兩列，第一個字上下緊貼、與右邊的字距約 2.5 個字寬。DB 機率圖在「電」「傳」之間沒有谷（0.97–1.0），"
                "門檻 0.3 到 0.8 都還是同一個連通區，所以調 thresh / box_thresh / unclip 都拆不開；PaddleX 又只看長寬比（高 / 寬 ≥ 1.5）就把框轉 90° 當直書讀，"
                "得到「電傳」。開發集 25 頁的掃描：還有 4 個每個字都對齊某條橫行的直框，但都是真的直書（左邊界的紅字說明、「第二聯」、大寫金額格的「佰萬」、"
                "章裡的「台北市」）→ 只看幾何會拆錯。規則：直框的每一個字列右邊都有同列、同字高的橫行，而且「字 ＋ 那一行開頭的漢字」是詞庫的 key，才拆開、"
                "各自併到自己那一列。結果：E1 的行直接是「電話：(03)5545022~7」「傳真：(03)5545028」，後面所有階段都用正確的行；4 個真的直書不動。")
    f = FIGS / "p23_vertical.png"
    if f.exists():
        picture(s, f, 0.55, 1.25, w=12.2, h=1.95, align="l")
    text(s, 0.55, 3.22, 12.2, 0.35, [{"t": "左起：{{環境檢驗報告「電傳」（偵測黏連 → 要拆）}}｜邊註｜「第二聯」｜大寫金額格「佰萬」｜章裡的「台北市」"
                                          "（後四個是真的直書 → 不能拆）", "size": 10.5, "color": SLATE}])
    _box(s, 0.55, 3.65, 6.0, 3.3, "根因（本機驗證）", [
        "DB 機率圖在「電」「傳」之間沒有谷（0.97–1.0）：門檻 0.3–0.8 都是同一個連通區 → 調偵測參數拆不開",
        "PaddleX 只看長寬比（高 / 寬 ≥ 1.5 → 轉 90°），沒有直 / 橫判斷 → 讀成「電傳」",
        "開發集 25 頁：另外 4 個直框都是真的直書 → 只看幾何會拆錯"], size=11)
    d1 = _kv(CMP["base__d1b"])
    _box(s, 6.75, 3.65, 6.0, 3.3, "行重組（line_form.py，偵測之後、所有階段之前）", [
        "直框的{{每一個}}字列右邊都有同列、同字高的橫行，而且「字 ＋ 那一行開頭的漢字」是詞庫的 key → 拆開、各自併到自己那一列",
        "1–3 個漢字的短框 ＋ 右邊最近的框，合起來是詞庫的 key 才併（「第」＋「買受人：」是邊註 → 不併）",
        "E1 行直接是「**電話：(03)5545022~7**」「**傳真：(03)5545028**」；4 個直書不動",
        f"使用者 GT：配對 +{d1.get('fixed', 0)} / −{d1.get('broken', 0)}（標籤合併讓「全額」失去候選字 → key_fuzzy 一起修）"], size=11, fill=PALE_BLUE)

    # ---------------------------------------------------------------- 5 偵測參數
    s = S("偵測參數：文獻建議的三種改法都比現在差 → 不改", "24", tag="原創",
          notes="文獻（偵測子代理）建議掃描 DB 的後處理參數：box_thresh 0.5 / 0.45（Phase 22 看到會救回簽名行）、模型自帶的 0.2 / 0.45 / 1.4、"
                "score_mode slow（多邊形內平均）。都在同一版程式上跑使用者的 24 份 ＋ 環境檢驗報告，與現在的 0.3 / 0.6 / 1.5 / fast 成對比較。"
                "三種都讓配對變差：多出來的低分框（雜訊行）讓 key → value 連錯，模型自帶的參數把行切碎（品項、金額、店名都受影響）。")
    rows = [["設定", "比較基準", "配對（寬鬆）", "改好 / 改壞", "p", "讀得到", "字元召回"]]
    for nm, k, base in (("box_thresh 0.5", "d1b__d2_bt050", "D1"), ("模型自帶 0.2 / 0.45 / 1.4", "d3__d3_detmodel", "D3"),
                        ("score_mode slow", "d3__d3_slow", "D3")):
        c = CMP[k]
        kv, rd, cr = _kv(c), _kv(c, "read"), (c or {}).get("cr") or {}
        rows.append([nm, base, f"{_pc(kv.get('a'))} → {_pc(kv.get('b'))}", f"+{kv.get('fixed')} / −{kv.get('broken')}", _p(kv.get("p")),
                     f"{_pc(rd.get('a'))} → {_pc(rd.get('b'))}", f"{_pc(cr.get('a'), 2)} → {_pc(cr.get('b'), 2)}"])
    table(s, rows, 0.55, 1.3, 12.2, col_w=[2.6, 1.1, 2.3, 1.6, 1.0, 1.9, 1.7], size=11, row_h=0.55)
    text(s, 0.55, 3.75, 12.2, 3.0, bullets([
        "box_thresh 0.5 會救回環境檢驗報告的簽名行，但在使用者 GT 上{{淨效果是負的}}（雜訊行讓配對連錯）",
        "模型自帶的參數把行切碎：品項、金額、店名都變差（讀得到也下降）→ PaddleX 的覆寫在這些單據上比較好",
        f"score_mode slow：字元召回 {((CMP['d3__d3_slow'].get('cr') or {}).get('b', 0) - (CMP['d3__d3_slow'].get('cr') or {}).get('a', 0)) * 100:+.2f} 點（不顯著），"
        f"配對 +{_kv(CMP['d3__d3_slow']).get('fixed')} / −{_kv(CMP['d3__d3_slow']).get('broken')} → 不採用",
        "結論：偵測參數維持 0.3 / 0.6 / 1.5 / fast；「電」「傳」只能在偵測之後用頁面脈絡修"], size=12.5), space=6)

    # ---------------------------------------------------------------- 6 一圖多張
    d3 = _kv(CMP["d1b__d3"])
    s = S("一圖多張切分：4 張高鐵票、2 張台鐵票、4 張乘車證明各自成一份", "24", tag="原創",
          notes="使用者 GT 的 24 份中有 5 份是一張照片裡好幾張單據（共 14 張），佔基準配對錯誤 194 個中的 132 個：四張票的起訖站、日期、票價都擠在同一組固定欄位。"
                "既有的 split_documents 只在兩張有格線的表格之間切。新的 doc_split：E1 文字行的投影找空白溝（遞迴 XY-cut），只有兩邊「像同一種單據的兩份」才切："
                "兩邊相同的非數字文字從一邊到另一邊的位移一致，而且等於兩段起點的距離（每一份都從自己那一段的起點開始）；只有 2 種相同文字時兩邊都要有日期。"
                "這些條件是看著 103 頁（開發 26、Commons 第一批 40、第二批 37）一步一步加的：長收據的頁首、頁尾都印店名（位移等於整張的長度）、"
                "上半段對到下一張的上半段、環境檢驗報告上下半頁都有表格的同一個欄名，都不能切。切開的每一份沿用整張影像的 E1 行（重新偵測會讓邊緣的字不一樣）。")
    f = FIGS / "p23_split.png"
    if f.exists():
        picture(s, f, 0.55, 1.2, w=12.2, h=3.4, align="c")
    text(s, 0.55, 4.7, 12.2, 2.3, bullets([
        "E1 行投影的空白溝（遞迴 XY-cut）＋「重複結構」：兩邊相同的非數字文字，位移一致而且 = 兩段起點的距離；只有 2 種時兩邊都要有日期",
        "103 頁（開發 26 ＋ Commons 第一批 40 ＋ 第二批 37）：切對 12、{{切錯 0}}、漏 1（並排的兩張電子發票）——規則是看著這些頁定的",
        f"使用者 GT：配對 {_pc(d3.get('a'))} → {_pc(d3.get('b'))}（+{d3.get('fixed')} / −{d3.get('broken')}，p = {_p(d3.get('p'))}）",
        "切開的每一份沿用整張的 E1 行：在小圖上重新偵測，邊緣的「台灣高鐵」變成「台灣高」→ 類別錯、總計不見（第二批 s4_055）"], size=12), space=5)

    # ---------------------------------------------------------------- 7 交通票證
    k1 = _kv(CMP["d3__d3_k1b"])
    s = S("交通票證：沒有印 key 的值，用內容判斷它是什麼欄位", "24", tag="原創",
          notes="車票幾乎不印 key：「台中 hh:mm → 台北 hh:mm」「Taichung」「成人」「NT$xxx 信用卡」「限購票當日有效」都只有值。"
                "Phase 20 的交通票證規則只補起訖站、票價、座位、票號、發車時間；其他值讀到了卻不會成為任何欄位。"
                "transit_kb.py 用公開的通用知識判型：高鐵 / 台鐵站名的官方英文拼法（在中文站名的正下方）、票種 / 旅客別 / 付款方式 / 車廂的常用詞、"
                "「限…有效」「YYYY/MM/DD 發行」、台鐵的「刷 / 支{序號}」、高鐵票面獨立一行的 7 碼訂位代號；同一類在一頁上出現 ≥ 3 種 = 勾選式的清單，"
                "不知道勾哪一個 → 不補；高鐵票面沒有印業者 → 票面固定的字（車次 Train、標準廂…）≥ 2 種時業者 = 台灣高鐵。"
                "增益全部在 4 份車票上，規則也是看著它們寫的 → 一定要在沒看過的車票上驗證（第三批的 S4）。")
    rows = [["票面上的值（沒有 key）", "判型的依據", "補成的配對"],
            ["Taichung / Taipei（中文站名下方）", "高鐵 / 台鐵官方英文站名表", "起程站 From / 到達站 To"],
            ["台北 hh:mm；「hh:mm到」", "訖站右邊的時間；「HH:MM到 / 開」", "到達時間 / 發車時間"],
            ["單程票、全票、成人", "票種 / 旅客別詞表", "票種"],
            ["信用卡、悠遊卡；台鐵「刷{nnnn}」", "付款方式詞表；台鐵付款代號", "付款方式、交易序號"],
            ["標準廂、Std. Car、自由座車廂…、無座", "車廂 / 座位詞表（整行）", "車廂"],
            ["限購票當日有效；YYYY/MM/DD 發行", "「限…有效」「YYYY/MM/DD 發行」", "有效期限、發行日期"],
            ["（票面沒有業者名稱）", "車次 Train、標準廂… ≥ 2 種", "賣方 = 台灣高鐵"]]
    table(s, rows, 0.55, 1.3, 7.6, col_w=[3.0, 2.6, 2.0], size=10.5, row_h=0.5)
    _box(s, 8.35, 1.3, 4.4, 4.0, "結果（開發集）", [
        f"使用者 GT 配對 {_pc(k1.get('a'))} → **{_pc(k1.get('b'))}**",
        f"+{k1.get('fixed')} / −{k1.get('broken')}（p = {_p(k1.get('p'))}）",
        f"配對精確率 {_pc((CMP['d3__d3_k1b'].get('pp') or {}).get('a'))} → {_pc((CMP['d3__d3_k1b'].get('pp') or {}).get('b'))}",
        "同一類 ≥ 3 種 = 勾選清單 → 不補（高鐵乘車證明的票種清單）"], size=11.5, fill=PALE_BLUE)
    _box(s, 8.35, 5.45, 4.4, 1.5, "限制", ["增益全在 4 份車票，規則是看著它們寫的 → 要看第三批 S4（沒看過的車票）"], size=11, fill=PALE_RED, head_col=SEAL)

    # ---------------------------------------------------------------- 8 開發集合計 ＋ 回歸
    c = CMP["base__d4"]
    s = S(f"開發集合計：配對 +{_kv(c).get('fixed')} / −{_kv(c).get('broken')}；Commons 第二批回歸沒有改壞", "24", tag="原創",
          notes="基準（Phase 22 的程式）與 Phase 23 最後版本（凍結的 P23）在使用者 GT 上的成對比較；這是開發集（規則看著它改），數字會高估新版型。"
                "Commons 第二批（37 份，Phase 22 跑過、已看過）當回歸：配對與核銷欄位完全沒有改壞；精確率下降是因為一圖多張切開之後，"
                "GT 只標了最大的那一張，另一張的配對算成多出來的。")
    rows = [["指標（使用者 GT 24 份）", "基準", "Phase 23", "改好 / 改壞", "p", "Δ（文件 bootstrap 95%）"]]
    for nm, key in (("key → value 對（寬鬆）", "kv"), ("key → value 對（嚴格）", "kv_s"), ("值被抽成某個欄位", "any"), ("讀得到（kv）", "read_kv")):
        x = _kv(c, key)
        rows.append([nm, _pc(x.get("a")), _pc(x.get("b")), f"+{x.get('fixed')} / −{x.get('broken')}", _p(x.get("p")),
                     f"{(x.get('delta') or 0) * 100:+.1f} 點 [{(x.get('lo') or 0) * 100:+.1f}, {(x.get('hi') or 0) * 100:+.1f}]"])
    cr, pp = (c or {}).get("cr") or {}, (c or {}).get("pp") or {}
    rows.append(["字元召回", _pc(cr.get("a"), 2), _pc(cr.get("b"), 2), "—", "—", f"[{(cr.get('lo') or 0) * 100:+.2f}, {(cr.get('hi') or 0) * 100:+.2f}]"])
    rows.append(["配對精確率（下界）", _pc(pp.get("a")), _pc(pp.get("b")), "—", "—", f"[{(pp.get('lo') or 0) * 100:+.1f}, {(pp.get('hi') or 0) * 100:+.1f}]"])
    table(s, rows, 0.55, 1.3, 12.2, col_w=[3.0, 1.4, 1.4, 1.7, 1.2, 3.5], size=11, row_h=0.48, hl_rows=(1,))
    r22, r23 = REG["p22"], REG["p23"]
    a_ntnu, d_ntnu = _agg(EB, "ntnu"), _agg(ED, "ntnu")
    a_tw, d_tw = _agg(EB, "tw"), _agg(ED, "tw")
    text(s, 0.55, 4.85, 12.2, 2.1, bullets([
        f"分開看：師大 {_pc(_rate(a_ntnu, 'kv_ok'))} → {_pc(_rate(d_ntnu, 'kv_ok'))}（不變）、台灣 {_pc(_rate(a_tw, 'kv_ok'))} → {_pc(_rate(d_tw, 'kv_ok'))}"
        "（車票、一圖多張）→ 增益集中在少數幾份單據，Δ 的區間下界接近 0",
        f"回歸（Commons 第二批 37 份）：配對（嚴格）{_pc(r22.get('pair_recall_strict'))} → {_pc(r23.get('pair_recall_strict'))}、"
        f"核銷欄位 {_pc(r22.get('field_strict'))} → {_pc(r23.get('field_strict'))}（+0 / −0）；精確率 {_pc(r22.get('pair_precision_strict'))} → "
        f"{_pc(r23.get('pair_precision_strict'))}（切開的另一張沒有 GT）",
        "回歸找到並修好 1 個：行重組讓買受人的「地址」標籤變完整 → 賣方地址被換成買受人的（s2_016）→ 「買受人」區塊的地址不當賣方地址"], size=11.5), space=5)

    # ---------------------------------------------------------------- 9 XFUND
    s = S("沒看過的國外表單：XFUND 日 / 法 / 義 / 葡（凍結、只跑一次）", "24", tag="原創",
          notes="PROTOCOL3.md 在跑之前寫定：XFUND v1.0 的 ja / fr / it / pt val，各 50 份，GT = 每一個 question → answer 連結（與 Phase 22 的 XFUND-zh 同樣的轉法）。"
                "之前的 Phase 只用過 zh。P22 = git HEAD 的 webapp、P23 = Phase 23 最後的版本，各跑一次、零 VLM。"
                "執行中途的修訂（還沒評分之前）：凍結的程式找不到專案的 onnx/，用 Paddle CPU 後端太慢（每份約 220 秒）→ fr 的後 27 份與 it、pt 改用 OpenVINO 後端"
                "（同樣的權重）；改之前在 2 份 ja 上檢查：每一行的文字、每個欄位的讀值完全相同，框的座標最多差 1 px。兩個系統在同一份單據上一定用同一種後端。")
    if xf_ready():
        rows = [["語言", "GT 配對", "P22 嚴格", "P23 嚴格", "改好 / 改壞", "p", "Δ（95%）", "精確率 P22 → P23", "系統配對"]]
        for L in LANGS + ("all",):
            c = UN[f"xfund_{L}"]
            a, b, pr = c["p22"], c["p23"], c["pair"]
            rows.append(["四種合計" if L == "all" else L, str(a["pairs"]), _pc(a["pair_recall_strict"]), _pc(b["pair_recall_strict"]),
                         f"+{pr['fixed']} / −{pr['broken']}", _p(pr["p"]), f"{pr['delta'] * 100:+.1f} [{pr['lo'] * 100:+.1f}, {pr['hi'] * 100:+.1f}]",
                         f"{_pc(a['pair_precision_strict'])} → {_pc(b['pair_precision_strict'])}", f"{a['sys_pairs']} → {b['sys_pairs']}"])
        table(s, rows, 0.55, 1.3, 12.2, col_w=[1.0, 0.9, 1.15, 1.15, 1.35, 1.0, 1.9, 2.15, 1.6], size=10.5, row_h=0.5, hl_rows=(5,))
        text(s, 0.55, 4.5, 12.2, 2.4, bullets(UN.get("xfund_notes") or [], size=12), space=5)
    else:
        text(s, 0.55, 1.4, 12.2, 1.0, "執行中（結果出來後由 unseen/eval/compare.json 自動填入）", size=16, color=SLATE)

    # ---------------------------------------------------------------- 10 第三批
    s = S("沒看過的國內單據：Commons 第三批（凍結、只跑一次）", "24", tag="原創",
          notes="PROTOCOL4.md 在下載之前寫定：S1 電子發票、S2 統一發票、S3 收據、S4 車票，沿用第一 / 二批的候選順序，從第二批下載過的最後一個 rank 之後接著取，"
                "每層依 rank 一張一張看、納入 10 張。GT 由獨立的子代理只看圖建立（不讀 manifest、不跑 OCR、不看系統輸出）。"
                "P22 與 P23 各跑一次；評分與第二批相同（strict_eval.py）。一圖多張時 GT 只標最大的那一張 → P23 切開後另一張的配對在精確率裡算成多出來的。")
    if b3_ready():
        c = UN["b3"]
        a, b, pr = c["p22"], c["p23"], c["pair"]
        fr = c.get("field") or {}
        rows = [["指標", "P22", "P23", "改好 / 改壞", "p", "Δ（95%）"],
                ["配對（嚴格）", _pc(a["pair_recall_strict"]), _pc(b["pair_recall_strict"]), f"+{pr['fixed']} / −{pr['broken']}", _p(pr["p"]),
                 f"{pr['delta'] * 100:+.1f} 點 [{pr['lo'] * 100:+.1f}, {pr['hi'] * 100:+.1f}]"],
                ["配對（寬鬆）", _pc(a["pair_recall_lenient"]), _pc(b["pair_recall_lenient"]), "—", "—", "—"],
                ["配對精確率（嚴格）", _pc(a["pair_precision_strict"]), _pc(b["pair_precision_strict"]), "—", "—", f"系統配對 {a['sys_pairs']} → {b['sys_pairs']}"],
                ["核銷欄位（嚴格）", _pc(a.get("field_strict")), _pc(b.get("field_strict")), f"+{fr.get('fixed')} / −{fr.get('broken')}", _p(fr.get("p")),
                 f"{(fr.get('delta') or 0) * 100:+.1f} 點 [{(fr.get('lo') or 0) * 100:+.1f}, {(fr.get('hi') or 0) * 100:+.1f}]"],
                ["整份配對全對（嚴格）", _pc(a.get("docs_pairs_all_strict"), 0), _pc(b.get("docs_pairs_all_strict"), 0), "—", "—", "—"]]
        table(s, rows, 0.55, 1.3, 12.2, col_w=[2.6, 1.5, 1.5, 1.7, 1.2, 3.7], size=11, row_h=0.45)
        nm = {"S1": "S1 電子發票", "S2": "S2 統一發票", "S3": "S3 收據", "S4": "S4 車票"}
        srows = [["分層（嚴格配對）", "份", "GT 配對", "P22", "P23", "改好 / 改壞", "p"]]
        for k, d in (c.get("strata") or {}).items():
            srows.append([nm.get(k, k), str(d["docs"]), str(d["n"]), f"{d['p22']}（{d['p22'] / max(1, d['n']) * 100:.1f}%）",
                          f"{d['p23']}（{d['p23'] / max(1, d['n']) * 100:.1f}%）", f"+{d['fixed']} / −{d['broken']}", _p(d["p"])])
        table(s, srows, 0.55, 4.35, 12.2, col_w=[2.6, 0.9, 1.3, 2.2, 2.2, 1.8, 1.2], size=10.5, row_h=0.4)
        if UN.get("b3_notes"):
            text(s, 0.55, 6.55, 12.2, 0.5, [{"t": "；".join(UN["b3_notes"]), "size": 10, "color": SLATE}])
    else:
        text(s, 0.55, 1.4, 12.2, 1.0, "執行中（GT 由子代理建立中；結果出來後由 unseen/eval/compare.json 自動填入）", size=16, color=SLATE)

    # ---------------------------------------------------------------- 11 合計
    s = S("Phase 23 合計", "24", tag="原創",
          notes="Phase 23 的每一項工作、驗證方式與結果。數字都是實際跑出來的；沒有做的列在下一步。")
    xf = "執行中"
    if xf_ready():
        x = UN["xfund_all"]
        xf = f"配對（嚴格）{_pc(x['p22']['pair_recall_strict'])} → {_pc(x['p23']['pair_recall_strict'])}（+{x['pair']['fixed']} / −{x['pair']['broken']}）"
    b3t = "執行中"
    if b3_ready():
        x = UN["b3"]
        b3t = f"配對（嚴格）{_pc(x['p22']['pair_recall_strict'])} → {_pc(x['p23']['pair_recall_strict'])}（+{x['pair']['fixed']} / −{x['pair']['broken']}）"
    d = _kv(CMP["base__d4"])
    rows = [["工作", "驗證", "結果"],
            ["文獻（5 個子代理）＋ 本機驗證", "PaddleX 原始碼、設定檔", "可行性表；只用小模型 ＋ 規則"],
            ["使用者 GT 的評分器", "讀得到、字元召回、配對、精確率",
             f"基準：讀得到 {_pc(_rate(_agg(EB, 'all'), 'read_kv'))}、配對 {_pc(_rate(_agg(EB, 'all'), 'kv_ok'))}"],
            ["行重組（電 / 傳、字距標籤）", "直書不動、成對比較", "E1 行就是「電話：…」「傳真：…」；+0 / −0"],
            ["偵測參數（3 種）", "成對比較", "都變差 → 不改"],
            ["一圖多張切分", "103 頁 ＋ 成對比較", "切對 12、切錯 0；+13 / −0"],
            ["交通票證內容判型", "成對比較", "+59 / −0（開發集）"],
            ["E1 解碼前合併簡體機率（R1，可選）", "成對比較", "E1 行 5 / 1,281 改對；GT 指標 +0 / −0 → 預設關（沒在未見資料上測）"],
            ["開發集合計", "使用者 GT 24 份", f"配對 {_pc(d.get('a'))} → {_pc(d.get('b'))}（+{d.get('fixed')} / −{d.get('broken')}）"],
            ["沒看過的國外表單", "XFUND 四語 200 份（凍結、一次）", xf],
            ["沒看過的國內單據", "第三批（凍結、一次）", b3t]]
    table(s, rows, 0.55, 1.3, 12.2, col_w=[3.6, 3.8, 4.8], size=11, row_h=0.5)


# ------------------------------------------------------------------------- 總結（第 25 節）用
def expect_p23(D, S):
    s = S("預期 vs 實際（Phase 23）", "27", tag="原創", notes="Phase 23 事前的假設與實際結果。")
    k1 = _kv(CMP["d3__d3_k1b"])
    rows = [["假設（事前）", "實際結果", "成立？"],
            ["「電」「傳」可以靠調偵測參數拆開", "DB 機率圖在兩字之間沒有谷（0.97–1.0）；三種參數都讓配對變差", "✗"],
            ["跨列直框可以只看長寬比拆開", "開發集另外 4 個直框都是真的直書 → 要頁面脈絡 ＋ 詞庫", "✗"],
            ["一圖多張只靠空白溝就能切", "長收據的頁首 / 頁尾、報告的上下半頁都會切錯 → 要「重複結構」", "✗"],
            ["沒有 key 的值可以靠內容判型", f"車票：+{k1.get('fixed')} / −{k1.get('broken')}（開發集）", "✓（開發集）"],
            ["Phase 23 在沒看過的單據上比 Phase 22 好",
             (f"XFUND 四語 {UN['xfund_all']['pair'].get('fixed')} / {UN['xfund_all']['pair'].get('broken')}（改好 / 改壞）" if xf_ready() else "執行中")
             + (f"；第三批 {UN['b3']['pair'].get('fixed')} / {UN['b3']['pair'].get('broken')}" if b3_ready() else ""),
             UN.get("verdict", "—")]]
    table(s, rows, 0.55, 1.3, 12.2, col_w=[4.2, 6.4, 1.6], size=10.5, row_h=0.62)


def conclusions_p23(D, S):
    s = S("結論（Phase 23）", "27", tag="原創",
          notes="回答使用者的要求：電 / 傳在偵測之後就修好（後面的階段都看到正確的行）；開發集的配對大幅進步，主要來自一圖多張與沒有 key 的值；"
                "沒看過的單據上的效果看凍結後只跑一次的數字。")
    d = _kv(CMP["base__d4"])
    b = [{"t": "18. 「電」「傳」黏連是偵測器自己的判斷，只能在偵測之後用頁面脈絡修", "size": 15, "bold": True, "color": SEAL, "space": 2},
         {"t": "機率圖沒有谷、PaddleX 只看長寬比；行重組（每個字列都要有同列的夥伴 ＋ 詞庫的 key）修好環境檢驗報告，開發集的 4 個真直書不動。", "size": 12, "space": 7},
         {"t": "19. 開發集的配對瓶頸是「一圖多張」與「沒有 key 的值」，不是 OCR", "size": 15, "bold": True, "color": SEAL, "space": 2},
         {"t": f"基準讀得到 {_pc(_rate(_agg(EB, 'all'), 'read_kv'))}、配對 {_pc(d.get('a'))} → 切分 ＋ 內容判型後配對 {_pc(d.get('b'))}"
               f"（+{d.get('fixed')} / −{d.get('broken')}）；字元召回只從 {_pc((CMP['base__d4'].get('cr') or {}).get('a'), 1)} 到 "
               f"{_pc((CMP['base__d4'].get('cr') or {}).get('b'), 1)}。", "size": 12, "space": 7},
         {"t": "20. 偵測參數不是槓桿", "size": 15, "bold": True, "color": SEAL, "space": 2},
         {"t": "box_thresh 0.5、模型自帶參數、score_mode slow 都讓配對變差。", "size": 12, "space": 7}]
    if UN.get("conclusion"):
        b += [{"t": "21. 沒看過的單據（凍結、只跑一次）", "size": 15, "bold": True, "color": SEAL, "space": 2},
              {"t": UN["conclusion"], "size": 12}]
    text(s, 0.55, 1.3, 12.2, 5.6, b, line=1.05)


def limits_p23(D, S):
    s = S("限制（Phase 23）", "27", tag="原創", notes="Phase 23 的限制。")
    for i, (title, items) in enumerate([
            ("資料", ["使用者 GT 24 份是開發集（規則看著改）", "XFUND 是表單，不是收據 / 發票", "第三批每層 10 張 → 信賴區間寬",
                     "一圖多張的切分規則看過 Commons 第一 / 二批"]),
            ("方法", ["交通票證的判型只認得高鐵 / 台鐵的站名與常用詞", "切分需要兩份「同一種」單據；不同種的單據拍在一起不切",
                     "簽名、手寫、紅章的辨識沒有進步", "繁中辨識沒有微調（要 GPU 與標註）"]),
            ("評分", ["評分器的幾條規則是看過基準才定的（事後，所有系統一律適用）", "配對精確率是下界（GT 沒列的合理配對算錯）",
                     "未見的兩批（XFUND、第三批）只把印出來的「標籤 → 值」算成配對 → 量不到沒有 key 的值（車票判型的 46 / 47 是事後看圖）",
                     "使用者 GT 有推論值（翻譯、iso），只能排除"])]):
        x = 0.55 + i * 4.12
        rect(s, x, 1.4, 3.92, 5.4, fill=LIGHT, radius=0.05)
        text(s, x + 0.2, 1.5, 3.6, 0.5, title, size=17, bold=True, color=NAVY)
        text(s, x + 0.2, 2.1, 3.6, 4.6, bullets(items, size=12), space=8)


def next_steps(D, S):
    s = S("下一步", "27", tag="原創",
          notes="Phase 23 之後的下一步（依證據排序）。沒看過的單據上，印出來的 key → value 配對仍是瓶頸（國內第三批嚴格 38.9%、國外表單 14.6%），"
                "Phase 23 的改動在那裡沒有效果 → 第 1 項是用使用者的語意 GT 格式再收一批沒看過的單據（只有這種 GT 量得到沒有 key 的值）；"
                "第 2 項是文獻支持的學習式連結器（行級、box-delta 特徵、同語言資料、版型不重疊的交叉驗證）；第 3 項是切分的已知錯誤。")
    table(s, [["#", "工作", "目的 / 證據", "狀態"],
              ["1", "使用者再提供一批沒看過的單據（同樣的語意 GT 格式）→ 凍結後只跑一次", "第二 / 三批的 GT 不把沒有 key 的值算成配對；使用者的格式才量得到", "等使用者"],
              ["2", "印出來的 key → value：行級的學習式連結器（box-delta、閱讀順序特徵；台灣單據用版型不重疊的交叉驗證訓練）",
               "未見：國內 38.9%、國外表單 14.6%（嚴格）；文獻 KVPFormer 43.88 → 75.52", "下一步"],
              ["3", "切分：一份表單裡重複的子表單 / 兩頁並排不切；不同種的單據拍在一起要切", "XFUND 8 / 200 份被切；葛瑪蘭 4 張只切成 2 份", "下一步"],
              ["4", "車票判型的漏：同一行中英並列的站名、舊式拼音、另一列的到站時間", "第三批 47 組中 46 組正確，但有漏", "下一步"],
              ["5", "繁中辨識微調（合成 ＋ 真實行）；E1 解碼前合併簡體機率（開發集 5 行改對、+0 / −0）", "文獻：84.75 → 89.64（不同任務）", "要 GPU"]],
          0.55, 1.3, 12.2, col_w=[0.55, 6.1, 4.55, 1.0], size=10.5, row_h=0.7, align=["c", "l", "l", "c"], hl_rows=(1, 2))
