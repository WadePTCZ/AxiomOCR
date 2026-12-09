"""第 21 節：Phase 20（2026-12-05 ～ 12-09）—— 台灣發票收據 15 張、Phase 19「下一步」的實驗（地址行排序器、更多訓練資料、
key 分類器、明細表、LiLT ＋ XLM-R）、新電腦（miniconda dev）與營養標示 OCR 後處理論文（動態中心點行聚類）的評估與實驗。
數字來源：phase20_results/eval_tw.json（台灣 15 張各版）、train_lines.json（地址 / 店名 v2）、train_keyclf.json、eval_items.json、
exp_rows.json（論文方法 A / B / C）、lilt/lilt_seller.json（LiLT）、phase19_results/compare_*.json（成對比較）。
沒有彙整成 JSON 的數字（key 分類器接進配對的前後、錨點單獨的明細、WildReceipt 明細、rowloss 分析）取自 findings §2v 與
progress.md 的 Phase 20 紀錄，在下方以常數記錄。"""
import json
from math import comb

from deck_lib import *          # noqa: F401,F403
from build_phase17 import pc, pv
from build_phase18_19 import _section, _box, _p, _pm, _ci

PROJ = ROOT.parent
P19, P20 = PROJ / "phase19_results", PROJ / "phase20_results"
DS_ZH = {"SROIE": "SROIE", "WildReceipt": "WildReceipt", "FATURA": "FATURA", "CORD": "CORD", "VAT": "增值税发票"}
# progress.md（117）：配對（OCR 模式的值的區域對；CORD dev 是 GT 框模式）加 key 分類器前 → 後
KV_CLF = [("CORD test", 0.765, 0.806), ("CORD dev（保留：沒用來訓練）", 0.759, 0.791), ("WildReceipt test", 0.818, 0.826),
          ("增值税发票（中文不用分類器）", 0.954, 0.954)]
# progress.md（119）：items_anchor 單獨（還沒接進 schema）在 CORD test 的品名找到 / 品名 ＋ 金額、預測項數
ITEMS_ANCHOR_ALONE = (0.733, 0.653, 237)
# findings §2v「明細：schema 的接法」：WildReceipt test（錨點規則從沒看過）P0 → P3：(原本, 之後, 變好, 變壞)
ITEMS_WR = {"name": (0.515, 0.621, 268, 15), "name_amount": (0.387, 0.502, 284, 11)}
# findings §2v rowloss.py（α = 0.4）：(資料集, 變壞的配對, |Δcy| / H̄ 中位數, 超過 T 的比例, 水平距離 / 頁寬 中位數)
ROWLOSS = [("WildReceipt", 40, 0.46, "34 / 40", 0.41), ("CORD", 21, 0.48, "20 / 21", 0.52)]
# Phase 19 定案的固定欄位正確率（findings §2u / regress 紀錄；CORD、增值税发票在 Phase 20 沒有改變）
SLOT_P19 = {"SROIE": 0.6954, "WildReceipt": 0.6782, "FATURA": 0.9729, "CORD": 0.9064, "VAT": 0.9767}
TW_TAGS = [("Phase 19", "base_p19_n2"), ("v1", "v1_lexicon"), ("v2", "v2_fixes"), ("v3", "v3_fixes"), ("v4", "v4_fixes"),
           ("v5", "v5_fixes"), ("v6", "v6_lexicon"), ("v7", "v7_timecomp"), ("v8", "v8_lexicon2")]


def _j(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _mcn(worse, better):
    """McNemar 精確檢定（雙尾）：p = min(1, 2·P(Bin(n, 0.5) ≤ min(b, c)))，n = b + c。"""
    n = worse + better
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(worse, better) + 1)) / 2 ** n)


def part_p20(D, S):
    TW = _j(P20 / "eval_tw.json") or {}
    TL = _j(P20 / "train_lines.json") or {}
    KC = _j(P20 / "train_keyclf.json") or {}
    EI = _j(P20 / "eval_items.json") or {}
    EX = _j(P20 / "exp_rows.json") or {}
    LI = _j(P20 / "lilt" / "lilt_seller.json") or {}
    # Phase 19 定案 → Phase 20 最終（含 LiLT 店名；沒有檔案時用不含 LiLT 的 Phase 20）
    C20 = _j(P19 / "compare_E4_KVconf_SELLER_DEC_vs_E4_KVconf_SELLER_P20LILT.json") or \
        _j(P19 / "compare_E4_KVconf_SELLER_DEC_vs_E4_KVconf_SELLER_P20.json") or {}
    # Phase 20（梯度提升樹店名）→ ＋ LiLT 店名：最終設定（預設、CPU、fp16 權重）的回歸；沒有時用 GPU fp32 的實驗
    CLI = _j(P19 / "compare_E4_KVconf_SELLER_P20_vs_E4_KVconf_SELLER_P20LILT.json") or \
        _j(P19 / "compare_E4_KVconf_SELLER_P20FINAL_vs_E4_KVconf_SELLER_LILT.json") or {}

    _section(D, "21", "Phase 20：台灣單據與下一步實驗", "Phase 20：台灣發票收據 15 張、下一步實驗、營養標示論文（零 VLM）",
             "使用者要求（2026-12-05、12-09）：更新簡報、做「下一步」實驗、台灣發票收據 15 張；新電腦（miniconda dev）、營養標示 OCR 後處理論文",
             ["要求、新電腦環境、資料的角色", "台灣 15 張：GT、v1 → v8、剩下的錯", "地址行排序器、更多訓練資料、key 分類器",
              "明細表：以金額為錨點、接進 schema", "LiLT ＋ XLM-R vs 梯度提升樹（店名行）", "營養標示論文：方法、評估、實驗", "Phase 20 合計"],
             notes="Phase 20 回應使用者兩次的要求。2026-12-05：更新簡報（Phase 18、19 各一節）、依 Phase 19 簡報的「下一步」開始實驗、"
                   "以及使用者收集的 15 張台灣常見發票收據（大多是系統沒處理過的車票與乘車證明）。2026-12-09：換了新電腦，套件一律裝進 miniconda 的 dev 環境；"
                   "並閱讀一篇營養標示 OCR 後處理的碩士論文，評估可行就用它的方法做實驗。這一節依序說明：要求、新環境與資料的角色；台灣 15 張的 GT、"
                   "v1 到 v8 的改進與剩下的錯；下一步實驗（地址行排序器、更多訓練資料、key 分類器、明細表、LiLT）；論文的方法、評估與三組實驗；最後是合計。"
                   "全部是零 VLM（E5 的決策模型與 E6 的 OCRia-1 都不用）。")

    # ---------------------------------------------------------------- 1 要求、新環境、資料角色
    s = S("要求與新電腦環境；資料的角色如實標示", "21", tag="原創",
          notes="左邊是使用者兩次的要求與解讀。台灣 15 張沒有標註，所以先由子代理看圖轉錄 GT（標出不確定的字），再量 Phase 19 的系統、看錯誤、改、再量；"
                "因為規則是看著這 15 張改的，它們和師大 10 張一樣是開發集，數字只代表「在看過的單據上能做到多少」。"
                "右上是新電腦：dev 環境原本就有 Python 3.12.16 與 torch 2.15.0（CUDA 13.4），其餘套件照 webapp\\requirements-lock.txt 以 --no-deps 安裝（Paddle 用 CPU 版 3.3.1，"
                "與舊電腦的 py312 同一組合）。安裝後遇到 DLL 衝突：paddle 內附 2019 年版的 libiomp5md.dll，先 import paddle 再 import torch 時，torch 的 shm.dll 找不到程序"
                "（WinError 127）；把 dev 環境裡 paddle 的這個檔換成 torch 附的 2026 年版（原檔保留 .2019bak）後兩種順序都可以。這只改 dev 環境，部署包有自己的 runtime，不受影響。"
                "驗證：台鐵車票重跑整條管線，41 行 OCR 與舊電腦的快取完全相同；用快取重算師大 137 / 160、5 個資料集的固定欄位與 Phase 20 前完全相同。"
                "Phase 17 的快取存的是舊電腦的絕對路徑，評分腳本加了路徑轉換（不影響數字）；server_ctl.ps1、start_server.bat 也改成優先用 dev 環境。"
                "右下是各資料在 Phase 20 的角色：乾淨的測試仍只有 FATURA 的 10 個測試版型；WildReceipt test 對明細的錨點規則是沒看過的資料，所以當保留測試。")
    rect(s, 0.55, 1.3, 5.0, 5.62, fill=LIGHT, line=LINE)
    text(s, 0.7, 1.36, 4.7, 0.36, "使用者的要求", size=13, bold=True, color=NAVY)
    text(s, 0.7, 1.74, 4.7, 2.7, bullets([
        "12-05：更新簡報（Phase 18、19 各一節）",
        "依 Phase 19 的「下一步」開始實驗：地址排序器、更多訓練資料、key 分類器、LiLT、明細表",
        "{{台灣發票收據 15 張}}（沒有標註）：高鐵、台鐵、捷運、客運、計程車、郵局、統一發票、收據、日本乘車證明",
        "12-09：新電腦 → 套件一律裝進 miniconda 的 dev 環境",
        "讀{{營養標示 OCR 後處理論文}}，評估可行就用它的方法實驗"], size=11), space=3)
    text(s, 0.7, 4.2, 4.7, 0.36, "解讀", size=13, bold=True, color=NAVY)
    text(s, 0.7, 4.58, 4.7, 2.2, bullets([
        "台灣 15 張：建 GT → 量 Phase 19 的系統 → 看錯誤、改 → 再量；調過規則後就是{{開發集}}",
        "每個方法都做成對比較（McNemar）；師大與 5 個資料集每一步回歸",
        "零 VLM：E5、E6 都不用；LiLT 只吃文字 ＋ 框，算零 VLM"], size=11), space=3)
    _box(s, 5.75, 1.3, 7.0, 2.5, "新電腦環境（2026-12-09）", [
        "D:\\miniconda3\\envs\\dev：Python 3.12.16、torch 2.15.0（原本就有）＋ requirements-lock（Paddle CPU 3.3.1，與舊的 py312 相同）",
        "{{DLL 衝突}}：paddle 附 2019 年版 libiomp5md.dll → 先 import paddle 再 import torch 時 WinError 127 → 換成 torch 附的版本（只改 dev）",
        "驗證：台鐵車票整條管線重跑，41 行 OCR 與舊電腦的快取完全相同；師大 137 / 160 與 5 個資料集的固定欄位都重現",
        "快取存的是舊電腦的絕對路徑 → 評分腳本換成本專案的 dataset\\；伺服器腳本優先用 dev"], fill=PALE_BLUE, size=10.5)
    table(s, [["資料", "Phase 20 的角色"],
              ["FATURA（10 個測試版型）", "{{測試}}：固定欄位、店名排序器（定案後才評）"],
              ["WildReceipt test", "開發（配對、店名）；明細錨點規則的{{保留測試}}"],
              ["SROIE、CORD test、增值税发票", "開發"],
              ["CORD dev", "保留驗證：key 分類器、配對（沒用來訓練）"],
              ["WildReceipt train、FATURA 訓練版型", "訓練：店名 / 地址排序器、key 分類器、LiLT"],
              ["台灣 15 張、師大 10 張", "開發（規則看著它們改）→ 如實標示"]],
          5.75, 3.95, 7.0, col_w=[2.9, 4.1], size=10.5, row_h=0.42, align=["l", "l"])

    # ---------------------------------------------------------------- 2 台灣 15 張：GT 與 v1 → v8
    tw = [(lab, TW.get(tag)) for lab, tag in TW_TAGS if TW.get(tag)]
    s = S("台灣 15 張：key → value 配對 22.9% → 75.0%（開發集）", "21", tag="原創",
          notes="GT 由子代理看圖轉錄（每張印出來的 key → value，與核銷固定欄位），不確定的字有標註；共 144 組值不是空的配對、108 個固定欄位。"
                "配對算對的條件：我們的某一組配對，key 與 GT 的 key 相似（rapidfuzz ratio ≥ 70，去掉空白與冒號），而且值相同"
                "（正規化後相同、互相包含且長度差 ≤ 20%、或金額的數值相同）；「臺 = 台」「(股) = 股份有限」不算錯，因為是同一個字或公司名的法定簡寫。"
                "固定欄位與 schema 的欄位比（日期、總計、賣方 / 統編、發票 / 單號、時間、買受人、起訖站、車次、座位…）。"
                "基準是用 Phase 19 的程式（output\\webapp）在同一把尺下重算：配對 33 / 144 = 22.9%、固定欄位 37 / 108 = 34.3%；"
                "Phase 19 沒有起訖站、車次、座位這些欄位，所以算沒找到。v1 到 v8 每一版都是看這 15 張的錯誤改的，所以是開發集的數字。"
                "v8：key 找到 86.1%、值在整頁 OCR 的某一行裡讀得到 84.7%，配對 75.0% 已經接近「讀得到」的上限。"
                "右表是每張的前後；日本乘車證明是日文，GT 沒有配對（只有 4 個欄位）。")
    if tw:
        cats = [lab for lab, _ in tw]
        bar_chart(s, 0.55, 1.3, 6.9, 3.35, cats,
                  [("key → value 配對（144 組）", [round(r["pair_ok"] * 100, 1) for _, r in tw]),
                   ("核銷固定欄位（108 個）", [round(r["field_ok"] * 100, 1) for _, r in tw])],
                  [NAVY, SEAL], vmin=0, vmax=100, fmt='0', label_size=9, gap=50, overlap=-5)
    v8 = TW.get("v8_lexicon2") or {}
    text(s, 0.55, 4.75, 6.9, 2.2, bullets([
        "GT：子代理看圖轉錄（標出不確定的字）→ 144 組「印出來的 key → value」＋ 108 個核銷欄位",
        "配對算對：key 相似（ratio ≥ 70）而且值相同（正規化、互相包含且長度差 ≤ 20%、或金額數值相同）；「臺 = 台」「(股) = 股份有限」",
        "基準：Phase 19 的程式在同一把尺下重算；Phase 19 沒有起訖站 / 車次 / 座位欄位 → 算沒找到",
        f"v8：key 找到 {pc(v8.get('pair_key_found'))}、值在 OCR 裡讀得到 {pc(v8.get('pair_value_readable'))} → 配對 {pc(v8.get('pair_ok'))} 已接近上限"],
        size=10.5), space=3)
    b0 = (TW.get("base_p19_n2") or {}).get("per_doc") or {}
    b8 = v8.get("per_doc") or {}
    rows = [["文件", "配對\nP19 → v8", "欄位\nP19 → v8"]]
    for d, r in b8.items():
        r0 = b0.get(d) or {}
        pr = "—" if not r.get("pairs") else f"{r0.get('pair_ok', 0)} → {r['pair_ok']} / {r['pairs']}"
        rows.append([d, pr, f"{r0.get('field_ok', 0)} → {r['field_ok']} / {r['fields']}"])
    if b8:
        n_p, n_f = sum(r.get("pairs") or 0 for r in b8.values()), sum(r["fields"] for r in b8.values())
        rows.append(["合計", f"{{{{{sum(r.get('pair_ok') or 0 for r in b0.values())} → {sum(r.get('pair_ok') or 0 for r in b8.values())} / {n_p}}}}}",
                     f"{{{{{sum(r.get('field_ok') or 0 for r in b0.values())} → {sum(r['field_ok'] for r in b8.values())} / {n_f}}}}}"])
    tb = table(s, rows, 7.65, 1.3, 5.1, col_w=[2.5, 1.3, 1.3], size=9.5, row_h=0.3, align=["l", "c", "c"])
    tb.table.rows[0].height = Inches(0.45)

    # ---------------------------------------------------------------- 3 台灣：改了什麼、剩下的錯
    def tv(tag):
        r = TW.get(tag) or {}
        return (f"{round(r['pair_ok'] * 144)} / 144" if r else "—"), (f"{round(r['field_ok'] * 108)} / 108" if r else "—")
    s = S("台灣單據：每一版改了什麼、剩下的錯", "21", tag="原創＋引用", refs=(122,),
          notes="每一版都只改規則（kv_link 的 key 詞庫與配對、schema 的欄位規則），沒有訓練。v3 的「單位退避」借自營養標示論文：項目名讀壞時，用值本身的單位推回欄位；"
                "台灣車票很多值根本沒有 key（NT$700、10車37號、128次、14:17開、臺南 → 嘉義），所以用金額符號、「車 / 號」「次」「開」與站名表推欄位。"
                "雙語說明行指高鐵票背面「Ticket Price 票價」這類中英對照的說明文字，不能當成 key。"
                "剩下的錯：v8 還錯 36 組配對，其中值在 OCR 裡讀得到的只剩 15 組，多半是 key 本身讀錯（金 → 全、統一編號 → 統一編就、單價 → 早價）；"
                "其餘是手寫、勾選框（高鐵乘車證明的票種勾選），以及三聯式是低解析度的掃描，OCR 幾乎全錯，要從 OCR 那一層改，不是配對。"
                "右下是回歸時發現並修正的錯：國字大寫金額變成合法金額後，增值税发票 24 個「价税合计(大写)」改配到「叁仟…圆整」（GT 是阿拉伯數字的金額），"
                "值的區域對 95.4% → 89.2%；國字金額的邊分數減 0.3、只當備援後回到 95.4%，台灣收據的「合計新臺幣 → 捌百捌拾元整」不受影響（旁邊沒有數字）。"
                "統編欄的字元集讓所有軌把「2019.12.03」正規化成 20191203，剛好通過統編檢查碼，高鐵乘車證明因此多了假的賣方統編；改成日期的 8 碼不當統編。"
                "v7 的「時間 key 的值前面同一行的日期也算」讓 WildReceipt 的 time 值的文字對 74.6% → 69.5%（3 / 59 組）："
                "WildReceipt 把同一格的日期另外標，台灣 GT 記印出來的值，兩種標註慣例不同；區域對與固定欄位不受影響，保留並記錄，日期 key 不做這個組合。")
    vers = [("v1", "v1_lexicon", "台灣車票 / 乘車證明的 key 詞庫第一版（起訖站、乘車日期、車次、座位、票價、票號…）"),
            ("v2", "v2_fixes", "詞庫擴充 ＋「交通票證」文件類別"),
            ("v3", "v3_fixes", "雙語說明行不當 key、日期時間拆開、表頭 → 第一格、手寫值在標籤右上方、{{單位退避}}（NT$ → 票價、X車Y號 → 座位、票號、站名）、運輸業者 → 賣方"),
            ("v4", "v4_fixes", "說明行可和 key 框重疊、「為 / 是 / 之」開頭是句子、「發行」左邊的日期 → 日期"),
            ("v5", "v5_fixes", "國字金額只當備援；「啟程站 / 時間」的站名 ＋ 日期 ＋ 時間一起"),
            ("v6", "v6_lexicon", "「第 N 號」→ 單號、「茲證明」→ 買受人、「本日確經購買」；「中華民國」後接 NNN 年時第 4 字可讀錯"),
            ("v7", "v7_timecomp", "時間 key 的值前面同一行的日期也算（「上車(Start): 2022-04-10 12:27」）"),
            ("v8", "v8_lexicon2", "「付款方式：現金」、「手機電子票證」不是電話、「營利事業名稱」整個是 key、付款 / 購票 / 消費日期")]
    rows = [["版本", "配對", "固定欄位", "改了什麼（只改規則，沒有訓練）"]]
    for v, tag, what in vers:
        a, b = tv(tag)
        rows.append([v, a, b, what])
    tb = table(s, rows, 0.55, 1.3, 12.2, col_w=[0.6, 1.0, 1.0, 9.6], size=9.5, row_h=0.33, align=["c", "c", "c", "l"], hl_rows=(3,))
    _box(s, 0.55, 4.6, 5.95, 2.35, "剩下的錯（v8：配對還錯 36 組）", [
        "值在 OCR 裡讀得到的只剩 15 組：多半是 {{key 本身讀錯}}（金 → 全、統一編號 → 統一編就、單價 → 早價）",
        "手寫、勾選框（高鐵乘車證明的票種）；三聯式是低解析度掃描（OCR 幾乎全錯）",
        "→ 要從 OCR 那一層改，不是配對；日本乘車證明（日文）欄位 1 / 4"], size=11.5)
    _box(s, 6.75, 4.6, 6.0, 2.35, "回歸時發現並修正（如實記錄）", [
        "國字金額變合法 → 增值税发票 24 個「价税合计(大写)」配到「叁仟…圆整」：95.4 → 89.2% → 只當備援（−0.3）→ 95.4%",
        "統編欄把「2019.12.03」正規化成 20191203（通過檢查碼）→ 假的賣方統編 → 日期的 8 碼不當統編",
        "標註慣例：v7 讓 WildReceipt 的 time 文字對 74.6 → 69.5%（同格的日期另外標）→ 保留並記錄"],
         fill=PALE_RED, head_col=SEAL, size=11)

    # ---------------------------------------------------------------- 4 地址行排序器、更多訓練資料
    ev = TL.get("eval") or {}
    trn = TL.get("train") or {}
    s = S("地址行排序器（只補空的）與更多訓練資料", "21", tag="原創",
          notes="地址是 Phase 19 之後最弱的固定欄位（SROIE 48%、WildReceipt 23%）。做法同店名：每一行算特徵（同店名的特徵，加上地址線索：路名、郵遞區號、"
                "5 位數字、路 / 街 / 號、與店名行的相對位置），梯度提升樹打分，先選最像地址的一行 ℓ̂，再往上下延伸：相鄰的行分數 ≥ 最高分的一半、"
                "行距 < 1.5 行高就併入，合併成一段地址。評分：完全相同（eval_foreign.match）與相似度 ≥ 0.8。"
                "排序器選對行的比例很高（相似 93–100%），但字串組合（換行、標點、行的取捨）和 GT 不完全相同，完全相同的比例在 SROIE 比規則低；"
                "規則找到的地址格式比較準，所以排序器只在規則沒找到時補（schema._apply_addr_ranker）。接進固定欄位後（Phase 19 定案 → Phase 20 的成對比較），"
                "SROIE 地址 +15、WildReceipt 地址 +75，沒有變壞。"
                "更多訓練資料：WildReceipt train 與 FATURA 40 個訓練版型 × 25 張跑整頁 OCR（E1），店名的訓練文件從 Phase 19 的 302 份增加到 1,480 份。"
                "重訓的店名排序器 v2：SROIE 56.1 → 54.0%、WildReceipt 72.0 → 74.8%、FATURA 98.6 → 98.4%，平均打平，所以維持 v1。"
                "手工特徵的樹在更多資料下沒有變好，這是後面改試 LiLT 的理由之一。")
    text(s, 0.55, 1.3, 6.0, 0.34, "做法：同店名的行排序器，再上下延伸", size=12.5, bold=True, color=NAVY)
    text(s, 0.55, 1.66, 6.0, 1.15, bullets([
        "特徵：店名的特徵 ＋ 地址線索（路名、郵遞區號、5 位數字、路 / 街 / 號…）＋ 與店名行的相對位置",
        "梯度提升樹 f 選出最像地址的一行 ℓ̂，再往上下延伸相鄰的行 j："], size=11), space=2)
    eq(s, r"\hat{\ell}=\arg\max_{\ell} f(\phi(\ell)),\quad j\ \mathrm{merged}\ \Leftrightarrow\ p_j\geq\frac{1}{2}\,p_{\hat{\ell}}\ \wedge\ g_j<1.5\,h", 0.6, 2.85, fs=15)
    text(s, 0.55, 3.55, 6.0, 0.5, "p_j：第 j 行的分數；g_j：與已併入區塊的行距；h：行高的中位數", size=10.5, color=SLATE)
    rows = [["資料集（份數）", "規則\n完全相同", "排序器\n完全相同", "排序器\n相似 ≥ 0.8"]]
    for ds in ("SROIE", "WildReceipt"):
        e = ev.get(ds) or {}
        if e:
            rows.append([f"{ds}（{e['n']['addr']}）", pc(e["addr_schema"]), pc(e["addr_model"]), f"{{{{{pc(e['addr_model_soft'])}}}}}"])
    tb = table(s, rows, 0.55, 4.05, 6.0, col_w=[2.1, 1.3, 1.3, 1.3], size=10.5, row_h=0.4, align=["l", "c", "c", "c"])
    tb.table.rows[0].height = Inches(0.55)
    gs = "、".join(f"{DS_ZH[d]} 地址 {'+'}{(C20[d].get('by_slot(壞,好)') or {}).get('seller_addr', [0, 0])[1]} / "
                   f"−{(C20[d].get('by_slot(壞,好)') or {}).get('seller_addr', [0, 0])[0]}" for d in ("SROIE", "WildReceipt") if d in C20)
    text(s, 0.55, 5.58, 6.0, 1.4, bullets([
        "選對行幾乎都對，差在字串的組合（換行、標點）；規則找到的格式較準",
        "→ {{只在規則沒找到時補}}（schema._apply_addr_ranker）",
        "接進固定欄位（成對）：" + (gs or "—")], size=11), space=3)
    text(s, 6.85, 1.3, 5.9, 0.34, "更多訓練資料：店名排序器 v2", size=12.5, bold=True, color=NAVY)
    ntr = "、".join(f"{k} {v}" for k, v in (trn.get("seller") or {}).items())
    nad = "、".join(f"{k} {v}" for k, v in (trn.get("addr") or {}).items())
    text(s, 6.85, 1.66, 5.9, 1.6, bullets([
        "WildReceipt train、FATURA 40 個訓練版型 × 25 張 → 整頁 OCR（E1）",
        f"訓練文件：店名 {ntr}（Phase 19 只有 302 份）；地址 {nad}",
        "與評測文件、FATURA 的 10 個測試版型都不重疊"], size=11), space=3)
    rows = [["資料集", "v1（Phase 19）", "v2（更多資料）"]]
    for ds in ("SROIE", "WildReceipt", "FATURA"):
        e = ev.get(ds) or {}
        if e:
            rows.append([ds + ("（測試版型）" if ds == "FATURA" else ""), f"{{{{{pc(e['seller_old'])}}}}}", pc(e["seller_new"])])
    table(s, rows, 6.85, 3.4, 5.9, col_w=[2.5, 1.7, 1.7], size=10.5, row_h=0.4, align=["l", "c", "c"])
    r = rect(s, 6.85, 5.25, 5.9, 1.2, fill=PALE_BLUE, line=LINE)
    shape_text(r, "平均打平（SROIE −2.1、WildReceipt +2.8、FATURA −0.2 pp）→ {{維持 v1}}\n"
                  "手工特徵的樹在更多資料下沒有變好 → 改試 LiLT（後面）", size=12, align="l")

    # ---------------------------------------------------------------- 5 key 分類器
    cd = KC.get("cord_dev") or {}
    s = S("key 分類器：規則詞庫找不到的 key（長尾）", "21", tag="原創",
          notes="規則詞庫（正規表示式）認得常見的 key，但店家用語有長尾，例如 TOTAAL、AMT DUE、NETTO。key 分類器只在詞庫找不到 key 時使用："
                "一行開頭的英文字（數字與幣別符號之前）交給分類器，判斷是不是 key、是哪一種欄位。"
                "訓練資料：WildReceipt train（*_key 類別對應到欄位，值與 Others 當非 key）＋ CORD train（is_key 的字依該行的類別，其他字當非 key）；"
                f"共 {KC.get('n_train', 0):,} 筆，其中 key {KC.get('n_keys', 0):,} 筆。文字先做 NFKC、轉大寫、去掉空白（WildReceipt 的標註沒有空白，OCR 有）。"
                "特徵是字元 1–4-gram 的 TF-IDF 向量 φ(x)，模型是多類別邏輯迴歸：P(y = k | x) = exp(w_kᵀφ(x) + b_k) / Σ_j exp(w_jᵀφ(x) + b_j)，"
                "w_k、b_k 是類別 k 的權重與偏差；最大機率 ≥ 0.6 而且不是「非 key」才算 key。中文 key 不用分類器（訓練資料是英文 / 印尼文收據）。"
                "保留驗證用 CORD dev（沒有用來訓練）：分類正確率 96.2%、key 的類別對 94.4%、非 key 判對 97.3%。"
                "接進配對後，OCR 模式的值的區域對：CORD test 76.5 → 80.6%、CORD dev（GT 框模式，保留）75.9 → 79.1%、WildReceipt 81.8 → 82.6%，"
                "增值税发票不變。CORD dev 的進步與 CORD test 差不多，表示不是只對看過的資料有效。")
    text(s, 0.55, 1.3, 6.0, 0.34, "做法", size=12.5, bold=True, color=NAVY)
    text(s, 0.55, 1.66, 6.0, 2.3, bullets([
        "只在{{詞庫找不到 key}} 時用：一行開頭的英文字（數字 / 幣別之前）→ 是不是 key、是哪一種",
        f"訓練：WildReceipt train（*_key → 欄位）＋ CORD train（is_key）；{KC.get('n_train', 0):,} 筆（key {KC.get('n_keys', 0):,}）",
        "特徵 φ(x)：字元 1–4-gram 的 TF-IDF（NFKC、大寫、去空白）→ 多類別邏輯迴歸",
        "中文 key 不用（訓練資料是英文 / 印尼文收據）"], size=11), space=3)
    eq(s, r"P(y=k\,|\,x)=\frac{\exp(w_k^{\top}\phi(x)+b_k)}{\sum_{j}\exp(w_j^{\top}\phi(x)+b_j)}", 0.6, 3.75, fs=17)
    text(s, 0.55, 4.7, 6.0, 1.95, bullets([
        "k：欄位類別（總計、小計、稅、日期、電話…）或「非 key」；w_k、b_k：類別 k 的權重、偏差",
        "max_k P ≥ 0.6 而且 k ≠ 非 key → 當成 key，再交給配對（方法一的幾何規則）"], size=10.5), space=3)
    text(s, 6.85, 1.3, 5.9, 0.34, "保留驗證：CORD dev（沒用來訓練）", size=12.5, bold=True, color=NAVY)
    table(s, [["分類正確率", "key 的類別對", "非 key 判對"],
              [pc(cd.get("acc")), f"{{{{{pc(cd.get('key_recall'))}}}}}", pc(cd.get("nonkey_ok"))]],
          6.85, 1.7, 5.9, col_w=[1.95, 1.95, 2.0], size=12, row_h=0.45, align=["c", "c", "c"])
    text(s, 6.85, 2.85, 5.9, 0.34, "接進配對：值的區域對（加分類器前 → 後）", size=12.5, bold=True, color=NAVY)
    rows = [["資料集", "前", "後"]] + [[n, pc(a), f"{{{{{pc(b)}}}}}" if b > a else pc(b)] for n, a, b in KV_CLF]
    table(s, rows, 6.85, 3.25, 5.9, col_w=[3.5, 1.2, 1.2], size=11, row_h=0.42, align=["l", "c", "c"])
    text(s, 6.85, 5.5, 5.9, 1.4, bullets([
        "CORD dev（保留）+3.2 pp ≈ CORD test +4.1 pp → 不是只對看過的資料有效",
        "CORD dev 是 GT 框模式（沒有 OCR 快取）；其他是 OCR 模式"], size=10.5), space=3)

    # ---------------------------------------------------------------- 6 明細表
    it = {k: EI.get(k) or {} for k in ("base", "p20_clf0", "p20_final")}
    s = S("明細表：沒有格線的收據，以金額為錨點組出品項", "21", tag="原創",
          notes="台灣表單的明細靠格線切儲存格（layout.py）；沒有格線的收據幾乎抽不到：CORD test 251 項只抽到 31 項，品名找到 8.8%。"
                "items_anchor.py 以金額為錨點：(1) OCR 行依高度分成列（垂直重疊 ≥ 0.5 或中心差 ≤ 0.6 行高）；(2) 錨點列 = 右邊是金額、而且不是小計 / 稅 / 總計 / 付款 / 折扣 / "
                "服務費 / 件數那類 key 的列，第一個總計類的列之後就停；(3) 品名 = 錨點列裡金額左邊的文字，那一列如果只剩「2 x 15.000」，品名在上一列；"
                "(4) 數量取「2 x」「x2」或列首的小整數，一列有兩個金額時是單價與金額，並檢查數量 q × 單價 u = 金額 a。"
                "錨點單獨在 CORD test：預測 31 → 237 項、品名找到 8.8 → 73.3%、品名 ＋ 金額 5.6 → 65.3%。"
                "接進 schema 時原本只在國外單據、表格少於 2 項時用錨點（P0），只有 65.7%：3 份被分到「其他」類別、3 份表格有 ≥ 2 項就不用錨點。"
                "改成 P3：國外或「其他」類別，錨點組出的項數比表格多就用錨點 → CORD 74.1%（+22 / −1）、品名 ＋ 金額 65.7%（+18 / −0）。"
                "P3 是看了 CORD 的結果才改的，所以另外用 WildReceipt test 確認：錨點規則從沒看過 WildReceipt，GT 是 Prod_item_value 加同一列的 Prod_price_value；"
                "品名 51.5 → 62.1%（+268 / −15，McNemar p = 4 × 10⁻⁶¹）、品名 ＋ 金額 38.7 → 50.2%（+284 / −11）。"
                "評分：GT 的每一項，預測裡有沒有品名相同（正規化後）的一項；品名 ＋ 金額 要金額也相同。精確度 = 預測的品項裡品名對的比例。")
    steps = [("① 分列", "垂直重疊 ≥ 0.5\n或中心差 ≤ 0.6 行高"), ("② 錨點列", "右邊是金額、不是小計 / 稅 /\n總計類；總計之後就停"),
             ("③ 品名", "金額左邊的文字；只剩\n「2 x 15.000」→ 上一列"), ("④ 數量 × 單價", "「2 x」「x2」或列首整數\n兩個金額 → 檢查 q·u = a")]
    sw, sg = 2.75, (12.2 - 4 * 2.75) / 3
    for i, (h, d) in enumerate(steps):
        x = 0.55 + i * (sw + sg)
        r = rect(s, x, 1.3, sw, 1.05, fill=PALE_BLUE if i < 3 else PALE_RED, line=LINE)
        shape_text(r, f"**{h}**\n{d}", size=10.5)
        if i < len(steps) - 1:
            a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + sw + 0.06), Inches(1.72), Inches(sg - 0.12), Inches(0.22))
            a.fill.solid(); a.fill.fore_color.rgb = rgb("A0AEC0"); a.line.fill.background()
    n_gt = it["base"].get("gt_items", 251)
    rows = [["設定（CORD test，GT {} 項）".format(n_gt), "預測項數", "品名找到", "品名 ＋ 金額", "成對（＋ / −）"],
            ["Phase 19：只有格線表格", str(it["base"].get("pred_items", "—")), pc(it["base"].get("name_found")), pc(it["base"].get("name_and_amount")), "—"],
            ["錨點單獨（還沒接進 schema）", str(ITEMS_ANCHOR_ALONE[2]), pc(ITEMS_ANCHOR_ALONE[0]), pc(ITEMS_ANCHOR_ALONE[1]), "—"],
            ["接進 schema P0：國外、表格 < 2 項才用", str(it["p20_clf0"].get("pred_items", "—")), pc(it["p20_clf0"].get("name_found")),
             pc(it["p20_clf0"].get("name_and_amount")), "—"],
            ["P3：國外或「其他」，錨點項數比表格多就用", str(it["p20_final"].get("pred_items", "—")), f"{{{{{pc(it['p20_final'].get('name_found'))}}}}}",
             f"{{{{{pc(it['p20_final'].get('name_and_amount'))}}}}}", "品名 +22 / −1；品名 ＋ 金額 +18 / −0"]]
    tb = table(s, rows, 0.55, 2.6, 12.2, col_w=[4.3, 1.2, 1.3, 1.4, 4.0], size=10.5, row_h=0.4, align=["l", "c", "c", "c", "c"])
    wn, wa = ITEMS_WR["name"], ITEMS_WR["name_amount"]
    rows = [["保留測試：WildReceipt test（錨點規則從沒看過）", "P0 → P3", "變好 / 變壞", "McNemar p"],
            ["品名找到", f"{pc(wn[0])} → {{{{{pc(wn[1])}}}}}", f"+{wn[2]} / −{wn[3]}", pv(_mcn(wn[3], wn[2]))],
            ["品名 ＋ 金額（同一列的 Prod_price_value）", f"{pc(wa[0])} → {{{{{pc(wa[1])}}}}}", f"+{wa[2]} / −{wa[3]}", pv(_mcn(wa[3], wa[2]))]]
    table(s, rows, 0.55, 4.85, 7.4, col_w=[3.6, 1.5, 1.3, 1.0], size=10.5, row_h=0.42, align=["l", "c", "c", "c"])
    text(s, 8.2, 4.85, 4.55, 2.1, bullets([
        "P3 是看了 CORD 才改的 → 用{{沒看過的}} WildReceipt test 確認不是過度擬合",
        f"精確度（預測的品名有多少是對的）{pc(it['p20_clf0'].get('precision_name'))} → {pc(it['p20_final'].get('precision_name'))}",
        "台灣有格線的表單照舊用 layout.py（不受影響）"], size=10.5), space=3)

    # ---------------------------------------------------------------- 7 LiLT vs 梯度提升樹
    ev = LI.get("eval") or {}
    sp = LI.get("speed") or {}
    mem = LI.get("memory_cpu_inference") or {}
    sz = LI.get("size") or {}
    s = S("LiLT ＋ XLM-R vs 梯度提升樹：沒有 key 的店名行", "21", tag="原創＋引用", refs=(119, 123, 41),
          notes="同樣的候選行（seller_rank.candidates）、同樣的標籤（與 GT 店名最像的一行，相似度 ≥ 80）、同樣的訓練文件（SROIE 100 / WildReceipt 780 / FATURA 600）"
                "與評測文件，逐份成對比較。LiLT 用 nielsr/lilt-xlm-roberta-base（MIT；XLM-R base 也是 MIT），只吃 OCR 的字與框、不看影像，所以是零 VLM；"
                "LayoutXLM 是非商業授權，沒有用。做成 token 分類：店名那一行的每個 token 標 1，其他標 0；每個候選行 ℓ 的分數 s(ℓ) 是它的 token 屬於店名的機率平均，"
                "取分數最高的一行，和梯度提升樹一樣只回傳一行，所以字串比較是公平的。超參數事先固定（5 個 epoch、學習率 5×10⁻⁵、batch 8、最長 512 token），"
                "報告最後一個 epoch，沒有用評測集挑模型。"
                "結果：LiLT 在三個資料集都 ≥ 兩個梯度提升樹；合計對 v1 +71 / −17（p = 5 × 10⁻⁹）。v2 是同樣訓練資料的梯度提升樹（真正的同資料對手）。"
                "注意 FATURA：v1 的 26 個錯全部來自 2 個版型（T12 24 份、T25 2 份），同版型的文件彼此相關，所以 p 值高估了證據，實際上是「多修好 2 個版面」。"
                "SROIE 的 220 個錯裡有 202 個是頁上沒有任何一行與 GT 完全相同（OCR 錯字、店名跨兩行），任何選行方法都救不回。"
                "成本：2.84 億參數（68% 是 25 萬字的詞表），fp32 1.13 GB（fp16 約 0.57 GB），載入後記憶體 2.1 GB；"
                "CPU（14 執行緒）每頁 115 ms、GPU 20–31 ms；梯度提升樹 0.55 MB、每頁 5 ms（另外 17.6 ms 是配對，本來就要算）。"
                "訓練在 RTX 5060 Ti 上 165 秒（VRAM 峰值 5.7 GB）。下方是接進整條管線（E4 固定欄位）後的成對比較：變好、變壞全部在店名欄位；"
                "最後的設定（預設開、CPU、fp16 權重）重跑一次，結果與 GPU fp32 的實驗完全相同。部署：SELLER_MODEL=lilt 是預設，沒有模型檔或載入失敗時用梯度提升樹；"
                "LOW_MEM 時 LiLT 與 PaddleOCR 一起釋放，選過的行留在快取，所以 E5 / E6 之後重新抽 schema 時不會再載入（避免決策模型還在記憶體時又多 1.5 GB）。"
                "部署包實測時發現：先載入 paddle 再 import torch 會因為 paddle 內附的舊版 libiomp5md.dll 失敗（LiLT 靜默退回梯度提升樹），"
                "所以載入 PaddleOCR 之前先 import torch；部署包的 CPU 執行環境與開發環境的結果完全相同。NVIDIA 模式的網頁程序沒有 torch，店名用梯度提升樹。")
    text(s, 0.55, 1.3, 5.6, 0.34, "同樣的候選行、標籤、訓練文件、評測文件", size=12.5, bold=True, color=NAVY)
    text(s, 0.55, 1.66, 5.6, 1.6, bullets([
        "LiLT（MIT）＋ XLM-R base（MIT）：只吃 OCR 的字 ＋ 框 → {{零 VLM}}；LayoutXLM 非商業 → 不用",
        "token 分類：店名行的 token = 1；每行取平均機率 → 最高的一行",
        "超參數事先固定（5 epoch、lr 5×10⁻⁵），報告最後一個 epoch"], size=10.5), space=3)
    eq(s, r"s(\ell)=\frac{1}{|T_\ell|}\sum_{t\in T_\ell}P(y_t=1\,|\,x,b),\qquad \hat{\ell}=\arg\max_{\ell}\ s(\ell)", 0.6, 3.3, fs=15)
    text(s, 0.55, 3.95, 5.6, 0.5, "T_ℓ：第 ℓ 行的 token；x、b：整頁的字與框（0–1000 正規化）", size=10, color=SLATE)
    rows = [["店名行（n）", "梯度提升樹\nv1（原本）", "梯度提升樹\nv2（同資料）", "LiLT", "vs v1\n＋ / −", "p"]]
    for ds in ("SROIE", "WildReceipt", "FATURA", "ALL"):
        e = ev.get(ds)
        if not e:
            continue
        m = e["mcnemar_lilt_vs_v1"]
        nm = {"ALL": "合計", "FATURA": "FATURA 測試"}.get(ds, ds)
        rows.append([f"{nm}（{e['n']:,}）", pc(e["gbdt_v1"]), pc(e.get("gbdt_v2_retrained")), f"{{{{{pc(e['lilt'])}}}}}",
                     f"+{m['b_lilt_right_v1_wrong']} / −{m['c_lilt_wrong_v1_right']}", pv(m["p_exact"])])
    tb = table(s, rows, 6.35, 1.3, 6.4, col_w=[1.7, 0.95, 1.1, 0.8, 0.95, 0.9], size=10, row_h=0.38, align=["l", "c", "c", "c", "c", "c"])
    tb.table.rows[0].height = Inches(0.55)
    text(s, 6.35, 3.5, 6.4, 0.95, bullets([
        "FATURA 的 26 個全在 2 個版型（T12、T25）→ 實際是「多修好 2 個版面」，p 值高估",
        "SROIE 220 個錯有 202 個是頁上沒有任何一行與 GT 相同（OCR 錯字）→ 選行救不回"], size=10), space=2)
    cpu = ((sp.get("cpu") or {}).get("lilt") or {})
    dep = PROJ / "webapp" / "data" / "lilt_seller"          # 部署用的 fp16 資料夾（權重 ＋ tokenizer ＋ config）
    dep_b = sum(f.stat().st_size for f in dep.iterdir() if f.is_file()) if dep.exists() else 0
    rows = [["成本", "梯度提升樹 v1", "LiLT"],
            ["模型檔（含 tokenizer）", f"{sz.get('gbdt_v1_pkl_bytes', 0) / 2**20:.2f} MB",
             f"fp32 {sz.get('finetuned_total_bytes', 0) / 1e9:.2f} GB → 部署 fp16 {dep_b / 1e9:.2f} GB"],
            ["每頁時間", "CPU 5 ms（＋ 配對 17.6 ms，本來就要算）",
             f"CPU {cpu.get('threads_14', {}).get('ms_per_page_mean', 0):.0f}–{cpu.get('threads_4', {}).get('ms_per_page_mean', 0):.0f} ms；GPU 20–31 ms"],
            ["記憶體", "—", f"載入後 {mem.get('rss_after_model_load_gb', 0):.1f} GB（＋{mem.get('rss_after_model_load_gb', 0) - mem.get('rss_after_imports_gb', 0):.1f} GB）"],
            ["參數 / 訓練", "CPU 數秒", "2.84 億（68% 是詞表）；GPU 165 s"]]
    table(s, rows, 0.55, 4.6, 6.0, col_w=[1.4, 2.0, 2.6], size=10, row_h=0.4, align=["l", "c", "c"])
    if CLI:
        rows = [["接進管線（E4 固定欄位，成對）", "Phase 20 → ＋ LiLT", "＋ / −", "p"]]
        for ds in ("FATURA", "SROIE", "WildReceipt"):
            r = CLI.get(ds)
            if r:
                rows.append([DS_ZH[ds] + ("（測試）" if ds == "FATURA" else ""), f"{pc(r['acc_A'], 2)} → {{{{{pc(r['acc_B'], 2)}}}}}", _pm(r), _p(r.get("p"))])
        same = [DS_ZH[d] for d in ("CORD", "VAT") if d in CLI and CLI[d].get("A_only", 0) + CLI[d].get("B_only", 0) == 0]
        if same:
            rows.append(["、".join(same) + "、台灣 15 張", "不變", "+0 / −0", "1"])
        table(s, rows, 6.8, 4.5, 5.95, col_w=[2.3, 1.75, 1.0, 0.9], size=10, row_h=0.34, align=["l", "c", "c", "c"])
    else:
        r = rect(s, 6.8, 4.5, 5.95, 1.7, fill=LIGHT, line=LINE)
        shape_text(r, "接進管線（E4 固定欄位）的成對比較：—", size=11)
    text(s, 6.8, 6.3, 5.95, 0.65, "→ {{預設用 LiLT}}（CPU；fp16 權重 0.57 GB，2,789 份的選擇與 fp32 完全相同）；模型不在 / 載入失敗 → 梯度提升樹；"
         "LOW_MEM 時與 PaddleOCR 一起放掉", size=10, color=INK)

    # ---------------------------------------------------------------- 8 營養標示論文：方法與評估
    s = S("營養標示論文：動態中心點行聚類 ＋ 單位退避（方法與評估）", "21", tag="引用＋原創", refs=(122,),
          notes="論文：自然場景下繁體中文營養標示之強健性 OCR 後處理演算法研究（中國文化大學資工碩論，2026-06）。問題是 PaddleOCR 在沒有格線、多欄"
                "（項目 | 每份 | 每 100 公克）的營養標示上閱讀順序錯亂（N 字型、由右往左跳），項目與數值對不上。334 張實拍（反光 75、曲面 90、低光 52、模糊 70、基準 47）；"
                "PaddleOCR v5 F1 77.5%、CER 30.86%，但與順序無關的 CER（預測與答案各自把字元排序後再算）只有 16.87%，所以約 (30.86 − 16.87) / 30.86 ≈ 45% 的錯誤是排錯位置，不是看不懂。"
                "模組 1（動態中心點行聚類 ＋ X 排序）：每個框的中心 cy = (y_min + y_max) / 2；H̄ 是全圖文字框高度的平均；門檻 T = α·H̄，α = 0.4"
                "（論文的敏感度分析：0.2 太嚴，微斜的同一行被拆開；0.8 太鬆，上下兩行併在一起；固定 10–30 像素不適應拍攝距離）。框依 cy 排序，逐一與目前這一列的平均 cy 比較，"
                "差 ≤ T 就併入，否則開新列；每列再依 x_min 由左到右，得到 Z 字型順序。模組 2：同義詞 / 形近字字典（熟量 → 熱量、脂防 → 脂肪、钠 → 鈉）、"
                "互斥規則（有飽和 / 反式就不是脂肪）、單位前的 O / o / Q → 0，以及單位退避（項目名讀壞時，用大卡 / 毫克推回欄位）。"
                "結果：52 張基準集，只有行聚類時各欄位數值正確率 25–50%，加上 X 排序後普遍 > 70%（熱量每份 48 → 96%）。"
                "評估：零 VLM、免訓練、只用 OCR 框，完全符合目標；學位論文、演算法簡單，自己實作沒有授權問題。但模組 1 我們其實已經有四個版本的行分組，"
                "而且我們的 key → value 配對直接用框的幾何，不靠 OCR 的輸出順序，所以論文的「順序錯亂」在我們這裡對應的是「同一列」的門檻；"
                "可做的實驗是用論文的分群取代或輔助我們的判斷，α 掃 0.2–0.8。模組 2 的字典我們已有（知識層的形近字、簡繁、key 詞庫）；"
                "單位退避對我們是新的，用在台灣車票沒有 key 的值。")
    text(s, 0.55, 1.3, 6.1, 0.34, "問題：沒有格線的多欄表格 → OCR 的閱讀順序錯亂", size=12.5, bold=True, color=NAVY)
    text(s, 0.55, 1.66, 6.1, 1.25, bullets([
        "334 張實拍（反光 75、曲面 90、低光 52、模糊 70、基準 47）；PaddleOCR v5 F1 77.5%、CER 30.86%",
        "與順序無關的 CER 只有 16.87% → 約 {{45% 的錯是「排錯位置」}}，不是看不懂"], size=10.5), space=3)
    text(s, 0.55, 2.6, 6.1, 0.34, "模組 1：動態中心點行聚類 ＋ X 排序", size=12.5, bold=True, color=NAVY)
    eq(s, r"c_{y,i}=\frac{y_i^{\min}+y_i^{\max}}{2},\qquad \bar{H}=\frac{1}{N}\sum_{i=1}^{N}\left(y_i^{\max}-y_i^{\min}\right),\qquad T=\alpha\,\bar{H}", 0.6, 2.97, fs=14)
    eq(s, r"i\in r\ \Leftrightarrow\ \left|c_{y,i}-\bar{c}_{y,r}\right|\leq T\quad(\alpha=0.4)", 0.6, 3.67, fs=14)
    text(s, 0.55, 4.2, 6.1, 1.0, bullets([
        "c̄_y,r：目前這一列的平均中心；不符合就開新列；每列依 x_min 由左到右（Z 字型）",
        "α 的敏感度：0.2 太嚴（微斜的同一行被拆開）、0.8 太鬆（兩行併在一起）"], size=11), space=3)
    text(s, 0.55, 5.2, 6.1, 0.34, "模組 2 與結果", size=12.5, bold=True, color=NAVY)
    text(s, 0.55, 5.56, 6.1, 1.4, bullets([
        "同義詞 / 形近字字典、互斥規則、單位前 O → 0、{{單位退避}}（項目名讀壞時用大卡 / 毫克推回欄位）",
        "52 張基準集：只有行聚類 25–50% → 加 X 排序普遍 > 70%（熱量每份 48 → 96%）"], size=11), space=3)
    table(s, [["論文", "我們原本就有", "評估 / 實驗"],
              ["動態中心點行聚類\n（列平均 ＋ α·平均字高）", "4 個版本：layout、items_anchor、schema、kv_link（兩兩比 ＋ 歪斜容許）",
               "取代 / 輔助我們的判斷，α 0.2–0.8 → 實驗 A、B"],
              ["X 排序（Z 字型閱讀順序）", "配對直接用框的幾何，{{不靠 OCR 的輸出順序}}", "只在需要順序的地方 → 實驗 C（車票站名）"],
              ["同義詞 / 形近字字典\n＋ 互斥規則", "知識層的形近字（額 → 顏 / 頸 / 領）、簡繁、key 詞庫", "已有"],
              ["單位退避", "—", "{{採用}}：車票沒有 key 的值（NT$700 → 票價、10車37號 → 座位、128次 → 車次）"]],
          6.9, 1.3, 5.85, col_w=[1.75, 2.15, 1.95], size=9.5, row_h=0.62, align=["l", "l", "l"])
    r = rect(s, 6.9, 5.0, 5.85, 1.9, fill=PALE_BLUE, line=LINE)
    shape_text(r, "**可行性**：零 VLM、免訓練、只用 OCR 框 → 符合目標；學位論文、演算法簡單，自己實作沒有授權問題\n"
                  "**關鍵差異**：論文的問題是「OCR 輸出順序錯亂」；我們的配對本來就不靠輸出順序 → 要用實驗確認它對「同一列」的判斷有沒有幫助",
               size=10.5, align="l")

    # ---------------------------------------------------------------- 9 論文方法的實驗
    A = EX.get("A_kv_rows") or {}
    B = EX.get("B_items_rows") or {}
    C = EX.get("C_transport_order") or {}
    kvs = ("VAT", "WildReceipt", "CORD", "CORDdev")

    def pooled(r):
        m = r.get("mcnemar") or {}
        w, b = sum((m.get(d) or {}).get("worse", 0) for d in kvs), sum((m.get(d) or {}).get("better", 0) for d in kvs)
        return f"−{w} / +{b}，{pv(_mcn(w, b))}" if m else "—"
    s = S("論文方法的實驗：同一列的判斷不採用，閱讀順序保留", "21", tag="原創＋引用", refs=(122, 41),
          notes="三組實驗都是成對比較（同一批項目，McNemar 精確檢定：p = 2·P(Bin(b + c, 0.5) ≤ min(b, c))，b、c 是只有一方對的項目數）。"
                "A：key → value 配對的「同一列」判斷。我們的基準是兩兩判斷：key 與值的垂直重疊 ov_y ≥ 0.5（兩框垂直區間的重疊長度 ÷ 較矮那個框的高度），"
                "或中心差 |Δc_y| ≤ 0.6h + 0.05·dx（h 是字高的中位數，dx 是兩框的水平距離，0.05·dx 是歪斜容許）。論文的分群單獨使用（paper）在每個 α 都變差，α 越小越差；"
                "兩者都要（and）同樣變差；兩者其一（or）與基準幾乎完全相同（α = 0.8 時 +4 / −3，p = 1），表示論文的分群沒有找到我們漏掉的同一列。"
                "台灣 15 張的配對在 α = 0.4 時 −3 / +1。為什麼變差（rowloss.py，α = 0.4）：WildReceipt 變壞 40 組、CORD 21 組，key 與值的 |Δc_y| 中位數是 0.46 / 0.48 個 H̄，"
                "40 組中 34 組、21 組中 20 組超過 T = 0.4，水平距離的中位數是頁寬的 0.41 / 0.52；拍照歪斜時，距離越遠中心差越大，論文的 T 是固定的（不隨水平距離放寬），"
                "而且一個框只能屬於一列（等價分割），不能像兩兩判斷那樣讓同一個框和左右不同的框各自判斷。增值税发票變壞的 25 組都是「欄頭 → 合計列」：金額印得比「合計」高。"
                "B：明細的分列（items_anchor；基準是列平均 ＋ 0.6 × 中位字高、跟所有列比）。論文 α = 0.4 時品名 +9 / −4（p = 0.27），不顯著；α = 0.2、0.6、0.8 顯著變差，"
                "論文自己的 α 敏感度在這裡同樣成立 → 不採用（ITEMS_ROWS 預設不開）。注意 B 是在明細接法 P3 之前跑的。"
                "C：交通票證沒有 key、靠閱讀順序推欄位（例如兩個站名的先後 = 起站、到站）。基準用論文的行聚類 α = 0.4；直接依框的 (y0, x0) 排序時固定欄位 85 → 80 / 108"
                "（−5 / +0，p = 0.06），α = 0.2 / 0.6 / 0.8 完全相同 → 保留行聚類。結論：論文的方法解決的是 OCR 輸出順序錯亂；我們的配對不靠輸出順序，"
                "所以它只在需要閱讀順序的地方（車票的站名先後）有幫助；「同一列」的判斷，兩兩比較加上歪斜容許比全域分割好。")
    eq(s, r"\mathrm{ours:}\ \ \mathrm{ov}_y(k,v)\geq0.5\ \ \vee\ \ |c_{y,k}-c_{y,v}|\leq0.6\,h+0.05\,d_x\qquad\mathrm{paper:}\ \ \mathrm{row}(k)=\mathrm{row}(v),\ T=\alpha\bar{H}",
       0.6, 1.3, fs=14, max_w=12.1)
    cols = [("VAT", "增值税发票"), ("WildReceipt", "WildReceipt"), ("CORD", "CORD"), ("CORDdev", "CORD dev"), ("TW_pairs", "台灣 15 張")]
    rows = [["A. 配對的「同一列」（值的區域對）"] + [c for _, c in cols] + ["合計（前 4 個）\n變壞 / 變好，p"]]
    for key, lab in (("pair（基準）", "基準：兩兩判斷 ＋ 歪斜容許"), ("paper α=0.2", "論文 α = 0.2"), ("paper α=0.4", "論文 α = 0.4（論文的設定）"),
                     ("paper α=0.6", "論文 α = 0.6"), ("paper α=0.8", "論文 α = 0.8"), ("or α=0.8", "兩者其一（or），α = 0.8"),
                     ("and α=0.4", "兩者都要（and），α = 0.4")):
        r = A.get(key)
        if not r:
            continue
        acc = r.get("acc") or {}
        rows.append([lab] + [pc(acc.get(c)) for c, _ in cols] + ["—" if key.startswith("pair") else pooled(r)])
    tb = table(s, rows, 0.55, 1.85, 12.2, col_w=[3.3, 1.25, 1.3, 1.1, 1.15, 1.2, 2.9], size=10, row_h=0.32, align=["l", "c", "c", "c", "c", "c", "c"],
               hl_rows=(3,))
    tb.table.rows[0].height = Inches(0.5)
    rl = [f"{d} 變壞 {n} 組：|Δc_y| 中位數 = {m:.2f} 倍平均字高（{k} 超過 T）；水平距離 = {w:.2f} 頁寬" for d, n, m, k, w in ROWLOSS]
    _box(s, 0.55, 4.75, 4.6, 2.2, "A 為什麼變差（α = 0.4）", rl + [
        "拍照歪斜：距離越遠中心差越大；論文的 T 固定、一個框只能屬於一列",
        "增值税发票 25 組：「欄頭 → 合計列」（金額印得比合計高）→ {{不採用}}"], size=9.5, head_size=11.5)
    bb = B.get("cur（基準）") or {}

    def brow(k):
        r = B.get(k) or {}
        m = r.get("mcnemar_name") or {}
        return f"{pc(r.get('name'))}（−{m.get('worse', 0)} / +{m.get('better', 0)}，p = {pv(_mcn(m.get('worse', 0), m.get('better', 0)))}）" if r else "—"
    _box(s, 5.3, 4.75, 3.65, 2.2, "B 明細的分列（CORD 品名）", [
        f"基準（列平均 ＋ 0.6 字高）{pc(bb.get('name'))}",
        "α = 0.4：" + brow("paper α=0.4"),
        "α = 0.8：" + brow("paper α=0.8"),
        "不顯著 / 變差 → {{不採用}}"], size=10, head_size=11.5)
    nv = C.get("naive (y0, x0)") or {}
    cb = C.get("rows α=0.4（基準）") or {}
    nm = nv.get("mcnemar") or {}
    _box(s, 9.1, 4.75, 3.65, 2.2, "C 車票的閱讀順序（固定欄位）", [
        f"行聚類 α = 0.4：{pc(cb.get('fields'))}",
        f"直接依 (y0, x0) 排序：{pc(nv.get('fields'))}（−{nm.get('worse', 0)} / +{nm.get('better', 0)}，p = {pv(_mcn(nm.get('worse', 0), nm.get('better', 0)))}）",
        "α = 0.2 / 0.6 / 0.8 完全相同 → {{保留}}"], size=10, head_size=11.5, fill=PALE_BLUE)

    # ---------------------------------------------------------------- 10 合計
    s = S("Phase 20 合計（零 VLM，E4）", "21", tag="原創",
          notes="固定欄位是 Phase 19 定案（KV ＋ 店名排序器 ＋ 補小數點）與 Phase 20 的成對比較（compare_items.py），全部是零 VLM 的 E4。"
                "Phase 20 對固定欄位的改變主要是地址排序器（只補空的），所以 SROIE 與 WildReceipt 進步、FATURA 的 GT 沒有地址所以不變；"
                "CORD、增值税发票不變；台灣規則只影響台灣單據（師大 137 / 160 不變）。另外 key 分類器讓配對進步、明細的錨點讓 CORD 與 WildReceipt 的品項大幅增加，"
                "台灣 15 張的配對 22.9% → 75.0%、固定欄位 34.3% → 78.7%（開發集）。LiLT 那一列是店名行的成對比較與接進管線的結果。"
                "最後的回歸（dev 環境）：KV、師大、5 個資料集的固定欄位與 Phase 20 前完全相同。")
    rows = [["固定欄位（E4）", "角色", "Phase 19 → Phase 20", "變好 / 變壞", "McNemar p", "來源"]]
    src = {"SROIE": "地址排序器、LiLT 店名", "WildReceipt": "地址排序器、LiLT 店名", "FATURA": "LiLT 店名（GT 沒有地址）"}
    for ds, role in (("FATURA", "{{測試}}"), ("SROIE", "開發"), ("WildReceipt", "開發"), ("CORD", "開發"), ("VAT", "開發")):
        r = C20.get(ds)
        if r:
            rows.append([DS_ZH[ds], role, f"{pc(r['acc_A'], 2)} → {{{{{pc(r['acc_B'], 2)}}}}}", _pm(r), _p(r.get("p")), src.get(ds, "")])
        else:
            rows.append([DS_ZH[ds], role, f"{pc(SLOT_P19[ds], 2)} → {pc(SLOT_P19[ds], 2)}", "+0 / −0", "1", "不變"])
    rows.append(["師大（160 個值）", "開發（回歸）", "137 → 137", "—", "—", "台灣規則不影響"])
    t8 = TW.get("v8_lexicon2") or {}
    t0 = TW.get("base_p19_n2") or {}
    rows.append(["台灣 15 張（108 個欄位）", "開發", f"{pc(t0.get('field_ok'))} → {{{{{pc(t8.get('field_ok'))}}}}}", "—", "—", "詞庫、交通票證、單位退避"])
    tb = table(s, rows, 0.55, 1.3, 12.2, col_w=[2.6, 1.4, 2.6, 1.5, 1.4, 2.7], size=10.5, row_h=0.36, align=["l", "c", "c", "c", "c", "l"])
    rows = [["其他指標", "Phase 19 → Phase 20"],
            ["key → value 配對（值的區域對）", "CORD 76.5 → {{80.6%}}、CORD dev 75.9 → 79.1%、WildReceipt 81.8 → 82.6%、增值税发票 95.4%"],
            ["台灣 15 張的 key → value（144 組）", f"{pc(t0.get('pair_ok'))} → {{{{{pc(t8.get('pair_ok'))}}}}}"],
            ["明細：品名找到", f"CORD {pc((EI.get('base') or {}).get('name_found'))} → {{{{{pc((EI.get('p20_final') or {}).get('name_found'))}}}}}；"
                             f"WildReceipt test（保留）{pc(ITEMS_WR['name'][0])} → {pc(ITEMS_WR['name'][1])}"]]
    e_all = (LI.get("eval") or {}).get("ALL") or {}
    if e_all:
        m = e_all["mcnemar_lilt_vs_v1"]
        rows.append(["店名行：LiLT vs 梯度提升樹（2,789 份）", f"{pc(e_all['gbdt_v1'])} → {pc(e_all['lilt'])}（+{m['b_lilt_right_v1_wrong']} / −{m['c_lilt_wrong_v1_right']}，p = {pv(m['p_exact'])}）"])
    table(s, rows, 0.55, 4.4, 12.2, col_w=[3.9, 8.3], size=10.5, row_h=0.36, align=["l", "l"])
    text(s, 0.55, 6.3, 12.2, 0.65, "台灣 15 張與師大是開發集（規則看著它們改）；乾淨的測試只有 FATURA（合成）；最後的回歸：KV、師大、5 個資料集與 Phase 20 前完全相同\n"
         "部署包實測：部署 runtime 先載入 paddle → torch 載入失敗、LiLT 靜默退回梯度提升樹 → 載入 PaddleOCR 前先 import torch；修正後與 dev 的結果完全相同",
         size=10.5, color=SLATE)
