"""第 22 節：Phase 21（2026-12-09 ～ 12-10）—— 沒看過的台灣測試集（Wikimedia Commons 40 張）、key 本身讀錯的容錯、低解析度的自動放大、
勾選框（純幾何）、部署電腦的量測工具、測試集結果（兩版凍結、只跑一次）、AxiomOCR 的輸出格式與發佈（GitHub / Hugging Face）。
數字來源：phase21_results/eval_tw21.json（台灣 15 張各版）、lowres/*.json（降解析度格點）、reg_upscale.json（原生解析度回歸）、
eval_test.json ＋ test_compare*.json（測試集）、measure_ref*.json（部署量測的本機參考值）、output_consistency.json（輸出格式檢查）、
release.json（發佈網址）。沒有彙整成 JSON 的數字（勾選框誤報盤點、依字高分組的增益）取自 findings §2w，在下方以常數記錄。"""
import json

from deck_lib import *          # noqa: F401,F403
from build_phase17 import pc, pv
from build_phase18_19 import _section, _box

PROJ = ROOT.parent
P21 = PROJ / "phase21_results"
# findings §2w ③：依放大前的字高 h 分組，固定 2 倍的文字召回變化（點）與份數、淨變好的份數
H_GAIN = [("< 10", 10.2, 25, 17), ("10–12", 3.1, 33, 6), ("12–14", 4.1, 26, 12), ("14–16", 0.7, 37, 0), ("16–18", 0.0, None, None),
          ("18–20", -0.4, None, None)]
# findings §2w ④：checkbox_sweep.py（全部開發頁 1,152 頁）：資料集、頁、方框組、方框、有勾、配對改變
SWEEP = [("台灣 15", 15, 17, 58, 3, "1（板橋，對的）"), ("師大", 10, 3, 8, 1, "0"), ("增值税发票", 38, 6, 16, 0, "0"),
         ("SROIE", 517, 548, 1413, 7, "0"), ("CORD", 100, 26, 62, 0, "0"), ("WildReceipt", 472, 242, 627, 7, "0")]
STRATA = {"S1": "S1 電子發票", "S2": "S2 統一發票", "S3": "S3 收據", "S4": "S4 車票"}
SYSTEMS = ["E1", "E1b", "E2", "E3", "E4", "E5", "E6"]


def _j(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _recall(path):
    """lowres_exp.py report 的算法：每個資料集 Σ hit / Σ n（GT 文字行 / 字在 OCR 全文裡找得到的比例）。"""
    r = _j(path)
    if not r:
        return {}
    by = {}
    for d in r["docs"]:
        a = by.setdefault(d["ds"], [0, 0])
        a[0] += d["hit"]; a[1] += d["n"]
    return {ds: a[0] / max(1, a[1]) for ds, a in by.items()}


def _st(key):
    return next((v for k, v in STRATA.items() if key.startswith(k)), key)


def timeline_result():
    """時間線最後一格（Phase 21）的結果：測試集的配對 Phase 20 版 → Phase 21 版。"""
    x = (_j(P21 / "test_compare.json") or {}).get("pair")
    if not x:
        return "兩版凍結\n各跑一次"
    return f"測試集配對\n{x['ok_p20'] / x['n'] * 100:.1f} →\n{x['ok_p21'] / x['n'] * 100:.1f}%\n（開發 79.2%）"


def part_p21(D, S):
    TW = _j(P21 / "eval_tw21.json") or {}
    RU = _j(P21 / "reg_upscale.json") or {}
    ET = _j(P21 / "eval_test.json") or {}
    TC = _j(P21 / "test_compare.json") or {}
    TN = _j(P21 / "test_compare_noup.json") or {}
    TB = _j(P21 / "test_compare_noup_vs_p20.json") or {}
    MR = _j(P21 / "measure_ref.json") or []
    M4 = _j(P21 / "measure_ref_cpu4.json") or []
    OC = _j(P21 / "output_consistency.json") or {}
    RL = _j(P21 / "release.json") or {}

    _section(D, "22", "Phase 21：測試集與下一步", "Phase 21：沒看過的台灣測試集、key 讀錯、低解析度、勾選框、部署量測、AxiomOCR 發佈",
             "使用者要求（2026-12-09）：先更新簡報，再依建議的下一步做；（12-10）專案命名 AxiomOCR、說明輸出格式、發佈到 GitHub / Hugging Face",
             ["要求與協定：開發 / 測試分開、兩版凍結、測試集只跑一次", "① 沒看過的台灣測試集（Wikimedia Commons 40 張）",
              "② key 本身讀錯：CTC 候選的對數概似比", "③ 低解析度：受控實驗 → 字太小時自動放大", "④ 勾選框：方框 ＋ 勾 ＋ 選項（純幾何）",
              "⑤ 部署電腦的量測工具", "測試集結果、輸出格式、發佈、合計"],
             notes="Phase 21 回應使用者 2026-12-09 的要求：先更新簡報，再依 Phase 20 簡報的「下一步」1–5 項去做；12-10 又要求專案命名為 AxiomOCR、"
                   "在簡報說明模型的輸出格式，並把程式碼發佈到 GitHub、E1–E6 的模型發佈到 Hugging Face（先私人，使用者確認後公開）。"
                   "這一節最重要的是第 1 項：台灣 15 張與師大 10 張都是開發集，所以從 Wikimedia Commons 依事先寫好的規則抽一批沒看過的台灣單據，"
                   "Phase 20 版與 Phase 21 版都先凍結，測試集各只跑一次。第 2–4 項（key 讀錯、低解析度、勾選框）只用開發集做；第 5 項是部署電腦的量測工具。"
                   "全部是零 VLM（E5 的決策模型與 E6 的 OCRia-1 都不用）。")

    # ---------------------------------------------------------------- 1 要求與協定
    s = S("要求與協定：開發 / 測試分開，兩版凍結後只跑一次", "22", tag="原創",
          notes="左邊是使用者的要求。右邊是這一節的協定：規則只看開發集改；測試集的抽樣規則（PROTOCOL.md）在看圖之前寫定，"
                "GT 由兩個子代理只看圖建立（不看系統輸出，也不看檔名以外的 Commons 標題，因為標題常含發票號碼）；"
                "Phase 20 版在 Phase 21 的程式改動之前就先凍結（部署包 output\\webapp 的複本 ＋ sha256 清單），Phase 21 版在 ② ③ ④ 都定案、"
                "③ 的預設值寫進 findings 之後才凍結；兩版的測試結果在兩版都跑完之前不看。勾選框的評分等價規則（GT 寫成「選項 → V」時，"
                "系統的「群組標籤 → 選項」也算對）在評分前加進 eval_tw21.py。看了測試結果之後的任何修改都標為「事後」，不算測試結果。")
    _box(s, 0.55, 1.3, 5.3, 2.75, "使用者的要求", [
        "12-09：先更新簡報，再依「下一步」去做（5 項）",
        "① 沒看過的台灣單據當測試集　② key 本身讀錯",
        "③ 低解析度掃描　④ 勾選框　⑤ 16 GB 部署電腦的量測",
        "12-10：專案命名 {{AxiomOCR}}；簡報說明{{模型輸出格式}}；",
        "程式碼 → GitHub、E1–E6 模型 → Hugging Face（公開）"], size=11)
    _box(s, 0.55, 4.2, 5.3, 2.75, "資料的角色（如實標示）", [
        "{{測試}}：Commons 台灣單據 40 張（Phase 21 新增，兩版各跑一次）",
        "{{測試（回歸）}}：FATURA 10 個測試版型（只做回歸，不調參）",
        "開發：台灣 15 張、師大 10 張、SROIE、CORD、WildReceipt、增值税发票",
        "③ 的門檻只看開發集定；FATURA 只量代價"], size=11, fill=PALE_BLUE)
    steps = [("寫協定", "抽樣、納入 / 排除、\nGT 格式（看圖前）"), ("凍結 P20", "output\\webapp 複本\n＋ sha256"),
             ("開發集上做\n② ③ ④ ⑤", "每一步成對比較\n＋ 5 個資料集回歸"), ("凍結 P21", "③ 預設先寫進\nfindings"),
             ("測試集\n各跑一次", "P20、P21、\nP21 不放大（消融）"), ("評分", "等價規則評分前\n加上；之後才看")]
    for i, (h, b) in enumerate(steps):
        y = 1.3 + i * 0.95
        r = rect(s, 6.1, y, 2.1, 0.78, fill=SEAL if i in (1, 3, 4) else NAVY, radius=0.1)
        shape_text(r, h, size=11, color=WHITE, bold=True)
        text(s, 8.35, y + 0.05, 4.4, 0.7, b.replace("\n", ""), size=11, color=SLATE, anchor="m")
        if i < len(steps) - 1:
            a = s.shapes.add_shape(MSO_SHAPE.DOWN_ARROW, Inches(7.05), Inches(y + 0.79), Inches(0.2), Inches(0.15))
            a.fill.solid(); a.fill.fore_color.rgb = rgb("A0AEC0"); a.line.fill.background()

    # ---------------------------------------------------------------- 2 ① 測試集
    gt = (_j(P21 / "commons_test" / "gt.json") or {}).get("docs") or {}
    per = (ET.get("test_p21") or ET.get("test_p20") or {}).get("per_doc") or {}
    by = {}
    for did, d in gt.items():
        st = _st(d.get("stratum", ""))
        a = by.setdefault(st, [0, 0, 0])
        a[0] += 1
        e = per.get(did)
        if e:                                            # 評分用的項數（eval_tw21：值非空、≤ 40 字的配對；核銷欄位）
            a[1] += e.get("pairs") or 0
            a[2] += e.get("fields") or 0
        else:
            a[1] += sum(1 for p in d.get("pairs") or [] if p.get("value") not in (None, ""))
            a[2] += len([k for k in (d.get("fields") or {}) if k != "date_iso"])
    s = S("① 沒看過的台灣測試集：Wikimedia Commons 40 張", "22", tag="原創",
          notes="抽樣規則在看圖之前寫好（commons_test/PROTOCOL.md）：4 個分層各一組固定搜尋詞（S1 電子發票、S2 統一發票、S3 收據、S4 車票），"
                "每個詞取前 100 筆、分層內去重、只留 jpg / png / webp 而且短邊 ≥ 300 px，依檔名排序後用固定種子 20261209 洗牌，"
                "每層前 25 張下載（共 100 張），再用 dHash 與開發集 15 張比對，重複 0。"
                "納入條件：台灣開立的商業 / 交通單據、2005 年以後、一張主要單據佔畫面約 40% 以上、傾斜 ≤ 20°、人眼讀得出日期 / 金額 / 開立者至少一項；"
                "依 rank 順序一張一張看，每層納入 10 張，排除的都記理由（S4 的 22 張多半是車站、閘門、售票機，或 2005 年以前的硬卡票）。"
                "下載的限制：Commons 對自動化程式下載原檔回 429，只能下標準縮圖寬度，原圖寬 ≤ 1920 時取比原圖窄的最大標準寬度，"
                "所以 S1、S2 的寬度中位數只有 500 px：設計時預期這個測試集偏低解析度（事後：單據佔滿畫面，OCR 行高的中位數每頁都 ≥ 18 px，③ 的放大一頁都沒有觸發）。兩個版本用同一批圖，比較仍公平；③ 的門檻不是看它調的。"
                "評分與開發集相同（eval_tw21.py）：配對算對 = key 相似（rapidfuzz ratio ≥ 70）而且值相同；超過 40 字的說明文字不算。")
    _box(s, 0.55, 1.3, 6.3, 3.05, "抽樣（PROTOCOL.md，看圖之前寫定）", [
        "4 層 × 固定搜尋詞：S1 電子發票、S2 統一發票、S3 收據、S4 車票",
        "每詞前 100 筆 → 分層內去重 → jpg / png / webp、短邊 ≥ 300 px → 檔名排序後種子 20261209 洗牌",
        "每層前 25 張下載；dHash 與開發集比對 → 重複 0",
        "依 rank 一張一張看，每層納入 10 張；排除的都記理由（不能跳著挑）",
        "Commons 擋原檔（429）→ 標準縮圖：{{S1、S2 寬度中位數 500 px}}（事後：單據佔滿畫面，字高都 ≥ 18 px）"], size=10.5)
    _box(s, 0.55, 4.5, 6.3, 2.45, "GT（子代理只看圖）", [
        "2 個子代理（S1 ＋ S2、S3 ＋ S4）：只看圖，不看系統輸出、不看 Commons 標題（常含發票號碼）",
        "格式與開發集相同：印出來的 key → value（pairs）＋ 核銷欄位（fields）；看不清的字用 □",
        "勾選框：「群組標籤 → 選項」或「選項 → V」（評分前加等價規則）",
        "我沒有看圖、GT 的值與兩版的輸出，直到兩版都跑完"], size=10.5, fill=PALE_BLUE)
    rows = [["分層", "納入", "評分的配對", "核銷欄位"]]
    for st in STRATA.values():
        a = by.get(st)
        if a:
            rows.append([st, str(a[0]), str(a[1]), str(a[2])])
    if len(rows) > 1:
        rows.append(["合計", str(sum(r[0] for r in by.values())), str(sum(r[1] for r in by.values())), str(sum(r[2] for r in by.values()))])
    else:
        rows += [["S1–S4", "各 10", "—", "—"], ["合計", "40", "389", "405"]]
    table(s, rows, 7.1, 1.3, 5.65, col_w=[1.85, 0.9, 1.6, 1.3], size=11, row_h=0.4, hl_rows=(len(rows) - 1,))
    text(s, 7.1, 1.3 + 0.4 * len(rows) + 0.15, 5.65, 2.2, bullets([
        "排除 24 張：S4 22（車站、閘門、售票機、2005 年前的硬卡票…）、S2 1、S3 1",
        "評分：配對 = key 相似（ratio ≥ 70）而且值相同；> 40 字的說明不算",
        "兩版（P20、P21）與 P21 不放大（UPSCALE=0）用同一批圖、同一把尺"], size=10.5), space=3)

    # ---------------------------------------------------------------- 3 ② key 讀錯
    tw = [(lab, TW.get(t)) for lab, t in (("Phase 20", "tw15_base"), ("＋ 拉開的 key 合併", "tw15_gap"), ("＋ CTC 候選比對", "tw15_kf"),
                                          ("＋ 明細的品項列", "tw15_kf5"), ("＋ ④ 勾選框", "tw15_cb")) if TW.get(t)]
    s = S("② key 本身讀錯：讓辨識模型的 CTC 機率決定是不是詞庫的 key", "22", tag="原創",
          notes="問題：台灣 15 張剩下讀得到的錯裡，有一類是 key 本身讀錯（單價 → 早價、金額 → 全額、統一編號 → 統一編就），詞庫的正規式找不到，"
                "這組 key → value 就整個不見。探測發現正確的字常常就在辨識模型的候選裡：早 0.42 / 單 0.13、全 0.52 / 金 0.47、就 0.83 / 號 0.12；"
                "讀錯得離譜的不在（總讀成地：p(總) = 0.025）。做法：詞庫不認得的 1–8 個中文字的短行，裁切重新辨識，"
                "每個輸出字取它在 greedy 路徑上機率最高的那個時間步的 softmax 分佈（簡繁合併、留前 8 名）。"
                "候選 key c 是標準詞庫裡與讀到的字串 r 等長、而且至少一半的位置相同的詞（只有替換，不補字）。"
                "LLR(c) 是「這幾格其實是 c 的字」對「讀到的字是對的」的對數概似比，只加總不同的位置；接受條件 LLR ≥ −τ，τ = ln 10，"
                "也就是候選字的機率可以比讀到的字低，但不能低於十分之一。兩個不同欄位的候選都通過時，第一名要多 ln 2（機率 2 倍）才換。"
                "兩個被否決的相似度：字形像素相關（早–單 0.836，隨機字對的 p99 是 0.85，分不出來）、分類層權重的 cosine（早–單排第 22 名）。"
                "結果：配對 108 → 112 / 144，變好 4、變壞 0；實際被換掉的 key 5 個都對。回歸：KV 配對、固定欄位 5 個資料集、師大都與關閉時相同。")
    eq(s, r"\mathrm{LLR}(c)=\sum_{i:\,c_i\neq r_i}\ln\frac{p_i(c_i)}{p_i(r_i)}\ \geq\ -\tau,\qquad \tau=\ln 10", 0.6, 1.3, fs=17, max_w=7.0)
    text(s, 0.55, 2.05, 7.0, 0.75, "r = 讀到的字串、c = 詞庫裡等長而且至少一半位置相同的 key；pᵢ(x) = 第 i 個字在 CTC 峰值時間步的機率（簡繁合併、前 8 名，"
         "不在候選 → 0 → 不接受）；兩個欄位都通過時第一名要多 ln 2", size=10.5, color=SLATE)
    table(s, [["讀到", "候選 key", "pᵢ(讀到) → pᵢ(候選)", "LLR", "結果"],
              ["早價", "單價", "0.42 → 0.13", "−1.17", "✓ 換"],
              ["全額", "金額", "0.52 → 0.47", "−0.10", "✓ 換"],
              ["統一編就", "統一編號", "0.83 → 0.12", "−1.93", "✓ 換"],
              ["地", "總（計）", "0.67 → 0.025", "−3.28", "✗（< −2.30）"]],
          0.55, 2.9, 7.0, col_w=[1.2, 1.4, 2.0, 1.0, 1.4], size=11, row_h=0.36, hl_rows=(4,))
    _box(s, 0.55, 4.85, 7.0, 2.1, "同時加的兩條幾何規則與回歸", [
        "拉開的 key（「總　　計」）：兩個單字框之間沒有別的框 → 合併距離 6 → 14 個字高",
        "明細的品項列：品名欄頭正下方第一列、其他 ≥ 2 個欄頭下都有值 → 品名（「車資」不是 key）",
        "第一版品項列讓增值税发票 95.4 → 87.6% → 限制後回到原值；KV、固定欄位 5 個資料集、師大 137 / 160 都與關閉時相同"],
         size=10.5)
    if tw:
        bar_chart(s, 7.8, 1.3, 4.95, 4.1, [lab for lab, _ in tw],
                  [("配對（144 組）", [round(r["pair_ok"] * 144) for _, r in tw]), ("核銷欄位（108 個）", [round(r["field_ok"] * 108) for _, r in tw])],
                  [NAVY, SEAL], vmin=70, vmax=120, fmt='0', label_size=10, gap=60, overlap=-5)
    text(s, 7.8, 5.5, 4.95, 1.45, bullets([
        "台灣 15 張（開發）：配對 108 → 112（+4 / −0）→ ④ 之後 114",
        "被換掉的 key 5 個都對；師大另換 2 個（真的讀錯）、分數不變",
        "否決：字形像素相關（早–單 0.836 ≈ 隨機 p99 0.85）、分類層 cosine"], size=10.5), space=3)

    # ---------------------------------------------------------------- 4 ③ 低解析度
    grid = [(1.0, "k1"), (1.0, "k2"), (0.5, "k1"), (0.5, "k2"), (0.5, "prod"), (0.35, "k1"), (0.35, "k2"), (0.35, "k3"), (0.35, "prod")]
    s = S("③ 低解析度：字高 < 14 px 才整頁放大 2 倍", "22", tag="原創",
          notes="受控實驗（lowres_exp.py，只用開發集：SROIE、CORD、WildReceipt 各 30 份 ＋ 台灣 15 張）：每頁先縮小 s 倍（INTER_AREA，模擬低解析度掃描或遠拍），"
                "再放大 k 倍（INTER_CUBIC），跑 E1 整頁 OCR；指標是 GT 文字召回 = GT 每一行（或每個字，長度 ≥ 2、NFKC、去空白、小寫、轉繁體）"
                "在這頁 OCR 全文裡找得到的比例。縮到一半時 WildReceipt 92.5 → 71.5%、台灣 15 張 78.1 → 59.6%；放大 2 倍救回 5.8 與 2.5 點；3 倍不比 2 倍好。"
                "依放大前的字高 h（E1 橫向行高的中位數）分組，好處集中在 h < 14 px，14–16 px 淨 0。所以規則是：E1 之後算 h，h < 14 就整頁放大 "
                "k = min(2, 3200 / 長邊)（k < 1.25 不做）、重跑 E1，之後全部用放大的頁面；正常的頁面只多比較一個數字。"
                "門檻先選 16 時 FATURA 2,000 頁有 1,581 頁會觸發（字高都是 14 px 的乾淨合成圖），改成 14 後只有 WildReceipt 30 / 472、FATURA 32 / 2,000 頁觸發。"
                "原生解析度有觸發的頁做固定欄位的成對比較：WildReceipt 131 → 138（+10 / −3，p = 0.09）、FATURA 195 → 189（+2 / −8，p = 0.11），"
                "兩個都不顯著、方向相反，觸發的頁慢 40–60%。決定（測試集之前寫定）：預設開，代價如實記錄，測試集另外跑一次 UPSCALE=0 當消融。")
    rec = {(sv, kv): _recall(P21 / "lowres" / f"s{sv}_{kv}.json") for sv, kv in grid}
    rows = [["縮小 s", "放大 k", "SROIE", "CORD", "WildReceipt", "台灣 15"]]
    for sv, kv in grid:
        r = rec[(sv, kv)]
        if r:
            rows.append([f"{sv:g}", "規則" if kv == "prod" else kv[1:], pc(r.get("SROIE")), pc(r.get("CORD")), pc(r.get("WildReceipt")), pc(r.get("TW15"))])
    table(s, rows, 0.55, 1.3, 6.2, col_w=[0.95, 0.95, 1.0, 1.0, 1.25, 1.05], size=10.5, row_h=0.32,
          hl_rows=tuple(i for i, r in enumerate(rows) if r[1] == "規則"))
    eq(s, r"h<14\,\mathrm{px}\ \Rightarrow\ k=\min\!\left(2,\ \frac{3200}{\max(W,H)}\right),\ \ k\geq1.25", 0.6, 4.65, fs=15, max_w=6.1)
    text(s, 0.55, 5.25, 6.2, 1.7, bullets([
        "h = 放大前 E1 橫向行高的中位數；k < 1.25 不做；放大後重跑 E1，之後 E2–E4、E5、E6 都用放大的頁",
        "門檻 16 → FATURA 1,581 / 2,000 頁觸發（14 px 的乾淨合成圖）→ 依資料改 14",
        "UPSCALE=0 關閉；UPSCALE_T、UPSCALE_K 可調；網頁疊框用 SVG viewBox（原圖照常顯示）"], size=10), space=2)
    rows = [["放大前字高 h", "2 倍的召回變化", "份數", "淨變好"]] + [
        [h, f"{g:+.1f} 點".replace("-", "−"), "—" if n is None else str(n), "—" if w is None else f"{w:+d}"] for h, g, n, w in H_GAIN]
    table(s, rows, 7.0, 1.3, 5.75, col_w=[1.6, 1.75, 1.1, 1.3], size=10.5, row_h=0.3, hl_rows=(1, 2, 3))
    rows = [["原生解析度（有觸發的）", "UPSCALE 0 → 1", "+ / −", "p", "秒 / 份"]]
    for ds, lab in (("WildReceipt", "WildReceipt（開發）"), ("FATURA", "FATURA（回歸）")):
        r = RU.get(ds)
        if r:
            sec = r.get("sec_off"), r.get("sec_on")
            rows.append([f"{lab} {r['docs']} 份", f"{r['ok_off']} → {r['ok_on']} / {r['items']}", f"+{r['better']} / −{r['worse']}", pv(r["p"]),
                         f"{sec[0]:.1f} → {sec[1]:.1f}" if None not in sec else "—"])
    table(s, rows, 7.0, 3.6, 5.75, col_w=[2.05, 1.3, 0.85, 0.6, 0.95], size=10, row_h=0.36)
    _box(s, 7.0, 4.85, 5.75, 2.1, "決定（測試集之前寫定）", [
        "預設{{開}}：開發集低解析度 +2 到 +6 點；原生解析度有觸發的頁中性（淨 +1 / 394 項）",
        "代價：FATURA −6 項（全部 13,399 項的 −0.04 點）、觸發的頁慢 40–60%",
        "測試集另跑 P21 UPSCALE=0（消融）：③ 單獨的效果"], size=10.5, fill=PALE_BLUE)

    # ---------------------------------------------------------------- 5 ④ 勾選框
    a, b = TW.get("tw15_cb_off") or {}, TW.get("tw15_cb") or {}
    s = S("④ 勾選框：方框 ＋ 手畫的勾 ＋ 選項文字（純幾何、零 VLM）", "22", tag="原創",
          notes="checkbox.py 只用影像幾何。暗度圖 D = 閉運算的背景 − 灰階（去掉陰影與紙色），框線墨水 M = D > 25、筆畫墨水 K = D > 40。"
                "方框搜尋用積分影像：邊長 s 是 0.45–1.0 倍字高，四條邊的墨水比例 ≥ 0.6、框內 ≤ 0.5、框外一圈 ≤ 0.5；先用上邊在整張圖上篩（陣列切片），"
                "其他條件只算留下的位置，再做格子 NMS（每頁 5–6 s → 15 頁共 6 s，結果與逐點計算相同）。單獨的方框不算：要 ≥ 2 個空框成組（union-find）。"
                "勾的證據：框裡的色度差 ΔE(a, b) ≥ 12（彩色筆），或筆畫拉出框外而且不在 OCR 的文字行框裡，或框左側有筆色墨水 ≥ 6%。"
                "選項文字 = 框後面第一個 OCR 行（切到下一個框的中心），雙語時加下一行。"
                "對應 key：組的第一個框左邊同一列、或正上方最近的 key，而且必須是選項型的 key（起程站、票種、付款方式、課稅別，或中文以 別 / 種 / 類 / 方式 / 站 / 是否 / 狀態 結尾）。"
                "結果（台灣 15 張，開發）：配對 112 → 114、核銷欄位 85 → 86，變好 3、變壞 0；CHECKBOX=0 時逐項相同。"
                "誤報：全部 1,152 個開發頁有勾 18 個，只有 1 個是真的（板橋）；假的是章框、表格格子、點陣字。選項型 key 的保護擋掉全部 17 個，"
                "所以真正改變的配對只有 1 個，就是對的那個。固定欄位 5 個資料集（18,887 項）逐項相同。沒做到：高鐵證明第 2 列（台南）、票種欄、頂列的框太淡沒偵測到。")
    fig = FIGS / "p21_checkbox_thsr.png"
    if fig.exists():
        picture(s, fig, 0.55, 1.3, w=6.0, h=2.75)
    eq(s, r"D=\mathrm{close}(g)-g,\quad M=[D>25],\ K=[D>40],\quad \Delta E_{ab}\geq12", 0.6, 4.15, fs=14, max_w=6.0)
    text(s, 0.55, 4.65, 6.0, 2.3, bullets([
        "方框：積分影像，邊長 0.45–1.0 字高；四邊 ≥ 0.6、框內 ≤ 0.5、框外 ≤ 0.5 → 格子 NMS；≥ 2 個空框成組",
        "勾：色度差 ≥ 12，或筆畫拉出框外（不在 OCR 行框裡），或框左側筆色墨水 ≥ 6%",
        "選項 = 框後第一個 OCR 行（雙語加下一行）；key = 左邊 / 正上方最近的{{選項型 key}}",
        "沒做到：高鐵證明第 2 列（台南）、票種欄、頂列（框太淡、陰影）"], size=10.5), space=3)
    rows = [["開發集", "頁", "方框組", "方框", "有勾", "配對改變"]] + [[d, f"{p:,}", f"{g:,}", f"{bx:,}", str(t), c] for d, p, g, bx, t, c in SWEEP]
    table(s, rows, 6.8, 1.3, 5.95, col_w=[1.35, 0.7, 0.9, 0.8, 0.7, 1.5], size=10.5, row_h=0.32, hl_rows=(1,))
    _box(s, 6.8, 3.75, 5.95, 3.2, "結果（台灣 15 張，開發；CHECKBOX = 0 / 1 成對）", [
        f"配對 {round(a.get('pair_ok', 0) * 144)} → {{{{{round(b.get('pair_ok', 0) * 144)} / 144}}}}、核銷欄位 {round(a.get('field_ok', 0) * 108)} → "
        f"{{{{{round(b.get('field_ok', 0) * 108)} / 108}}}}：+3 / −0" if a and b else "配對 112 → 114 / 144、核銷欄位 85 → 86 / 108：+3 / −0",
        "起程站 → 板橋、三聯式「應稅 → V」（等價規則）、from = 板橋",
        "有勾 18 個只有 1 個真的（章框、表格格子、點陣字）→ {{選項型 key 的保護擋掉 17 個}}",
        "回歸：固定欄位 5 個資料集 18,887 項逐項相同；師大 137 / 160 不變",
        "評分的等價規則（評分前加上）：GT「選項 → V」＝ 系統「群組標籤 → 選項」"], size=10.5, fill=PALE_BLUE)

    # ---------------------------------------------------------------- 6 ⑤ 量測工具
    def mrow(rep, cfg):
        r = next((x for x in rep if x.get("config") == cfg), None)
        if not r:
            return None
        sec = [d["sec"] / max(1, d["pages"]) for d in r.get("docs") or [] if d.get("round") == 2]     # 第 2 輪（穩定）每頁秒數
        return r, sec
    s = S("⑤ 部署電腦的量測工具：measure.bat（LiLT 開 / 關）", "22", tag="原創",
          notes="16 GB 的部署電腦不在手邊，所以把量測做成部署包的一個 .bat：measure.bat [影像…] [--cpus N]。每個設定在新的程序裡跑（A：LiLT 店名模型，預設；"
                "B：梯度提升樹，不載入 torch），每份文件跑兩輪（第 1 輪含各模型第一次載入，第 2 輪是穩定的速度），記錄每頁秒數與各階段秒數、"
                "程序的記憶體高峰（Windows 的 peak working set）、系統剩下的記憶體最少多少；LiLT 在 PaddleOCR 之後單獨載入，量載入秒數與記憶體增量，"
                "並且每頁強制跑一次 LiLT 選行（台灣單據平常不用 LiLT，這樣也量得到它的成本）。--cpus N 用處理器親和性限制核心數，模擬較弱的電腦。"
                "右邊是開發機（Core Ultra 5 125H、31.5 GB）在閒置時量的參考值；部署電腦量完把 measure_report.txt 帶回來比較。")
    _box(s, 0.55, 1.3, 5.6, 5.65, "做法（deploy/bundle/measure.bat → webapp/measure.py）", [
        "用法：measure.bat [影像…] [--cpus N]（不給影像 → 用 webapp\\samples）",
        "A：SELLER_MODEL = lilt（預設）　B：SELLER_MODEL = gbdt（不載入 torch）",
        "每個設定一個新程序 → 記憶體高峰互不影響；每份文件跑 2 輪（第 1 輪含載入）",
        "記錄：每頁秒數、各階段秒數、程序記憶體高峰（peak working set）、系統剩下的記憶體最少值",
        "LiLT：PaddleOCR 之後單獨載入（秒數、記憶體增量）；每頁強制選行一次（量得到成本）",
        "--cpus N：處理器親和性（模擬較弱的 CPU）",
        "輸出：webapp\\measure_report.txt ＋ .json → 帶回來比較"], size=11)
    rows = [["設定（開發機，閒置）", "載入 PaddleOCR", "每頁中位數", "記憶體高峰", "LiLT 載入 / 增量 / 每頁"]]
    for rep, lab in ((MR, "全部核心"), (M4, "--cpus 4")):
        for cfg, nm in (("A_lilt", "A LiLT"), ("B_gbdt", "B 梯度提升樹")):
            x = mrow(rep, cfg)
            if not x:
                continue
            r, sec = x
            li = r.get("lilt") or {}
            um = lambda v: sorted(v)[len(v) // 2]          # noqa: E731  與 measure.py 的報告相同（上中位數），方便和部署電腦的報告對照
            rows.append([f"{nm}（{lab}）", f"{r['load_s']:.1f} s", f"{um(sec):.1f} s" if sec else "—", f"{r['peak_gb']:.2f} GB",
                         f"{li.get('load_s', 0):.1f} s / +{li.get('rss_delta_gb', 0):.2f} GB / {um(li['ms']):.0f} ms" if li.get("ms") else "—"])
    if len(rows) == 1:
        rows.append(["（量測中）", "—", "—", "—", "—"])
    table(s, rows, 6.4, 1.3, 6.35, col_w=[1.85, 1.0, 0.95, 1.0, 1.55], size=10, row_h=0.45)
    a_ = next((x for x in MR if x.get("config") == "A_lilt"), None)
    b_ = next((x for x in MR if x.get("config") == "B_gbdt"), None)
    text(s, 6.4, 1.3 + 0.45 * len(rows) + 0.2, 6.35, 2.6, bullets(
        ([f"LiLT 的代價（A − B）：記憶體高峰 {a_['peak_gb'] - b_['peak_gb']:+.2f} GB；時間每頁約 0.1–0.2 s（A、B 的每頁秒數差異主要是執行順序的雜訊）"]
         if a_ and b_ else []) + [
            "4 核心時每頁約 2 倍（≈ 20 s）；記憶體高峰 3.9–5.4 GB → 16 GB 的電腦放得下（另有作業系統與瀏覽器）",
            "16 GB 的部署電腦：模型輪流使用（LOW_MEM）時 LiLT 與 PaddleOCR 一起放掉",
            "部署電腦量完 → 比較這張表；記憶體不夠時改 SELLER_MODEL=gbdt（國外店名 −1.9 點）"], size=10.5), space=3)

    # ---------------------------------------------------------------- 7 測試集結果
    def cmp_row(lab, r, kind):
        x = (r or {}).get(kind)
        if not x:
            return [lab, "—", "—", "—", "—"]
        return [lab, f"{x['ok_p20']} → {x['ok_p21']} / {x['n']}", f"+{x['better']} / −{x['worse']}", pv(x["p_mcnemar"]),
                f"{x['delta'] * 100:+.1f} [{x['ci95'][0] * 100:+.1f}, {x['ci95'][1] * 100:+.1f}]"]
    tags = [("Phase 20 版", "test_p20"), ("Phase 21 版（預設）", "test_p21"), ("Phase 21 不放大", "test_p21_noup")]
    s = S("測試集結果：Phase 20 版 vs Phase 21 版（兩版凍結、各跑一次）", "22", tag="原創",
          notes="測試集 40 張（每層 10 張）兩版各跑一次（凍結的 frozen/p20_webapp、frozen/p21_webapp），另外預先登記一個消融：Phase 21 版 UPSCALE=0。"
                "成對比較：每一項（GT 的一組配對或一個核銷欄位）兩版各一個對錯，McNemar 精確檢定 p = min(1, 2·Σ_{i ≤ min(b, c)} C(b + c, i) / 2^{b+c})，"
                "b、c 是只有一版對的項目數。同一張單據的項目不獨立，所以信賴區間用文件層級的 bootstrap：以單據為單位重抽 10,000 次（種子 20261209），"
                "Δ = (Σ 新版對 − Σ 舊版對) / Σ 項數，取 2.5 / 97.5 百分位數。左圖是各分層的配對正確率；右表是整體的成對比較。")
    cats = list(STRATA.values())
    ser = []
    for lab, t in tags:
        r = ET.get(t)
        if not r:
            continue
        per = r.get("per_doc") or {}
        vals = []
        for st in cats:
            ds = [v for d, v in per.items() if _st((gt.get(d) or {}).get("stratum", "")) == st]
            n = sum(v.get("pairs") or 0 for v in ds)
            vals.append(round(100 * sum(v.get("pair_ok") or 0 for v in ds) / n, 1) if n else 0)
        ser.append((lab, vals))
    if ser:
        bar_chart(s, 0.55, 1.3, 6.3, 3.6, cats, ser, [SLATE, SEAL, BLUE][:len(ser)], vmin=0, vmax=100, fmt='0', label_size=9, gap=60, overlap=-5,
                  title="各分層的配對正確率（%）")
    else:
        text(s, 0.55, 2.5, 6.3, 1.0, "（測試集評分中）", size=16, color=MUTED, align="c")
    rows = [["比較（測試集 40 張）", "對的項數", "+ / −", "McNemar p", "Δ 點 [95% CI]"]]
    rows.append(cmp_row("配對：P20 → P21", TC, "pair"))
    rows.append(cmp_row("核銷欄位：P20 → P21", TC, "field"))
    rows.append(cmp_row("配對：P21 不放大 → P21（③）", TN, "pair"))
    rows.append(cmp_row("核銷欄位：P21 不放大 → P21（③）", TN, "field"))
    rows.append(cmp_row("配對：P20 → P21 不放大（② ＋ ④）", TB, "pair"))
    rows.append(cmp_row("核銷欄位：P20 → P21 不放大（② ＋ ④）", TB, "field"))
    table(s, rows, 7.05, 1.3, 5.7, col_w=[2.1, 1.0, 0.7, 0.95, 0.95], size=9.5, row_h=0.46, hl_rows=(1, 2))
    acc = []
    for lab, t in tags:
        r = ET.get(t)
        if r:
            acc.append(f"{lab}：配對 {pc(r['pair_ok'])}（{round(r['pair_ok'] * r['pairs'])} / {r['pairs']}）、核銷欄位 {pc(r['field_ok'])}"
                       f"（{round(r['field_ok'] * r['fields'])} / {r['fields']}）")
    text(s, 0.55, 5.05, 12.2, 1.9, bullets(acc + [
        "{{開發集（台灣 15 張）79.2% vs 測試集 37.9%}}（配對；核銷欄位 79.6% vs 58.2%）→ 開發集的數字沒有轉移到新單據",
        "事後：③ 放大 0 / 40 頁觸發（行高中位數都 ≥ 18 px，③ 沒有被測到）；④ 沒有產生勾選配對；唯一改變的是 ② 的 1 項"], size=10.5), space=2)

    # ---------------------------------------------------------------- 7b 事後分析（看了測試輸出之後；不改變結果）
    PH = _j(P21 / "posthoc_taxonomy.json")
    if PH:
        s = S("事後分析：新單據的瓶頸是 key → value 配對，不是 OCR", "22", tag="原創",
              notes="這一頁是看了測試集輸出之後做的分析（事後），不改變上一頁預先登記的結果。Phase 21 版的 356 組 GT 配對逐一分類："
                    "正確；系統配對裡有這個 key 但值錯；系統有這個 key 但值被清空；系統沒有這個 key 的配對（再分成 key 與值在 OCR 的同一行、"
                    "key 在 OCR 裡但值在別行、key 根本不在 OCR 的文字裡）。OCR 讀得到值的比例比開發集還高（96.1% vs 84.7%），"
                    "但找得到 key 的只有 46.1%（開發集 89.6%）：詞庫與規則是看著開發集寫的，新格式（電子發票證明聯、收銀機發票、收據）的 key 寫法不同。"
                    "最大的一類是同一行沒有分隔符號的 key 與值（隨機碼 0579、賣方42500631）與一行好幾個單字 key（店0317 機01 序SA…）；"
                    "電子發票證明聯的「賣方」後面是統編，被當成店名的 key、8 位數字不合型別而被清空（10 張有 9 張）。"
                    "要修這些就要再看這些格式；修完之後只能用一批新的測試集驗證（這 40 張已經看過了）。")
        order = ["正確", "key 找到、值錯", "key 有、值被清空", "沒配對：key 與值在同一行", "沒配對：值在別行", "沒配對：key 不在 OCR 文字裡"]
        bys = PH.get("by_stratum") or {}
        sts = [k for k in STRATA.values() if any(_st(x) == k for x in bys)]
        rows = [["類別（Phase 21 版）"] + [x.split(" ")[0] for x in sts] + ["合計"]]
        for c in order:
            vals = [sum(v.get(c, 0) for x, v in bys.items() if _st(x) == st) for st in sts]
            rows.append([c] + [str(v) for v in vals] + [str(sum(vals))])
        tot = [sum(int(r[i]) for r in rows[1:]) for i in range(1, len(rows[0]))]
        rows.append(["項數"] + [str(t) for t in tot])
        table(s, rows, 0.55, 1.3, 7.0, col_w=[2.8, 0.8, 0.8, 0.8, 0.8, 1.0], size=10.5, row_h=0.44,
              align=["l", "c", "c", "c", "c", "c"], hl_rows=(3, 4, 5))
        rd = PH.get("readable") or {}
        _box(s, 7.8, 1.3, 4.95, 1.75, "測試集 vs 開發集（台灣 15 張）", [
            f"OCR 讀得到值：{{{{{pc(rd.get('test_value', 0))}}}}} vs {pc(rd.get('dev_value', 0))}",
            f"系統配對裡找得到 GT 的 key：{{{{{pc(rd.get('test_key', 0))}}}}} vs {pc(rd.get('dev_key', 0))}",
            f"配對正確：{pc(rd.get('test_ok', 0))} vs {pc(rd.get('dev_ok', 0))}"], size=11, fill=PALE_BLUE)
        _box(s, 7.8, 3.2, 4.95, 3.75, "例子（Phase 21 版的輸出）", [
            "「賣方:72644451」→ key 有、值被清空（電子發票 9 / 10 張：統編被當成店名的值）",
            "「隨機碼 0579」「賣方42500631」→ 沒有分隔符號，沒配對",
            "「店0317 機01 序SA1810270071」→ 一行 3 個單字 key",
            "收據「實收」「找零」「5件小計」→ 值在別行 / 別欄",
            "核銷欄位：發票號碼 19 / 20、日期 31 / 39、統編 15 / 23、總計 23 / 39、店名 15 / 36、單號 9 / 34",
            "店名的錯有一部分是定義不同：系統給登記的法定名稱（統一超商…分公司），GT 是品牌（7-ELEVEN）"], size=10.5)
        text(s, 0.55, 1.3 + 0.44 * len(rows) + 0.25, 7.0, 1.4, bullets([
            "{{事後}}：看了測試輸出之後的分析，不改變預先登記的結果",
            "修這些格式要再看它們 → 之後只能用{{一批新的測試集}}驗證（這 40 張已經看過）"], size=10.5), space=3)

    # ---------------------------------------------------------------- 8 輸出格式
    s = S("AxiomOCR 的輸出格式：E1–E6 寫進同一種頁面 JSON", "22", tag="原創",
          notes="每一頁的結果是一個 JSON 物件（網頁 API 的 pages[i]、部署包的下載、測試快取都是同一種）。E1 到 E6 不是各自輸出不同的格式，"
                "而是寫進同一個欄位物件的 values / canon 字典：values 是顯示用的值，canon 是正規化後的值（日期 YYYY-MM-DD、金額去千分位、統編 8 碼），"
                "鍵永遠是 E1、E1b、E2、E3、E4、E5、E6 七個，沒跑的系統是 null；只跑 E1 時每個文字行是一個欄位（layout_mode = lines）。"
                "flags 是 E4 / E5 的約束檢查（格式、列算術、整份算術、推導、知識層規則），gate 是每個系統的選擇性閘門（接受 / 送人工與機率）。"
                "lines 是整頁 OCR 的每一行（框、文字、分數），cells 是版面分析的格子。核銷固定欄位在 schema：category、doc_type、slots（每個欄位的值、來源、信心、"
                "是否待確認）、items（明細）、checks（算術 / 統編 / 期別檢查）、pairs（key → value 配對，含勾選框）；schema_by 依系統分開存（E1、E4、E5、E6）。"
                "其他可選的：checkboxes（勾選框）、upscale（③ 的放大倍數，座標以放大後為準）、einvoice_qr（電子發票 QR Code 解碼）、vlm_markdown（E6 的整頁轉錄）。"
                "一致性檢查（check_output_format.py）：透過網頁伺服器的 API，每張影像送 3 種計畫（只有 E1、到 E1b、E1–E6 全部），檢查頂層欄位、"
                "values / canon 的 7 個鍵、每個有跑的系統都有值、schema_by 每個系統的鍵相同、slots 每一項的鍵相同。")
    js = ('// 一頁一個物件；網頁 API 的 pages[i]、Python 的 res 相同\n'
          '{ "width": 1240, "height": 1754, "upscale": 2.0,\n'
          '  "fields": [ { "id": 0, "key": "total", "label": "總計",\n'
          '      "type": "amount", "roi": [x0, y0, x1, y1],\n'
          '      "values": { "E1": …, "E1b": …, "E2": …, "E3": …,\n'
          '                  "E4": …, "E5": …, "E6": … },\n'
          '      "canon":  { 同 7 個鍵：正規化後的值 },\n'
          '      "flags":  { "E4": {fmt_ok, row_ok, doc_ok, …},\n'
          '                  "E5": {…} },\n'
          '      "gate":   { "E4": {accept, p}, … },\n'
          '      "tracks": [ 4 條 TTA 軌 ＋ N-best ], … } ],\n'
          '  "lines": [ { "box": [x0,y0,x1,y1], "text": …, "score": … } ],\n'
          '  "cells": [ 版面分析的格子 ],\n'
          '  "summary": { "layout_mode", "timing": {…}, "plan": {…} },\n'
          '  "schema": { "category", "doc_type", "slots": [ {key,\n'
          '      label, value, src, conf, review} ], "items", "checks",\n'
          '      "missing", "pairs": [ {key, value, how, score} ] },\n'
          '  "schema_by": { "E1" | "E4" | "E5" | "E6": 同上 },\n'
          '  "checkboxes": […], "einvoice_qr": {…} }\n'
          '// 只跑 E1：每個文字行是一個欄位（layout_mode = lines），\n'
          '//   values 只有 E1 有值；schema_by = {"E1": …}\n'
          '// E1–E6 全部：同一個欄位的 values 有 7 個系統的值')
    rect(s, 0.55, 1.3, 6.45, 5.65, fill="1E2433", radius=0.03)
    text(s, 0.7, 1.42, 6.2, 5.45, js.split("\n"), size=10.5, color="E2E8F0", name=MONO, line=1.02, space=0)
    table(s, [["鍵", "內容"],
              ["values / canon", "{{7 個鍵 E1 … E6}}（沒跑 = null）：顯示值 / 正規化值"],
              ["flags、gate", "約束檢查（E4、E5）、選擇性閘門（接受 / 送人工）"],
              ["lines、cells", "整頁 OCR 的行（框、文字、分數）、版面格子"],
              ["schema", "核銷固定欄位：slots、items、checks、pairs"],
              ["schema_by", "依系統分開的 schema（E1、E4、E5、E6）"],
              ["可選", "checkboxes、upscale、einvoice_qr、vlm_markdown"]],
          7.2, 1.3, 5.55, col_w=[1.45, 4.1], size=10, row_h=0.36, align=["l", "l"])
    runs = OC.get("runs") or []
    if runs:
        n_ok = sum(1 for r in runs if r["ok"])
        imgs = sorted({r["image"] for r in runs})
        plans = {}
        for r in runs:
            plans.setdefault(r["plan"], set()).update(r["ran"])
        body = [f"{len(imgs)} 張影像 × 3 種計畫（只有 E1、到 E1b、E1–E6 全部）：{{{{{n_ok} / {len(runs)} 通過}}}}",
                "全部計畫的頂層欄位相同；values / canon 都是 7 個鍵；有跑的系統都有值",
                f"E1–E6 全部時實際跑了：{', '.join(sorted(plans.get('ALL', []), key=SYSTEMS.index))}",
                "schema_by 每個系統的鍵相同；slots 每一項的鍵相同"]
    else:
        body = ["（檢查中）透過網頁 API：只有 E1、到 E1b、E1–E6 全部 3 種計畫"]
    _box(s, 7.2, 3.95, 5.55, 3.0, "一致性檢查（check_output_format.py，網頁 API）", body, size=10.5, fill=PALE_BLUE)

    # ---------------------------------------------------------------- 9 發佈
    s = S("AxiomOCR 的發佈：GitHub 程式碼、Hugging Face 模型（公開）", "22", tag="原創",
          notes="程式碼放 GitHub（先私人，使用者確認後公開；公開前把 commit 的作者 email 改成 GitHub noreply、範例檔的真實電話改成假號碼）；.gitignore 先寫好：模型權重（safetensors、pdiparams、onnx、pkl…）、資料集、部署包 output\\、"
                "使用者的私人單據（參考資料\\、測試集的圖與 GT）、實驗快取（含私人單據的 OCR 文字）、密鑰都不進版控，提交前另外掃描 > 10 MB 的檔案。"
                "模型放 Hugging Face：E1 到 E6 各一個模型庫（公開），內容是部署包 output\\ 對應資料夾的最終權重與設定（排除 checkpoint-*、runs\\），"
                "每個都附模型卡：方法簡介、用到的模型與來源、授權（PaddleOCR Apache-2.0、H2O-Lightning-4B Apache-2.0、OCRia-1 是修改版 OpenRAIL-M，"
                "年營收超過 200 萬美元的組織商用要另外授權）、推論範例與 GitHub 連結。E5 依賴 E4 的知識層，E6 依賴 E4 / E5。")
    rows = [["倉庫", "內容", "大小", "授權（上游）"]]
    for r in RL.get("repos") or []:
        rows.append([r["name"], r["content"], r["size"], r["license"]])
    if len(rows) == 1:
        rows.append(["（發佈中）", "—", "—", "—"])
    table(s, rows, 0.55, 1.3, 12.2, col_w=[3.6, 5.0, 1.1, 2.5], size=9.5, row_h=0.4, align=["l", "l", "c", "l"])
    text(s, 0.55, 1.3 + 0.4 * len(rows) + 0.2, 12.2, 1.6, bullets([
        "不進版控：權重、資料集、部署包、私人單據（參考資料、測試集的圖與 GT）、含私人單據文字的實驗快取、密鑰；提交前掃描 > 10 MB",
        "模型卡：方法、用到的模型與來源、授權、推論範例、GitHub 連結；E5 / E6 另附上游的 LICENSE（OCRia-1 的使用限制照錄）",
        "E5 依賴 E4 的知識層；E6 依賴 E4 / E5 → 模型卡寫明要一起下載的倉庫"], size=10.5), space=3)

    # ---------------------------------------------------------------- 10 合計
    s = S("Phase 21 合計", "22", tag="原創",
          notes="每一項的做法、在哪裡驗證、結果與決定。① 是這一節最重要的結果：兩版凍結後在沒看過的 40 張台灣單據上各跑一次。"
                "② ③ ④ 都只在開發集上調，所有回歸（KV、師大、5 個資料集的固定欄位）都與關閉時相同或如實記錄代價；⑤ 是工具，部署電腦的數字要使用者帶回來。")
    t21 = TC.get("pair") or {}
    f21 = TC.get("field") or {}
    rows = [["#", "工作", "驗證", "結果", "決定"],
            ["①", "沒看過的台灣測試集（Commons 40 張）", "測試（只跑一次）",
             (f"配對 {t21['ok_p20']} → {t21['ok_p21']} / {t21['n']}（p = {pv(t21['p_mcnemar'])}）；欄位 {f21['ok_p20']} → {f21['ok_p21']} / {f21['n']}"
              if t21 and f21 else "（評分中）"), "兩版都報告"],
            ["②", "key 本身讀錯：CTC 候選的 LLR（τ = ln 10）", "台灣 15 張（開發）＋ 回歸", "配對 108 → 112 / 144（+4 / −0）；回歸不變", "{{採用}}（KEY_FUZZY）"],
            ["③", "字高 < 14 px 整頁放大 2 倍", "降解析度格點 ＋ 原生回歸", "開發集低解析度 +2 到 +6 點；原生中性；觸發頁慢 40–60%", "{{預設開}}（UPSCALE）"],
            ["④", "勾選框：方框 ＋ 勾 ＋ 選項型 key", "台灣 15 張 ＋ 1,152 頁誤報盤點", "+3 / −0；17 個假勾全被擋；回歸逐項相同", "{{採用}}（CHECKBOX）"],
            ["⑤", "measure.bat（LiLT 開 / 關、--cpus）", "開發機參考值", "部署電腦的數字要帶回來", "放進部署包"],
            ["—", "AxiomOCR：輸出格式、GitHub、Hugging Face", "check_output_format.py", "E1–E6 同一種頁面 JSON", "發佈（公開）"]]
    table(s, rows, 0.55, 1.3, 12.2, col_w=[0.45, 3.6, 2.4, 4.0, 1.75], size=10.5, row_h=0.6, align=["c", "l", "l", "l", "c"], hl_rows=(1,))
    text(s, 0.55, 5.75, 12.2, 1.2, bullets([
        "全部零 VLM（E5 的決策模型、E6 的 OCRia-1 都不用）；② ③ ④ 都有開關，關掉時與 Phase 20 版逐項相同",
        "{{測試集：Phase 21 的方法沒有可量測的效果}}；開發集 79.2% vs 測試集 37.9% 的落差是這一節最重要的發現（事後分析：瓶頸是新格式的 key → value 配對）"], size=10.5), space=3)


# =====================================================================================  第 23 節（總結）用的 Phase 21 內容
def _tc():
    return _j(P21 / "test_compare.json") or {}


def _sig(x):
    return x and x["p_mcnemar"] < 0.05


def test_line(kind="pair"):
    """「配對 a → b / n（+x / −y，p = …；Δ [CI]）」；沒有結果時 None。"""
    x = _tc().get(kind)
    if not x:
        return None
    return (f"{x['ok_p20']} → {x['ok_p21']} / {x['n']}（{x['ok_p20'] / x['n'] * 100:.1f} → {x['ok_p21'] / x['n'] * 100:.1f}%；"
            f"+{x['better']} / −{x['worse']}，p = {pv(x['p_mcnemar'])}；Δ {x['delta'] * 100:+.1f} 點 [{x['ci95'][0] * 100:+.1f}, {x['ci95'][1] * 100:+.1f}]）")


def onepage_bullet():
    p, f = test_line("pair"), test_line("field")
    if not p:
        return ("**結論 8（Phase 21）**：沒看過的台灣單據 40 張（Wikimedia Commons，兩版凍結各跑一次）當測試集；"
                "key 讀錯容錯、低解析度放大、勾選框都只在開發集上調（台灣 15 張配對 75.0% → 79.2%）")
    x, y = _tc()["pair"], _tc()["field"]
    return (f"**結論 8（Phase 21，沒看過的台灣單據 40 張，預先登記）**：Phase 20 → 21 版配對 {x['ok_p20'] / x['n'] * 100:.1f} → "
            f"{x['ok_p21'] / x['n'] * 100:.1f}%（+{x['better']} / −{x['worse']}，p = {pv(x['p_mcnemar'])}）、核銷欄位 {y['ok_p21'] / y['n'] * 100:.1f}% 不變 → "
            "Phase 21 的方法在新單據上沒有效果；開發集 79.2% vs 測試集 37.9%：瓶頸是新格式的 key → value 配對（OCR 讀得到值 96%）")


def tradeoff_row():
    x = _tc().get("pair")
    res = (f"測試集配對 {x['ok_p20'] / x['n'] * 100:.1f} → {x['ok_p21'] / x['n'] * 100:.1f}%（p = {pv(x['p_mcnemar'])}）；開發 79.2%"
           if x else "台灣 15 張配對 75.0 → 79.2%（開發）")
    return ["Phase 21", "key 讀錯的 CTC 候選 LLR、字高 < 14 px 才放大、勾選框（只接選項型 key）、measure.bat、兩版凍結的測試集",
            "字形像素相關 / 分類層 cosine 當相似度、放大門檻 16、固定 3 倍", res]


def expect_p21(D, S):
    TN = _j(P21 / "test_compare_noup.json") or {}
    pair, field = _tc().get("pair"), _tc().get("field")
    up = TN.get("pair")

    def verdict(x):
        if not x:
            return "（評分中）"
        if _sig(x) and x["delta"] > 0:
            return "✓"
        if x["better"] + x["worse"] == 0:
            return "✗（沒有差別）"
        return "✗（不顯著）" if x["delta"] >= 0 else "✗"
    gap = _j(P21 / "eval_test.json") or {}
    t21 = gap.get("test_p21")
    s = S("預期 vs 實際（Phase 21）", "23", tag="原創",
          notes="Phase 21 的假設與結果。開發集上的三個方法都如預期有效而且回歸不變；真正的問題是這些改進在沒看過的台灣單據上還剩多少，"
                "所以第一列是測試集的結果（兩版凍結、各跑一次、McNemar 精確檢定與文件層級 bootstrap）。"
                "③ 的消融（Phase 21 版 UPSCALE = 0 / 1）原本要回答「低解析度放大在真的低解析度照片上有沒有用」，但放大在測試集 0 / 40 頁觸發，所以沒有被測到。"
                "第三列是一個隱含的假設：開發集的數字能代表新單據。測試集的結果否定了它（79.2% vs 37.9%）。")
    rows = [["假設（事前）", "實際結果", "成立？"],
            ["Phase 21 版在沒看過的台灣單據上比 Phase 20 版好（配對）", test_line("pair") or "（評分中）", verdict(pair)],
            ["同上（核銷欄位）", test_line("field") or "（評分中）", verdict(field)],
            ["開發集的配對正確率能代表新單據（隱含的假設）",
             (f"開發集（台灣 15 張）79.2% vs 測試集 {pc(t21['pair_ok'])}；核銷欄位 79.6% vs {pc(t21['field_ok'])}" if t21 else "（評分中）"),
             "✗" if t21 else "（評分中）"],
            ["低解析度放大在真的低解析度照片上有用（③ 消融）",
             (f"P21 不放大 → P21：{up['ok_p20']} → {up['ok_p21']} / {up['n']}（+{up['better']} / −{up['worse']}）；事後：放大 0 / 40 頁觸發（字高都 ≥ 18 px）"
              if up else "（評分中）"), "未測到" if up and up["better"] + up["worse"] == 0 else verdict(up)],
            ["讀錯的 key 的正確字在辨識模型的候選裡（②）", "早 0.42 / 單 0.13、全 0.52 / 金 0.47、就 0.83 / 號 0.12；讀錯得離譜的不在（地 0.67 / 總 0.025）", "✓（部分）"],
            ["字形相似度能分辨讀錯的 key（②）", "像素相關：早–單 0.836 ≈ 隨機字對 p99 0.85；分類層 cosine 排第 22 → 只能用 CTC 機率", "✗"],
            ["放大對所有小字的頁都有幫助（③）", "好處集中在字高 < 14 px；FATURA（14 px）−6 項、WildReceipt +7 項，都不顯著", "部分"],
            ["勾選框偵測能讀出勾選的選項（④）", "台灣 15 張配對 112 → 114（+3 / −0）；全部開發頁「有勾」18 個只有 1 個真的 → 只接選項型 key 的保護擋掉 17 個", "✓（要有保護）"]]
    table(s, rows, 0.55, 1.3, 12.2, col_w=[4.3, 6.4, 1.5], size=10.5, row_h=0.58)


def conclusions_p21(D, S):
    p, f = test_line("pair"), test_line("field")
    s = S("結論（3 / 3）", "23", tag="原創",
          notes="第十一點是 Phase 21 最重要的結果：規則與知識層是看著開發集改的，在沒看過的台灣單據上要重新量；結果是方法本身沒有效果，而且開發集的水準不能代表新單據。第十二點是 Phase 21 的三個方法的共同點："
                "都是在既有資訊（辨識模型的 CTC 機率、影像幾何、字高）裡找證據，而且用保護條件限制誤報的代價。第十三點是發佈。")
    text(s, 0.55, 1.3, 12.2, 3.45, [
        {"t": "11. 沒看過的台灣單據：開發集的數字沒有轉移（Phase 21 測試集，40 張，預先登記）", "size": 15, "bold": True, "color": SEAL, "space": 2},
        {"t": (f"Phase 20 → 21 版：配對 {p}；核銷欄位 {f}。" if p else "（評分中）") +
              "Phase 21 的方法在新單據上沒有可量測的效果；開發集 79.2% vs 測試集 37.9%（核銷欄位 79.6% vs 58.2%）。"
              "事後分析：OCR 讀得到值 96%，但新格式的 key 只找到 46% → 瓶頸是 key → value 配對與詞庫的涵蓋。",
         "size": 12.5, "space": 9},
        {"t": "12. 證據要從既有的資訊來，誤報的代價要有保護（Phase 21）", "size": 15, "bold": True, "color": NAVY, "space": 2},
        {"t": "key 讀錯：辨識模型自己的 CTC 機率（LLR ≥ −ln 10），字形相似度分不出來；低解析度：只在字高 < 14 px 時放大；"
              "勾選框：偵測的誤報很多（有勾 18 個只有 1 個真的），只接選項型 key 就把誤報的代價降到 0。", "size": 12.5, "space": 9},
        {"t": "13. AxiomOCR：同一種輸出格式、程式碼與模型分開發佈", "size": 15, "bold": True, "color": NAVY, "space": 2},
        {"t": "E1–E6 寫進同一種頁面 JSON（values / canon 的 7 個鍵）；程式碼在 GitHub（公開，不含權重、資料集與私人單據），"
              "E1–E6 的權重與設定在 Hugging Face 的 7 個公開模型庫（附模型卡：來源、授權、推論範例）。", "size": 12.5},
    ], line=1.05)
    x = _tc().get("pair")
    stats = [((f"{x['ok_p20'] / x['n'] * 100:.1f} → {x['ok_p21'] / x['n'] * 100:.1f}%" if x else "評分中"),
              "測試集配對（Phase 20 → 21 版）", (f"+{x['better']} / −{x['worse']}，p = {pv(x['p_mcnemar'])}：沒有效果" if x else "兩版凍結、各跑一次")),
             ((f"79.2 vs {x['ok_p21'] / x['n'] * 100:.1f}%" if x else "79.2%"), "開發集 vs 測試集（配對）", "OCR 讀得到值 96%；key 只找到 46%"),
             ("1 ＋ 7", "GitHub 程式碼庫 ＋ HF 模型庫", "E1–E6 同一種輸出格式（AxiomOCR）")]
    for i, (big, lab, sub) in enumerate(stats):
        bx = 0.55 + i * 4.12
        rect(s, bx, 4.85, 3.92, 1.85, fill=LIGHT, radius=0.06)
        text(s, bx + 0.2, 4.95, 3.6, 0.75, big, size=30, bold=True, color=SEAL if i == 0 else NAVY)
        text(s, bx + 0.2, 5.72, 3.6, 0.4, lab, size=13, bold=True, color=INK)
        text(s, bx + 0.2, 6.12, 3.6, 0.45, sub, size=11, color=SLATE)


def limits_p21(D, S):
    s = S("限制（Phase 21）", "23", tag="原創",
          notes="Phase 21 另外的限制。測試集：Commons 擋原檔，只能下標準縮圖（S1、S2 寬 500 px），但單據佔滿畫面、字高都 ≥ 18 px，所以 ③ 的放大沒有觸發、沒有被測到；只有 40 張、每層 10 張，"
                "而且同一張單據的項目不獨立，所以用文件層級的 bootstrap；GT 由子代理看圖轉錄，看不清的字用 □。"
                "③ 的放大門檻 14 px 是看開發集定的；FATURA（回歸）有觸發的頁 −6 項。④ 的勾選框在淡框、陰影時偵測不到。"
                "⑤ 只有開發機的參考值，16 GB 部署電腦的數字要使用者量完帶回來。")
    for i, (title, items) in enumerate([
            ("測試集", ["只有 40 張（每層 10 張）→ 信賴區間寬；同一張的項目不獨立 → 文件層級 bootstrap",
                       "③ 沒有被測到：縮圖寬 500 px，但字高都 ≥ 18 px（0 / 40 頁觸發）",
                       "GT 由子代理看圖轉錄（看不清的字用 □）；勾選框的等價規則在評分前加上",
                       "已經看過這 40 張的輸出（事後分析）→ 之後的修改要另一批測試集驗證"]),
            ("方法", ["詞庫與規則看著開發集寫：新格式的 key 在測試集只找到 46%（電子發票證明聯、收據）",
                     "② 讀錯得離譜的 key（正確字不在前 8 名）救不回；簡體字不換（保守）",
                     "③ 門檻 14 px 看開發集定；FATURA 有觸發的頁 −6 項；觸發的頁慢 40–60%",
                     "④ 淡框、陰影、低解析度的方框偵測不到（高鐵證明第 2 列、票種欄）",
                     "全部零 VLM：手寫與印章字形的錯仍在"]),
            ("部署與發佈", ["⑤ 只有開發機的參考值；16 GB 部署電腦要量完帶回來",
                          "E6 在沒有 Triton 的 Windows 上改用不編譯的解碼（結果相同、較慢）",
                          "E6：OCRia-1 的整頁轉錄偶爾陷入重複（高鐵證明同一行 350 次）→ 融合把每行當成補抓的欄位（待修）",
                          "模型庫已公開：OCRia-1 的授權限制大組織商用（E6 附原授權檔）",
                          "本專案的參數（閘門、排序器、LiLT 店名）還沒選定授權"])]):
        x = 0.55 + i * 4.12
        rect(s, x, 1.4, 3.92, 5.4, fill=LIGHT, radius=0.05)
        text(s, x + 0.2, 1.5, 3.6, 0.5, title, size=17, bold=True, color=NAVY)
        text(s, x + 0.2, 2.1, 3.6, 4.6, bullets(items, size=12.5), space=8)


def next_steps(D, S):
    s = S("下一步", "23", tag="原創",
          notes="Phase 21 之後的下一步（全部零 VLM，除了第 7 項的 E6）。測試集的事後分析顯示新單據的瓶頸是 key → value 配對：第 1 項用新的開發單據"
                "（不是這 40 張測試集）補電子發票證明聯、收銀機發票、收據的格式；第 2 項是一批新的測試集，同樣的協定（凍結後只跑一次），"
                "這 40 張已經看過輸出，不能再當測試集宣稱。第 3 項：16 GB 部署電腦用 measure.bat 實測。第 4、5 項是事後分析看到的店名定義與期別 ↔ 日期；"
                "第 6 項是 LiLT 的延伸與日文單據；第 7 項是發佈前一致性檢查看到的 E6 問題：OCRia-1 的整頁轉錄在高鐵證明陷入重複，融合把 350 行重複都當成補抓的欄位。")
    table(s, [["#", "工作", "目的 / 預期", "狀態"],
              ["1", "新格式的 key → value 配對：電子發票證明聯（隨機碼 / 總計 / 賣方 = 統編 / 店 / 機 / 序）、沒有分隔符號的 inline key、"
                    "一行多個單字 key、收據的值在別行 → 用新的開發單據做",
               "測試集的錯 65% 是 key 在 OCR 裡但沒有配對（事後分析）", "下一步"],
              ["2", "一批新的測試集（Commons 另一批或自己掃描 / 拍照）→ 同樣的協定：凍結後只跑一次",
               "這 40 張已經看過輸出 → 第 1 項的效果只能用新的一批量", "下一步"],
              ["3", "16 GB 部署電腦實測：measure.bat（預設 / --cpus 4）→ 帶回 measure_report.txt",
               "開發機的參考值不能代表部署電腦；決定 LiLT 是否預設開", "等使用者"],
              ["4", "店名同時輸出印出來的品牌與營業登記的法定名稱；期別 ↔ 日期的年份修正", "7-ELEVEN vs 統一超商…分公司；2016 vs 期別 107 年", "之後"],
              ["5", "勾選框的淡框 / 陰影；讀錯得離譜的 key（版型先驗）", "高鐵證明第 2 列；「總」讀成「地」", "之後"],
              ["6", "LiLT 延伸到地址與 key → value 的關係（RE）；日文單據", "店名行已顯著較好；日本乘車證明 1 / 4", "之後"],
              ["7", "E6 整頁轉錄的重複截斷（連續重複的行截斷、補抓前去掉相同的行）→ 師大 10 張做 E6 回歸", "高鐵證明欄位 478 個、E6 約 5 分鐘", "之後"]],
          0.55, 1.3, 12.2, col_w=[0.55, 6.75, 3.9, 1.0], size=10.5, row_h=0.6, align=["c", "l", "l", "c"], hl_rows=(1, 2))
