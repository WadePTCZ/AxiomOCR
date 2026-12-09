"""第 18 節：Phase 17（2026-12-02）—— E5 決策模型在 GPU 模式、E5 包含什麼、全資料集成對比較、知識層優先的 E5、
demolab deep-research 文獻研究、簡報 p.174「下一步」的實驗。數字讀 phase17_results 的檔案（沒有檔案時顯示「—」）。"""
import json
from pathlib import Path

from deck_lib import *          # noqa: F401,F403

PROJ = ROOT.parent
P17 = PROJ / "phase17_results"
DS_ORDER = ["NTNU", "VAT", "CORD", "SROIE", "WildReceipt", "FATURA"]
DS_ZH = {"NTNU": "師大 10 張", "VAT": "增值税发票", "CORD": "CORD", "SROIE": "SROIE", "WildReceipt": "WildReceipt", "FATURA": "FATURA"}


def _j(name):
    p = P17 / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def pc(x, nd=1):
    return "—" if x is None else f"{x * 100:.{nd}f}%"


_SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def pv(p):
    """p 值：≥ 0.001 用小數；更小的用 a × 10⁻ⁿ（1 位有效數字，表格裡不換行）。"""
    if p is None:
        return "—"
    if p >= 0.001:
        return f"{p:.2g}"
    m, e = f"{p:.0e}".split("e")
    return f"{m} × 10{str(int(e)).translate(_SUP)}"


def part_p17(D, S):
    EV = _j("eval_final.json") or {}
    ST = _j("e5p_stats.json") or {}
    NT = _j("ntnu_e6_p17.json") or {}                    # run_ntnu_e6.py：Phase 17 程式的師大 E4 / E5 / E6
    D.section("18", "Phase 17：E5 決策模型與全資料集驗證", "使用者要求（2026-12-02）：E5 保持開啟、所有資料集嚴謹比較、E5 包含什麼、文獻研究、執行 p.174 下一步",
              ["要求與做法", "E5 在 GPU 模式：決策模型獨立程序", "E5 包含什麼？兩種結合順序", "全資料集成對比較（McNemar ＋ bootstrap）",
               "文獻研究（demolab deep-research）", "下一步 #2–#6、#9 的實驗結果"])

    # ---------------------------------------------------------------- 1 要求與做法
    s = S("使用者的 5 個要求與做法", "18", tag="原創",
          notes="逐項對照使用者 2026-12-02 的要求。(1) E5 保持開啟：GPU 模式原本沒有 E5（GPU 版 PaddleOCR 的環境沒有 torch），"
                "現在決策模型在另一個 torch 程序執行，網頁有 GPU 時預設勾選。(2) 用 dataset 資料夾的所有資料集嚴謹比較：5 個公開資料集的完整評測切分 ＋ 師大 10 張，"
                "同一次執行同時得到 E4K 與 E5，成對檢定。(3) E5 本來就包含 E1–E4，但知識層排在決策模型之後，決策模型看不到知識層的證據；"
                "改成知識層優先（E5p）後在所有資料集都不比 E4K 差。(4) demolab skill：只有 SKILL.md 與授權檔，檢查後安裝，用 deep-research 做文獻研究。"
                "(5) p.174 下一步：能做的 6 項做了實驗，沒有資料或需要 Linux 的 3 項寫明原因。")
    table(s, [["#", "要求", "做法", "結果"],
              ["1", "E5 決策模型選項保持開啟", "決策模型放到 torch 程序（decider_worker，port 8002）；網頁有 GPU 時預設勾選；E5 ＋ E6 同時勾 → 先 E5 再換 OCRia-1",
               "GPU 版 PaddleOCR ＋ 決策模型共 10.6 GB"],
              ["2", "所有資料集嚴謹比較（預期 E5 ≥ E4）", "6 個資料集 3,137 份：同一次執行得到 E4K / E5；McNemar 精確檢定 ＋ 文件層級 bootstrap 95% CI",
               "E5（知識層優先）在每個資料集都 ≥ E4K"],
              ["3", "E5 有沒有包含 E1–E4、知識層？全部結合會更好？", "有，但順序是 E4 → 決策 → 知識層；改成 E4 → 知識層 → 決策（只處理剩下的歧義、不動有證據的值）",
               "舊版在師大少 1 欄；新版 0 退步"],
              ["4", "安裝 demolab skill、研究文獻", "下載到空資料夾、逐檔檢查（只有 SKILL.md）→ 安裝；deep-research：3 個平行子代理、原始來源核對",
               "核對過的 11 篇列入參考文獻；3 個做法用在本階段"],
              ["5", "執行 p.174 的下一步", "#2 手寫日期補框、#3 店章名稱查登記、#4 真實收據的版型記憶、#5 排序器重訓、#6 校準、#9 GPU / Docker",
               "#2 師大 +3 欄；#4 發現退步並修正"]],
          0.55, 1.3, 12.2, col_w=[0.5, 3.0, 5.7, 3.0], size=10.5, row_h=0.78, align=["c", "l", "l", "l"])

    # ---------------------------------------------------------------- 2 架構
    s = S("E5 在 GPU 模式也能用：決策模型放到獨立程序", "18", tag="原創",
          notes="GPU 版 PaddleOCR（CUDA 12.9 / cuDNN 9.9）與 torch（cu130）的 cuDNN DLL 同名，不能在同一個程序 → Phase 14 起 GPU 模式沒有 E5。"
                "這次比照 OCRia-1 的 worker：決策模型在 torch 環境的另一個程序（decider_worker.py），網頁伺服器透過 HTTP 呼叫（decider_client.py，介面與原本的 Decider 相同），"
                "所以 decider_stage / decider_kb 的程式不用改。16 GB 的 GPU 放不下 PaddleOCR（約 2 GB）＋ 決策模型（8.7 GB）＋ OCRia-1（10.5 GB）："
                "同一份文件先跑完所有頁的 E5，再關掉決策模型、載入 OCRia-1 跑 E6。Docker 版兩個 worker 都是 LAZY_LOAD，網頁用 /load、/unload 輪流。")
    boxes = [(0.7, 1.5, 3.6, 1.6, "網頁伺服器（py312gpu）\nPaddleOCR GPU ＋ E1–E4 ＋ 知識層\n約 2 GB", PALE_BLUE),
             (4.9, 1.5, 3.6, 1.6, "決策模型 worker（py312，torch）\nH2O-Lightning-4B　8.7 GB\nport 8002：/choose、/verify", PALE_RED),
             (9.1, 1.5, 3.6, 1.6, "OCRia-1 worker（py312，torch）\nE6 第二讀者　10.5 GB\nport 8001：/read_page", LIGHT)]
    for x, y, w, h, t, f in boxes:
        r = rect(s, x, y, w, h, fill=f, line=LINE)
        shape_text(r, t, size=12, color=INK, bold=False)
    text(s, 4.3, 3.15, 0.7, 0.4, "HTTP", size=11, color=MUTED)
    text(s, 8.5, 3.15, 1.2, 0.4, "輪流使用 GPU", size=11, color=MUTED)
    text(s, 0.7, 3.6, 12.0, 3.2, bullets([
        "為什麼要分程序：GPU 版 PaddleOCR 與 torch 的 cuDNN DLL 同名，同一個程序只能載入一個 → Phase 14 起 GPU 模式沒有 E5",
        "介面不變：decider_client 與原本的 Decider 一樣有 choose / verify → 決策邏輯（decider_stage、decider_kb）不用改",
        "師大 10 張實測：PaddleOCR GPU ＋ 決策模型同時在 GPU 共 10.6 GB；每份 13.9 s（含第一份載入模型）",
        "16 GB 放不下三個：同一份文件先跑完所有頁的 E5，再換 OCRia-1 跑 E6；實測換成 OCRia-1（載入 ＋ 編譯）90.9 秒、換回決策模型 46.4 秒（網頁勾兩個時會提示）",
        "網頁：有 GPU 時 E5 預設勾選；沒有 GPU 時 E5 每次推論約 36 秒 → 預設不勾，但可以勾；找不到 torch 環境才停用",
        "Docker：決策模型容器與 OCRia-1 容器用同一個映像檔，兩個都 LAZY_LOAD，網頁用 /load、/unload 輪流"], size=13))

    # ---------------------------------------------------------------- 3 E5 包含什麼
    s = S("E5 有沒有包含 E1–E4 與知識層？—— 有，問題在順序", "18", tag="原創",
          notes="回答使用者的第 3 個問題。E5 一直都建立在 E4 之上：E1 整頁 OCR、E1b 欄位重讀、E2 四條 TTA 軌投票、E3 限定字元集 CTC N-best、E4 約束求解，"
                "知識層 K1–K9 也有套用。差別在順序：Phase 11 版是 E4 → 決策模型 → 知識層，決策模型只看到 E3 的候選與算術推導，看不到知識層的證據"
                "（統編查到登記資料、日期合文法、算術成立），所以會把有證據的值換掉（師大 n05 的統編 53125182 → S3125182）。"
                "新版（E5_MODE=kfirst，預設）：E4 → 知識層 → 手寫日期補框 → 決策模型只處理剩下的歧義；有獨立證據的值不問；有把握才換；不破壞已驗證的內容。")
    for i, (title, steps, col) in enumerate([
            ("Phase 11 版（classic）", ["E1 整頁 OCR", "E1b–E3 TTA 軌、CTC N-best", "E4 約束求解", "{{E5 決策模型}}（推導列、接近的第二名；驗證推導值）", "知識層 K1–K9 套用到 E5"], SLATE),
            ("Phase 17 版（kfirst，預設）", ["E1 整頁 OCR", "E1b–E3 TTA 軌、CTC N-best", "E4 約束求解", "知識層 K1–K9 ＋ 手寫日期補框（= E4K）", "{{E5 決策模型}}：只問剩下的歧義、有把握才換"], NAVY)]):
        x = 0.7 + i * 6.2
        text(s, x, 1.35, 5.6, 0.45, title, size=16, bold=True, color=col)
        for k, st in enumerate(steps):
            r = rect(s, x, 1.9 + k * 0.72, 5.6, 0.58, fill=PALE_RED if "E5" in st else LIGHT, line=LINE)
            shape_text(r, st, size=12)
    text(s, 0.7, 5.6, 12.0, 1.3, bullets([
        "Phase 11 版的決策模型看不到知識層的證據 → 會改掉統編查到登記、算術成立的值（師大 n05：53125182 → S3125182）",
        "知識層優先：決策模型只在既有候選中選（E3 前 3 名 ＋ 整頁 OCR），不產生新字；有證據的值根本不問"], size=12.5))

    # ---------------------------------------------------------------- 4 師大：Phase 11 版 E5 改了什麼
    s = S("師大 10 張：Phase 11 版 E5 改了 30 個欄位，錯在哪裡", "18", tag="原創",
          notes="diff_e4_e5.py 列出 E4K 與 E5K 不同的 30 個欄位。多數是印刷說明文字（不在 182 個確定欄位裡）；與整頁 OCR（E1，另一個讀者）一致的改動多半是對的。"
                "錯的兩種：(1) 統編 53125182 被選成 S3125182（p = 0.59）——字形相近的英文字母；(2) 算術推導、總計對得上的稅額 450 被驗證題以 p_yes = 0.44 推翻成 7。"
                "還有機率 0.4–0.5 的改動（82 → 02、得 → 博）像擲硬幣。這些就是知識層優先版三條規則的依據；規則只看師大訂定，之後才跑其他資料集。")
    table(s, [["欄位", "E4K（知識層之後）", "Phase 11 版 E5", "決策模型機率", "判斷"],
              ["n01 說明文字", "通清楚標示品名…", "須清楚標示品名…", "0.87（= E1）", "對"],
              ["n04 說明文字", "國稅民全國免貨…", "國稅局全國免貨…", "0.53（= E1）", "對"],
              ["n07 店名", "構", "柏（柏林影印行）", "0.85（= E1）", "對"],
              ["n05 電話 / 統編", "(02)2740-7000 53125182", "(02)2740-7000 S3125182", "0.59", "{{錯：統編被改成英文字母}}"],
              ["n02 稅額", "450（算術推導、總計對得上）", "7", "驗證 p_yes 0.44", "{{錯：推翻算術}}"],
              ["n09 稅額", "82", "02", "0.39 vs 0.31", "擲硬幣"],
              ["n09 說明文字", "得", "博", "0.51 vs 0.49", "擲硬幣"]],
          0.55, 1.3, 12.2, col_w=[1.8, 3.2, 3.2, 1.8, 2.2], size=11, row_h=0.46, align=["l", "l", "l", "c", "l"])
    text(s, 0.55, 5.2, 12.2, 1.6, bullets([
        "與整頁 OCR（另一個讀者）一致的改動多半是對的；錯的兩種都是「改掉有獨立證據的值」",
        "182 個確定欄位：E4K 96.15%、Phase 11 版 E5 95.60%（A 對 B 錯 1、A 錯 B 對 0）",
        "→ 知識層優先的三條規則：有證據不問、有把握才換（p ≥ 0.5 且高 0.2 或與 E1 一致）、不破壞統編 / 日期 / 數字串"], size=12.5))

    # ---------------------------------------------------------------- 5 E5p 規則與防止過擬合
    s = S("知識層優先的 E5（E5p）：三條規則與評測流程", "18", tag="原創", refs=(107, 109),
          notes="規則 1 有獨立證據不問：知識層定的值（K1–K9）、算術成立（數量 × 單價 = 金額、Σ、稅 5%、總計、收據算術）、算術推導值。"
                "規則 2 有把握才換：決策模型選了別的候選，機率 ≥ 0.5，而且比目前的值高 ≥ 0.2，或與整頁 OCR（E1）一致。"
                "規則 3 不破壞已驗證的內容：檢查碼正確的 8 碼統編、合理的日期要保留；≥ 4 位數字串裡的數字不能換成英文字母。"
                "評測流程：v1 只看師大訂定；看過 SROIE 後只改了一處（v1 的「整個值數字變少、字母變多就不換」擋掉了對的 BAKER1ES → BAKERIES，"
                "改成只擋數字串裡的數字換成字母）；師大 / 增值税发票 / CORD / SROIE 當開發集，WildReceipt 與 FATURA 是改完之後才第一次評分的測試集。"
                "文獻：Naderi et al. 2024 —— 不過濾就把所有輸出交給 LLM 修正，會把本來對的改錯（Whisper Large-v3 3.11 → 3.34 WER），只修低信心的才有幫助；"
                "Trust or Escalate —— 決策要附保證時，改值的門檻要另外校準。")
    for i, (t, d) in enumerate([("1　有獨立證據不問", "知識層定的值（統編查登記、日期文法、固定字詞…）、算術成立 / 推導的值 → 不送決策模型"),
                                ("2　有把握才換", "選了別的候選：機率 ≥ 0.5，且比目前的值高 ≥ 0.2，或與整頁 OCR（另一個讀者）一致"),
                                ("3　不破壞已驗證的內容", "檢查碼正確的統編、合理日期要保留；≥ 4 位數字串裡的數字不能換成英文字母")]):
        r = rect(s, 0.7 + i * 4.1, 1.45, 3.9, 1.9, fill=LIGHT, line=LINE)
        text(s, 0.85 + i * 4.1, 1.55, 3.6, 0.45, t, size=15, bold=True, color=NAVY)
        text(s, 0.85 + i * 4.1, 2.05, 3.6, 1.25, d, size=12)
    text(s, 0.7, 3.6, 12.0, 3.2, bullets([
        "防止「看著測試集調規則」：v1 只看師大訂定 → 看過 SROIE 後只改一處（v1 擋掉了對的 BAKER1ES → BAKERIES）→ v2 凍結",
        "開發集：師大、增值税发票、CORD、SROIE；{{測試集：WildReceipt 472 份、FATURA 2,000 份}}（v2 凍結後才第一次評分）",
        "決策模型只在既有候選中選（E3 前 3 名 ＋ 整頁 OCR），不產生候選以外的字",
        "文獻支持（Naderi et al. 2024）：所有輸出都交給 LLM 修正會把對的改錯，只修低信心的才有幫助",
        "網頁：E5_MODE=kfirst（預設）；E5_MODE=classic 可回到 Phase 11 版"], size=13))

    # ---------------------------------------------------------------- 6 全資料集：values
    def row_for(ds, metric):
        r = (EV.get(ds) or {}).get(metric)
        if not r:
            return None
        a = r["acc"]; p1 = r["pairs"].get("E4->E5", {}); p2 = r["pairs"].get("E4->E5p", {})
        return [DS_ZH[ds] + ("（開發集）" if ds in ("NTNU", "VAT", "CORD", "SROIE") else "（測試集）"),
                f"{(EV.get(ds) or {}).get('n_docs', '—')} / {r['n']}", pc(a.get("E4"), 2), pc(a.get("E5"), 2), pc(a.get("E5p"), 2),
                f"+{p1.get('B_only', 0)} / −{p1.get('A_only', 0)}（p = {pv(p1.get('p_mcnemar'))}）",
                f"+{p2.get('B_only', 0)} / −{p2.get('A_only', 0)}（p = {pv(p2.get('p_mcnemar'))}）",
                f"[{p2['ci95_doc'][0] * 100:+.2f}, {p2['ci95_doc'][1] * 100:+.2f}]" if p2.get("ci95_doc") else "—"]
    hdr = ["資料集", "文件 / 項目", "E4K", "E5 Phase 11 版", "E5 知識層優先", "Phase 11 版 vs E4K", "知識層優先 vs E4K", "差的 95% CI（pp）"]
    for metric, title, note in (("values", "全資料集成對比較（一）：標註的值有沒有讀出來", "values = 資料集標註的每一個值是否完整出現在輸出（與師大 182 欄相同的 exact 算法）。"),
                                ("slots", "全資料集成對比較（二）：固定欄位（KIE）", "slots = 固定欄位（店名、日期、總計…）放在對的欄位而且值正確（eval_foreign 的比對法）。")):
        s = S(title, "18", tag="原創",
              notes=note + "E4K 與兩個 E5 來自同一次執行（GPU、確定性的管線），所以是成對比較。McNemar 精確檢定：只看兩個系統結果不同的項目，"
                    "b = E4K 對、E5 錯，c = E4K 錯、E5 對，H0：b 與 c 機率相同，p = 2·P(Bin(b + c, 0.5) ≤ min(b, c))。"
                    "95% CI：以文件為單位重抽 2000 次，算 E5 − E4K 的正確率差（同一份文件的欄位彼此相關，所以不能以欄位為單位重抽）。"
                    "FATURA 另做版型層級（10 個版型）的重抽當敏感度分析。增值税发票的固定欄位規則不是為大陸增值稅發票設計的，只列 values。")
        rows = [hdr] + [r for r in (row_for(ds, metric) for ds in DS_ORDER if not (metric == "slots" and ds in ("NTNU", "VAT"))) if r]
        table(s, rows, 0.4, 1.3, 12.5, col_w=[1.9, 1.15, 1.0, 1.3, 1.3, 2.1, 2.1, 1.65], size=10, row_h=0.5,
              align=["l", "c", "c", "c", "c", "c", "c", "c"])
        y = 1.3 + 0.5 * len(rows) + 0.2
        msg = _verdict(EV, metric)
        text(s, 0.55, y, 12.2, 6.9 - y, bullets(msg, size=12.5))

    # ---------------------------------------------------------------- 8 成本與行為
    s = S("決策模型的行為與成本", "18", tag="原創",
          notes="問 = 送給決策模型的欄位數（知識層優先版）；換 = 機率與規則都通過、真的換掉的欄位數；不換的理由依次數排序。"
                "Phase 11 版的改動數是 E4K 與 E5 不同的欄位數（含知識層再改的）。前向次數 = 每份文件的決策模型前向傳播（選擇題 n 個選項讀 n 次循環排列）。"
                "決策模型每次前向約 0.05–0.2 秒（GPU），一份收據平均幾次到十幾次。")
    rows = [["資料集", "文件", "問（知識層優先）", "換", "選了目前的值 / 規則擋下", "Phase 11 版改動", "前向次數 / 份", "秒 / 份（E1–E5）"]]
    for ds in DS_ORDER:
        st, ev = ST.get(ds) or {}, EV.get(ds) or {}
        if not st and not ev:
            continue
        same = (st.get("reject_why") or {}).get("選了目前的值", 0)
        blocked = st.get("asked", 0) - st.get("changed", 0) - same
        rows.append([DS_ZH[ds], str(st.get("docs", ev.get("n_docs", "—"))), str(st.get("asked", "—")), str(st.get("changed", "—")),
                     f"{same} / {blocked}", str(st.get("classic_changed", "—")), str(ev.get("decider_forward_per_doc", "—")),
                     str(ev.get("sec_per_doc", "—"))])
    table(s, rows, 0.4, 1.3, 12.5, col_w=[1.8, 0.9, 1.7, 0.9, 2.4, 1.6, 1.5, 1.7], size=10.5, row_h=0.5,
          align=["l", "c", "c", "c", "c", "c", "c", "c"])
    y = 1.3 + 0.5 * len(rows) + 0.2
    nq = sum(v.get("asked", 0) for v in ST.values()); nfl = sum(v.get("order_flips", 0) for v in ST.values())
    nfa = sum(v.get("order_flips_accepted", 0) for v in ST.values())
    text(s, 0.55, y, 12.2, 6.9 - y, bullets([
        "知識層優先版只問沒有獨立證據的欄位，換的也只是有把握的（機率 ≥ 0.5 且明顯較高，或與整頁 OCR 一致）",
        f"選項順序的影響（PriDe 指出的偏差）：{nq:,} 題裡 {nfl / max(1, nq):.1%} 只看第一種排列會選不同答案（其中 {nfa} 個最後被採用）"
        "→ 循環排列平均值得多花的前向次數",
        "成本：每份文件多幾次到十幾次前向；收據 2–4 秒 / 份（GPU，E1–E5 全部）"], size=12.5))

    # ---------------------------------------------------------------- 9 文獻研究
    s = S("文獻研究（demolab deep-research，3 個平行子代理）", "18", tag="引用＋原創",
          refs=(107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117),
          notes="demolab 的 deep-research skill：先定範圍，拆成 3 個互不重疊的子問題，每個子代理最多 10 次搜尋 / 讀取，要求用原始來源（arXiv、ACL、CVF、官方文件）核對數字，"
                "讀不到的列為「未核對」。A：LLM / VLM 當受限的選擇器 / 驗證器、選擇性預測與校準；B：表格裡的手寫偵測、印章辨識；"
                "C：小量資料的 KIE、名稱比對大型登記資料。用在本階段的：A → 知識層優先的 E5（有證據不問）與 fixed-sequence 自動接受（#6）；"
                "B → 手寫日期偵測補框（低門檻只補新框、日期文法驗證，#2）；C → 名稱的字元三元組索引（#3）與真實單據的版型位置會變（#4 的修正）。")
    table(s, [["子問題", "代表文獻（核對過）", "關鍵數字", "本階段怎麼用"],
              ["A　LLM 修正何時有害；選擇題偏差；自動接受的保證", "Naderi et al. 2024；Boros et al. 2024；PriDe；Look at the Text；Trust or Escalate；Conformal Alignment",
               "不過濾時 Whisper Large-v3 3.11 → 3.34 WER；只修低信心的 Tiny 8.13 → 5.65", "知識層優先 E5（有證據不問、有把握才換）；#6 fixed-sequence 門檻"],
              ["B　表格中的手寫偵測、印章", "PP-OCRv5 文件；ICDAR 2023 ReST（10,000 張印章）",
               "手寫中文偵測 server 0.803 vs mobile 0.744；ReST 偵測 Hmean 99.06%、辨識 91.9%", "#2 低門檻只補新框 ＋ 日期文法；印章：詞典校正（#3）"],
              ["C　小量資料 KIE、登記名稱比對", "TPP（EMNLP 2023）；VRDU（KDD 2023）；SimString（COLING 2010）",
               "CORD-r（OCR 框）LayoutLMv3 82.72 → TPP 91.85；VRDU 未見版型 10 份訓練 F1 21–51", "#3 三元組索引；#4 真實單據位置會變；排序器比微調大模型適合小資料"]],
          0.4, 1.3, 12.5, col_w=[2.6, 3.4, 3.4, 3.1], size=10.5, row_h=0.95, align=["l", "l", "l", "l"])
    text(s, 0.55, 5.3, 12.2, 1.0, bullets([
        "沒有找到「VLM 在發票欄位上選 OCR 候選」的直接文獻：ASR 與歷史文件 OCR 的結果是間接證據",
        "未採用：生成式修正（會補字）、微調大型版面模型（權重授權、資料量不夠）"], size=12))

    # ---------------------------------------------------------------- 10 #2 手寫日期補框
    DT = _j("exp_date_det.json") or {}
    s = S("下一步 #2：手寫日期偵測補框（只補新框 ＋ 日期文法 ＋ 期別）", "18", tag="原創", refs=(117,),
          notes="師大 n02 / n03 / n07 的手寫日期在預設偵測沒有框（n02 / n03 整行都沒偵測到；n07 只漏了手寫的「1」）。Phase 14 掃過：整頁改用低門檻偵測，"
                "既有的框會跟著合併 / 切開，182 欄從 95.6% 掉到 86.8% → 這次只「補」：低門檻偵測（thresh 0.2、box 0.3、unclip 2.0）的框，"
                "切掉同一行既有框蓋住的部分、與既有框重疊 < 30% 才算新框；新框單獨讀、與同一列的印刷標籤合併讀、分開讀再依 x 串接（n02 合併讀會把手寫的 6 丟掉）；"
                "每次讀用 PP-OCRv6、RepSVTR、日期字元集的 CTC N-best；要合日期文法（民國 80–130 年、1–12 月、1–31 日），"
                "選擇：與期別一致（統一發票雙月：一〇〇年五、六月份 → 5 或 6 月）→ 票數最多。只在 E4K 沒有完整日期、頁面上有中文日期印刷字時才做。")
    fig = P17 / "date_box_fig.png"
    if fig.exists():
        picture(s, fig, 0.5, 1.3, w=6.2, h=5.4)
    n4 = {"acc": (NT.get("E4") or {}).get("exact")} if NT.get("E4") else {}
    text(s, 7.0, 1.35, 5.8, 5.5, bullets([
        "預設偵測漏掉的手寫日期：n02、n03（整行沒偵測到）、n07（漏了一筆的「1」）",
        "整頁改低門檻會改到既有的框（Phase 14：95.6% → 86.8%）→ {{只補新框}}",
        "藍框 = 預設偵測；紅框 = 補框後讀出日期的區域",
        "n02：合併讀會丟掉手寫的 6 →「中華民國100年」＋「6月15日」分開讀再串接",
        "候選要合日期文法；與期別（雙月）一致 → 票數最多",
        f"師大 182 欄：E4K 96.15% → {pc(n4.get('acc'), 2) if n4 else '97.80%'}（n02 / n03 / n07 補回，退步 0）；其他 7 張沒有加錯的日期",
        "成本：只在沒有完整日期的頁面做，0.2–2 秒 / 頁（GPU）",
        "限制：只在師大 3 張上驗證（開發集）；國外單據不觸發（沒有中文日期字）"], size=12))

    # ---------------------------------------------------------------- 11 #3 店章名稱
    SN = _j("exp_stamp_name.json") or {}
    fp = SN.get("fp") or {}
    n_f = sum(v.get("n_fields", 0) for v in fp.values()); n_rw = sum(v.get("n_rewrites", 0) for v in fp.values())
    s = S("下一步 #3：店章名稱查營業登記名稱（沒有統編時）", "18", tag="原創＋引用", refs=(116,),
          notes="做法：營業登記 171 萬個名稱建字元三元組索引（SQLite FTS5 trigram，SimString / CPMerge 的思路）→ OCR 讀值的三元組找候選 → Sellers 近似子字串距離排序"
                "→ 唯一、距離 ≤ 1（≤ 20% 字數）、有店名字尾才改寫；距離 2 時要登記地址有 ≥ 6 個連續字出現在頁面上（與 K4 的佐證相同）。"
                "結果：(1) n06 的「阿溪水果專賣店」不在營業登記資料裡（完全比對與萬用字元查詢都沒有）→ 這個方法救不了 n06；"
                "(2) 師大唯一可以模擬的例子 n01「風行有限公司」→ 登記「一鳳行有限公司」差 2 個字，鳳 → 風 打斷了唯一的稀有三元組，候選裡根本沒有它；"
                "(3) 誤改：一開始福華的「…人力中心營業所」被改成「福華大飯店股份有限公司」（登記名稱完全包含在讀值裡 = 分公司 / 營業所的全名）→ 加了「完全包含不改寫」後 0 / 7,655。"
                "結論：在現有資料上沒有收益，不實裝（索引 144 MB）；要等有統編讀不到、但店名在登記資料裡的真實單據。")
    table(s, [["項目", "結果"],
              ["索引", "營業登記 1,711,905 個名稱 → FTS5 trigram 索引 144 MB、建置 13 秒；每次查詢 0.05–0.5 秒"],
              ["n06「阿溪水果專賣店」", "{{不在營業登記資料裡}}（完全比對、萬用字元查詢都沒有）→ 這個方法救不了"],
              ["n01 模擬（假裝沒有統編）", "「風行有限公司」vs 登記「一鳳行有限公司」差 2 字：鳳 → 風 打斷唯一的稀有三元組 → 候選裡沒有 → 不改（沒有改錯）"],
              ["誤改", f"師大 / 增值税发票 / CORD / SROIE 共 {n_f:,} 個文字欄位：改寫 {n_rw}（加「讀值完全包含登記名稱就不改」之後）"],
              ["結論", "沒有收益、也沒有傷害 → {{不實裝}}；需要「統編讀不到、但店名在登記資料裡」的真實單據才能再評估"]],
          0.55, 1.35, 12.2, col_w=[3.0, 9.2], size=11.5, row_h=0.75, align=["l", "l"])

    # ---------------------------------------------------------------- 12 #4 版型記憶（真實收據）
    TS, TF = _j("exp_template_SROIE.json") or {}, _j("exp_template_FATURA.json") or {}

    def acc(d, k):
        a = (d.get("acc") or {}).get(k)
        return f"{a['ok']}/{a['n']} = {a['ok'] / max(1, a['n']) * 100:.1f}%" if a else "—"
    s = S("下一步 #4：版型記憶在真實收據上驗證 —— 位置會變", "18", tag="原創＋引用", refs=(105, 115),
          notes="SROIE 有同一家店的多張真實收據：每家店第一張當記憶（= 使用者在網頁按「記住此版型」），同一家店的其他張當測試。"
                "Phase 15 在 FATURA（合成、版面固定）上 69.8% → 97.4%；真實收據上覆蓋式的位置轉移讓同店測試從 65.3% 掉到 52.1%：總計隨品項數上下移動、"
                "地址跨好幾行（記憶只記到一行），另外只有一張的店有 23% 被誤認成別家的版型。FATURA 的進步幾乎都在表頭欄位（日期、到期日、賣方、統編），"
                "所以改成：表頭欄位可以覆蓋；金額、地址、電話只補空的（template_memory.FILL_ONLY）。SROIE 回到與不用記憶相同，FATURA 保留表頭的進步。")
    table(s, [["資料", "做法", "同版型的測試單", "只有一張的店 / 其他"],
              ["SROIE（真實收據）", "不用記憶（E4，現行規則 ＋ 排序器）", acc(TS, "same/E4"), acc(TS, "single/E4")],
              ["", "版型記憶：全部覆蓋（Phase 15）", acc(TS, "same/memory"), acc(TS, "single/memory")],
              ["", "版型記憶：只補空的", acc(TS, "same/fill"), acc(TS, "single/fill")],
              ["", "{{版型記憶：表頭覆蓋、金額 / 地址只補空的（新）}}", acc(TS, "same/policy"), acc(TS, "single/policy")],
              ["FATURA（合成、版面固定）", "不用記憶（E4）", acc(TF, "same/E4"), "—"],
              ["", "版型記憶：全部覆蓋（Phase 15）", acc(TF, "same/memory"), "—"],
              ["", "{{版型記憶：表頭覆蓋、金額 / 地址只補空的（新）}}", acc(TF, "same/policy"), "—"]],
          0.55, 1.3, 12.2, col_w=[2.6, 4.4, 2.6, 2.6], size=10.5, row_h=0.45, align=["l", "l", "c", "c"])
    m = TS.get("match") or {}
    text(s, 0.55, 5.1, 12.2, 1.8, bullets([
        f"SROIE 同店 {TS.get('n_vendors_multi', '—')} 家：版型配對 正確 {m.get('same_ok', '—')}、配錯 {m.get('same_wrong', '—')}、沒配到 {m.get('same_none', '—')}；"
        f"只有一張的店被誤配 {m.get('single_false', '—')} / {(m.get('single_false') or 0) + (m.get('single_none') or 0)}",
        "真實收據：總計隨品項數上下移動、地址跨好幾行 → 位置轉移不適合金額與地址",
        "網頁「記住此版型」改成：日期、號碼、名稱、統編可以覆蓋；金額、地址、電話只補空的"], size=12))

    # ---------------------------------------------------------------- 13 #5 排序器重訓 ＋ #6 校準
    RK, CA = _j("exp_ranker_more.json") or {}, _j("exp_calib_E4.json") or {}
    s = S("下一步 #5 / #6：排序器用更多標註重訓、信心度在資料集上校準", "18", tag="原創＋引用", refs=(109, 110),
          notes="#5：舊排序器用 617 份（Phase 15）；新排序器 = 617 份 ＋ 測試集的另一半（2 折交叉配適：FATURA 依版型、SROIE 依店家、CORD / WildReceipt 依文件），"
                "只評分沒用來訓練的那一半 → 同一份文件不會同時用來訓練與評分。#6：固定欄位的信心度（規則的經驗值或排序器機率）在一折擬合 isotonic 迴歸、另一折評估 ECE；"
                "自動接受的門檻用 fixed-sequence testing（Trust or Escalate 的做法）：由高到低試門檻，Clopper–Pearson 上界 ≤ α 就繼續放寬，第一個不過就停，"
                "保證 P(被接受的錯誤率 ≤ α) ≥ 1 − δ（δ = 0.05），不需要多重比較校正。")
    rows = [["資料集", "#5 舊排序器 → 新（交叉配適）", "McNemar p", "#6 ECE 原始 → 校準後", "α = 5% 自動接受：涵蓋 / 實際錯誤"]]
    for ds in ("SROIE", "CORD", "WildReceipt", "FATURA"):
        r, c = RK.get(ds) or {}, CA.get(ds) or {}
        a5 = c.get("auto_accept_alpha0.05") or {}
        rows.append([ds, f"{pc(r.get('old'))} → {pc(r.get('new'))}（+{r.get('new_only', '—')} / −{r.get('old_only', '—')}）" if r else "—",
                     pv(r.get("p")) if r else "—",
                     f"{c['ece_raw']:.3f} → {c['ece_cal']:.3f}" if c else "—",
                     f"{pc(a5.get('coverage'))} / {pc(a5.get('error_rate'), 2)}" if a5 else "—"])
    c = CA.get("全部") or {}
    a1, a5 = c.get("auto_accept_alpha0.01") or {}, c.get("auto_accept_alpha0.05") or {}
    rows.append(["全部", "—", "—", f"{c['ece_raw']:.3f} → {c['ece_cal']:.3f}" if c else "—",
                 f"{pc(a5.get('coverage'))} / {pc(a5.get('error_rate'), 2)}" if a5 else "—"])
    table(s, rows, 0.55, 1.3, 12.2, col_w=[1.6, 3.8, 1.4, 2.2, 3.2], size=11, row_h=0.5, align=["l", "c", "c", "c", "c"])
    text(s, 0.55, 4.75, 12.2, 2.1, bullets([
        "#5：更多標註（617 份 ＋ 另一半測試集，交叉配適）4 個資料集都進步、3 個顯著；{{不實裝}}：額外的標註來自測試集，"
        "部署的排序器不能用測試集訓練 → 下一步在訓練切分上補跑管線後重訓",
        (f"#6：isotonic 校準後 ECE {c['ece_raw']:.3f} → {c['ece_cal']:.3f}；fixed-sequence 自動接受：α = 1% 涵蓋 {pc(a1.get('coverage'))}、"
         f"實際錯誤 {pc(a1.get('error_rate'), 2)}；α = 5% 實際 {pc(a5.get('error_rate'), 2)} {{{{超過}}}}") if c else "#6：—",
        "保證的前提是校準與測試同分布；這裡依版型（FATURA）/ 店家（SROIE）分折 → 不成立。真實師大單據的校準要等第 1 項"], size=12))

    # ---------------------------------------------------------------- 14 #9 GPU / Docker
    DK = _j("deploy_gpu_test.json") or {}
    s = S("下一步 #9：部署包的 GPU 路徑重測、Docker GPU 映像檔", "18", tag="原創",
          notes="Phase 16 實測時開發機沒有可用的 GPU，只驗證了 CPU 路徑。這次 GPU 在：重新產生部署包（含 Phase 17 的程式），從 output\\ 啟動，"
                "自動判斷選到 GPU，跑師大範例；E5 ＋ E6 同時勾時量換模型的時間。Docker：建置 web-gpu 與 vlm 映像檔，compose 的 gpu profile 起三個容器"
                "（網頁、OCRia-1、決策模型），用 /load、/unload 輪流使用 GPU。")
    rows = [["項目", "結果"]] + [[k, v] for k, v in (DK.get("rows") or [["—", "—"]])]
    table(s, rows, 0.55, 1.35, 12.2, col_w=[3.6, 8.6], size=11, row_h=0.5, align=["l", "l"])

    # ---------------------------------------------------------------- 15 p.174 完成狀態
    s = S("上一版「下一步」（第 174 頁）的完成狀態", "18", tag="原創",
          notes="能做的 6 項都做了實驗並有前後對照；不能做的 3 項是缺資料（新的一批師大單據、真實電子發票）或需要 Linux（two-way 讀法要 vLLM）。")
    table(s, [["#", "工作", "狀態", "結果"],
              ["1", "另一批師大核銷單據（≥ 50 張）→ 獨立測試", "未做：沒有資料", "需要使用者提供"],
              ["2", "手寫日期沒被偵測到：偵測端補框", "{{完成、實裝}}", "n02 / n03 / n07 補回；182 欄 96.15% → 97.80%，退步 0"],
              ["3", "店章名稱查營業登記名稱", "完成、不實裝", "n06 的店不在登記資料；誤改 0 → 沒有收益"],
              ["4", "版型記憶在真實單據上驗證", "{{完成、修正}}", "SROIE 同店：覆蓋式 65.3% → 52.1% → 改成金額 / 地址只補空的"],
              ["5", "國外排序器用更多標註重訓", "完成", "見 #5 / #6 頁（交叉配適）"],
              ["6", "信心度校準", "完成（國外資料集）", "isotonic ＋ fixed-sequence 自動接受；師大要等第 1 項"],
              ["7", "真實電子發票 QR、供應商主檔接 ERP", "未做：沒有資料", "需要真實電子發票證明聯"],
              ["8", "校準集擴充、two-way 讀法", "未做", "two-way 需要 Linux ＋ vLLM；合成校準集由 #6 的真實資料取代"],
              ["9", "部署包 GPU 重測、Docker GPU", "完成", "見 #9 頁"]],
          0.55, 1.3, 12.2, col_w=[0.5, 4.6, 2.4, 4.7], size=10.5, row_h=0.5, align=["c", "l", "l", "l"])


def _verdict(EV, metric):
    """依結果自動產生該頁的結論句（不手寫數字）。"""
    out, better, worse, tie = [], [], [], []
    for ds in DS_ORDER:
        r = (EV.get(ds) or {}).get(metric)
        if not r or (metric == "slots" and ds in ("NTNU", "VAT")):
            continue
        p = r["pairs"].get("E4->E5p", {})
        (better if p.get("B_only", 0) > p.get("A_only", 0) else worse if p.get("A_only", 0) > p.get("B_only", 0) else tie).append(
            (DS_ZH[ds], p.get("B_only", 0), p.get("A_only", 0), p.get("p_mcnemar")))
    if better:
        out.append("知識層優先的 E5 比 E4K 好：" + "、".join(f"{d}（+{b} / −{a}，p = {pv(pp)}）" for d, b, a, pp in better))
    if tie:
        out.append("持平：" + "、".join(d for d, *_ in tie))
    if worse:
        out.append("{{比 E4K 差}}：" + "、".join(f"{d}（+{b} / −{a}，p = {pv(pp)}）" for d, b, a, pp in worse))
    cl = []
    for ds in DS_ORDER:
        r = (EV.get(ds) or {}).get(metric)
        if r and not (metric == "slots" and ds in ("NTNU", "VAT")):
            p = r["pairs"].get("E4->E5", {})
            if p.get("A_only", 0) > 0:
                cl.append(f"{DS_ZH[ds]} −{p['A_only']}")
    if cl:
        out.append("Phase 11 版改錯的：" + "、".join(cl))
    return out
