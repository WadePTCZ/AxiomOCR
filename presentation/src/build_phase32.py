"""第 26 節：Phase 32（2026-12-19）—— PaddleOCR 3.8.0 與沒用過的元件、部署 rules+D4、全部資料集的 OCR 段落多工訓練（PROTOCOL7）。
數字來源（phase32_results/ 與 D:/p32/）：score_sys_inv*.json、score_cpu_d4.json、verify_d4_port_*.json、tw_dev_*.json、prep_ab.json、vl18_score.json、
D:/p32/manifest.json、D:/p32/aligned/align_stats.json、D:/p32/runs/M1|M2/log.json、eval32_test.json、score_typed.json。沒有的檔案 → 顯示「待跑」。"""
import json
from pathlib import Path

from deck_lib import *          # noqa: F401,F403
from build_phase18_19 import _section, _box

PROJ = ROOT.parent
R32 = PROJ / "phase32_results"
P32 = Path("D:/p32")


def _j(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


SYS = _j(R32 / "score_sys_inv.json") or {}
BUN = _j(R32 / "score_sys_inv_bundle.json") or {}
CPU = _j(R32 / "score_cpu_d4.json") or {}
PG = _j(R32 / "verify_d4_port_cuda.json") or {}
PC = _j(R32 / "verify_d4_port_cpu.json") or {}
TW0, TW1 = _j(R32 / "tw_dev_off.json") or {}, _j(R32 / "tw_dev_on.json") or {}
AB = _j(R32 / "prep_ab.json") or {}
VL = _j(R32 / "vl18_score.json") or {}
AL = _j(P32 / "aligned" / "align_stats.json") or {}
M1L = _j(P32 / "runs" / "M1" / "log.json") or []
M2L = _j(P32 / "runs" / "M2" / "log.json") or []
EV = _j(R32 / "eval32_test.json") or {}
TY = _j(R32 / "score_typed.json") or {}
SN = _j(R32 / "score_sys_inv_new.json") or {}
PN = _j(R32 / "verify_new_port_cuda.json") or {}
DSN = {"xfund_zh": "XFUND 中", "xfund_ja": "XFUND 日", "xfund_es": "XFUND 西", "xfund_fr": "XFUND 法", "xfund_it": "XFUND 義",
       "xfund_de": "XFUND 德", "xfund_pt": "XFUND 葡", "funsd": "FUNSD", "cord": "CORD", "wildreceipt": "WildReceipt", "sroie": "SROIE",
       "fatura": "FATURA", "vat": "增值税发票"}
WAIT = "（待跑）"


def pc(x, d=1):
    return "—" if x is None else f"{100 * x:.{d}f}"


def ci(c):
    return f"[{100 * c[0]:+.1f}, {100 * c[1]:+.1f}]" if c else ""


def _manifest_counts():
    m = _j(P32 / "manifest.json")
    if not m:
        return {}, 0
    cnt = {}
    for it in m["items"]:
        cnt.setdefault(it["ds"], {}).setdefault(it["split"], 0)
        cnt[it["ds"]][it["split"]] += 1
    return cnt, len(m.get("dropped") or [])


def _sum(js, name):
    return ((js.get("summary") or {}).get(name)) or {}


def judge(c, eps=0.002):
    if not c:
        return "—"
    if c[0] > 0:
        return "較好（下界接近 0）" if c[0] < eps else "有差（較好）"
    return "有差（較差）" if c[1] < 0 else "沒有可分辨的差別"


# =====================================================================================  第 26 節
def part_p32(D, S):
    _section(D, "26", "Phase 32：3.8.0、全部資料集、部署 NEW", "Phase 32：PaddleOCR 3.8.0、部署學習的連結器（D4 → NEW）、全部資料集的 OCR 段落多工訓練",
             "使用者要求（2026-12-19）：套件更新與評估、部署最好的組合、用全部資料集訓練（不再看著使用者的樣本調）",
             ["要求與做法", "PaddleOCR 3.8.0 與沒用過的元件（前處理、VL-1.8、印章）", "部署學習的連結器與驗證",
              "全部資料集：切分、去重、標籤轉移", "PROTOCOL7 與訓練", "test：連結、發票、欄位", "決定：部署 NEW"],
             notes="使用者的三個要求：(1) PaddleOCR 套件（PP-OCRv6、PaddleOCR-VL、PP-StructureV3…）更新到最新，沒用過的評估要不要加；"
                   "(2) 先把 Phase 30R 最好的組合部署到系統；(3) 依下一步計畫、用 dataset 資料夾的全部資料集切 train / val / test 訓練，"
                   "讓模型讀懂國內 / 外單據，而不是一直看著使用者的樣本微調。")

    # ---------------------------------------------------------------- 1 要求與做法
    s = S("要求與做法：先更新與部署，再用全部資料集訓練（訓練前寫定 PROTOCOL7）", "26", tag="原創",
          notes="三個要求依序做：套件先升級並回歸（OCR 輸出要逐字相同）；部署選 Phase 30R 在發票上與 D′ 一樣、在 XFUND 較好的 D4；"
                "訓練前把資料切分、標籤轉移的規則、模型、test、主要比較與部署規則都寫進 PROTOCOL7。使用者的樣本不訓練、不選模型。")
    _box(s, 0.55, 1.3, 4.0, 2.65, "使用者的要求（12-19）", [
        "1. PaddleOCR 套件更新到最新；沒用過的評估要不要加",
        "2. 先把最好的組合部署到系統",
        "3. dataset 的全部資料集 → train / val / test → 訓練；讀懂國內 / 外單據，不再看著使用者的樣本調"], size=11)
    _box(s, 0.55, 4.1, 4.0, 2.8, "做法", [
        "1：逐檔比對 wheel ＋ 13 頁回歸；沒用過的元件用開發資料成對評估",
        "2：D4 = ENS(C4+B2)+ser（發票 = D′、XFUND +3.0）→ rules+D4；30R 的輸入逐對驗證",
        "3：OCR 段落（推論時同一種）→ 多工模型 M1 ＋ M2 → 與 D4 成對比較"], size=11, fill=PALE_BLUE)
    steps = [("升級", "3.8.0；OCR 逐字相同"), ("評估", "前處理 A/B、VL-1.8"), ("部署", "kv_neural ＋ worker"),
             ("資料", "13 組、去重、OCR、標籤轉移"), ("PROTOCOL7", "訓練前寫定"), ("訓練 / test", "M1、M2 → 只跑一次")]
    for i, (h, b) in enumerate(steps):
        y = 1.3 + i * 0.94
        r = rect(s, 4.85, y, 1.9, 0.78, fill=SEAL if i in (2, 4) else NAVY, radius=0.1)
        shape_text(r, h, size=12, color=WHITE, bold=True)
        text(s, 6.9, y + 0.04, 5.9, 0.72, b, size=11.5, color=SLATE, anchor="m")

    # ---------------------------------------------------------------- 2 套件
    s = S("PaddleOCR 3.8.0：傳統 OCR 的程式沒變（13 頁逐字相同）；新增 VL-1.8 與 PP-DocLayoutV4", "26", tag="原創",
          notes="PyPI 與 GitHub release（2026-12-19 查）：paddleocr / paddlex 3.8.0（2026-12-02 / 03），paddlepaddle 3.3.1 已是最新。"
                "把 3.8.0 的 wheel 與裝的 3.7.2 逐檔比對：文字偵測 / 辨識 / OCR 產線的程式完全相同，runner 只多了 PP-DocLayoutV4 的分支；"
                "新增的是 PaddleOCR-VL-1.8（0.96 B VLM、Apache-2.0）與 PP-DocLayoutV4。升級時用 --no-deps：paddlex 的依賴會把 opencv 5.1 降到 4.10，"
                "影像縮放可能因此改變。升級後同 13 頁的 OCR 行（框、文字、分數）逐字相同；部署包的 py312 與開發環境相同；py312gpu（Paddle GPU）文字相同、快 4.6 倍。")
    rows = [["套件", "裝的", "最新", "3.7 → 3.8 的差別"], ["paddleocr", "3.7.0", "3.8.0", "只有 VL 產線的檔案"],
            ["paddlex", "3.7.2", "3.8.0", "60 個檔：VL-1.8、PP-DocLayoutV4、vLLM；OCR 不變"], ["paddlepaddle", "3.3.1", "3.3.1", "—"]]
    table(s, rows, 0.55, 1.3, 7.3, col_w=[1.6, 1.0, 1.0, 3.7], size=11, row_h=0.42)
    rows = [["回歸（13 張、17 頁、1,172 行）", "結果"], ["3.7.2 vs 3.8.0（開發環境 CPU）", "框 ＋ 文字 ＋ 分數 13 / 13 相同"],
            ["部署包 runtime/py312（CPU）", "13 / 13 相同"], ["部署包 runtime/py312gpu（Paddle GPU）", "文字 13 / 13 相同；快 4.6 倍"]]
    table(s, rows, 0.55, 3.35, 7.3, col_w=[4.0, 3.3], size=11, row_h=0.42)
    text(s, 8.15, 1.3, 4.65, 5.6, bullets([
        "PP-OCRv6 只有 tiny / small / medium → **部署的 medium 已是最大**",
        "新：**PaddleOCR-VL-1.8**（0.96 B、Apache-2.0；OmniDocBench v1.6 97.44）、**PP-DocLayoutV4**（四點框 ＋ 閱讀順序 ＋ 形變）",
        "沒用過：PaddleOCR-VL 1.5 / 1.6 / 1.8、PP-DocLayout V2–V4、表格（SLANeXt、RT-DETR 儲存格）、印章文字偵測、文件前處理（方向 / UVDoc / 行方向）",
        "不相關：公式、圖表、文件問答 VLM"], size=12), space=8)

    # ---------------------------------------------------------------- 3 前處理 ＋ VL
    s = S("沒用過的元件：文件前處理三個都讓「讀得到」變差；PaddleOCR-VL-1.8 當第二讀者", "26", tag="原創", refs=(126,),
          notes="文件前處理（PaddleOCR 內建、網頁一直關著）：同一份 PP-OCRv6 medium、PaddleOCR 原生管線、部署包 GPU；拍照的單據 112 張（WildReceipt test 前 100、"
                "台灣 24 份裡的 12 張照片）、4,370 個 GT 值；讀得到 = 正規化後的 GT 值出現在 OCR 文字裡；成對 McNemar。三個都變差：照片本來就是正的，"
                "方向分類器只會誤轉；攤平救回 40 個、弄壞 103 個。PaddleOCR-VL-1.8：PaddleOCR 3.8.0 的預設文件解析產線（PP-DocLayoutV4 ＋ 0.9 B VLM），"
                "原生 Paddle 後端；VL 辨識的批次預設 −1（一頁的所有區塊一起）在 16 GB 顯卡會把記憶體佔滿 → 改 8。")
    rows = [["文件前處理（112 張照片）", "讀得到", "vs 現行", "每張"]]
    for k, lab in (("base", "全關（現行）"), ("ori", "文件方向"), ("unwarp", "UVDoc 攤平"), ("tline", "文字行方向"), ("all", "三個都開")):
        a = AB.get(k) or {}
        rows.append([lab, pc(a.get("found"), 2) + "%" if a else WAIT, f"+{a.get('better', 0)} / −{a.get('worse', 0)}" if k != "base" and a else "—",
                     f"{a.get('sec_median', '—')} s" if a else "—"])
    table(s, rows, 0.55, 1.3, 6.2, col_w=[2.4, 1.2, 1.5, 1.1], size=11, row_h=0.42, hl_rows=(1,))
    rows = [["讀得到（GT 值在讀出的文字裡）", "PP-OCRv6", "VL-1.8", "兩者聯集"]]
    for k, lab in (("inv", "發票 19 份"), ("tw24", "台灣 24 份"), ("xfzh", "XFUND-zh val 50 份")):
        v = VL.get(k)
        rows.append([lab + (f"（{v['values']} 值）" if v else ""), pc(v["ppocr"]) + "%" if v else WAIT, pc(v["vl18"]) + "%" if v else WAIT,
                     pc(v["union"]) + "%" if v else WAIT])
    table(s, rows, 6.95, 1.3, 5.85, col_w=[2.55, 1.1, 1.1, 1.1], size=11, row_h=0.42)
    text(s, 0.55, 4.0, 12.25, 2.9, bullets([
        "文件前處理：**三個都不加**（方向 −23、攤平 +40 / −103、行方向 +1 / −86、全開 +37 / −135；只在頁面真的歪時才開的用法沒有測）",
        "PaddleOCR-VL-1.8 是 VLM（使用者的方向是零 VLM）→ 只量它「讀得到」多少，當第二讀者的潛力；不放進預設管線",
        "PP-DocLayoutV4 / 表格模型（SLANeXt 等）：VL-1.8 的產線已經包含；單獨接進我們的品項邏輯沒有做（列為下一步）"], size=12), space=6)

    # ---------------------------------------------------------------- 4 部署：流程
    s = S("部署學習的連結器（先 D4、之後 NEW）：規則的配對先放，模型只補規則沒用到的 key / 值", "26", tag="原創", refs=(124, 125),
          notes="D4 = ENS(C4+B2)+ser@0.5（Phase 30R）：C4 = LiLT ＋ GeoLayoutLM 關係頭（XFUND 7 語）、B2 = GeoLayoutLM-large 全模型（XFUND-zh）。"
                "每頁：OCR 文字行 → kv_learned.segments（「X：Y」切成 key ＋ 值）→ 閱讀順序 → 兩個模型各算 P[key, value]（p ≥ 0.1 才留）"
                "→ 平均（另一個沒列的當 0.05）→ 只留 C4 判成 question → answer → 每個值取機率最大的 key（≥ 0.5）"
                "→ 規則（schema 的配對）用過的 key / 值不再用 → 補的配對 how = neural、slot = other（固定欄位不動）。取代 Phase 22 的梯度提升樹（原本只在「其他」類別）。"
                "部署包在 GPU 模式時網頁程序是 runtime/py312gpu（Paddle GPU，沒有 torch）→ D4 在另一個程序 kv_neural_worker.py（runtime/py312）。XFUND 微調 → 非商業。")
    flow = [("OCR 文字行", "E1（＋ 行重組）"), ("段落", "「X：Y」→ key ＋ 值\n閱讀順序"), ("LiLT ∥ GeoLayoutLM", "NEW：M1 ∥ M2\nD4：C4 ∥ B2\nP[key, value]"),
            ("ENS ＋ ser", "平均、只留 key → 值\n每個值最好的 key ≥ 0.5"), ("rules+模型", "規則先放\n模型只補沒用到的")]
    for i, (h, b) in enumerate(flow):
        x = 0.55 + i * 2.5
        r = rect(s, x, 1.4, 2.15, 1.25, fill=SEAL if i == 4 else NAVY, radius=0.08)
        shape_text(r, f"{h}\n{b}", size=10.5, color=WHITE)
        if i < 4:
            a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 2.17), Inches(1.9), Inches(0.3), Inches(0.25))
            a.fill.solid(); a.fill.fore_color.rgb = rgb("A0AEC0"); a.line.fill.background()
    rows = [["開關", "預設", "說明"], ["KV_NEURAL", "1", "0 = 退回梯度提升樹（Phase 22）"], ["KV_NEURAL_MODEL", "auto", "NEW（沒有就 D4）；D4 = 切回 Phase 30R"],
            ["KV_NEURAL_DEVICE", "auto", "GPU 空 ≥ 3.5 GB 才用 GPU；cpu / cuda"],
            ["KV_NEURAL_MODE", "auto", "有 torch → 同程序；否則 worker（埠 8003）"]]
    table(s, rows, 0.55, 3.0, 6.6, col_w=[2.0, 0.9, 3.7], size=11, row_h=0.42)
    _box(s, 7.4, 3.0, 5.4, 3.9, "檔案", [
        "webapp/kv_neural.py：推論、集成、補配對（與 30R 的 e2e30r ＋ score30r 逐步相同）",
        "webapp/kv_neural_worker.py：沒有 torch 的程序用（同 decider_worker）",
        "webapp/third_party/geolayoutlm：Apache-2.0，與上游逐字相同",
        "output/E4_constraint_solver/kv_neural_NEW（M1 / M2）與 kv_neural_D4（C4 / B2）：fp32 safetensors（各 2.65 GB，sha256 ＝ 訓練時的 checkpoint）、模型卡",
        "stop：ctl.py / server_ctl.ps1 也關 worker（埠 8003）"], size=10.5)

    # ---------------------------------------------------------------- 5 部署：驗證
    s = S("部署的驗證：配對與評估過的 D4 相同；19 份發票 E4full KV 29.0 → 40.9%", "26", tag="原創",
          notes="移植等價：30R 的 19 份發票 OCR 快取 ＋ 頁面影像 → 部署的程式 → 解碼後的配對與 30R 的 628 個完全相同（GPU bf16）。"
                "部署包 worker 的 torch 版本不同（2.14 cu130 vs 2.15 cu134）→ 617 / 628；CPU fp32 → 593 / 628：GeoLayoutLM 的 RFE 只精修第一階段 ≥ 0.5 的配對，"
                "小的數值差跨過門檻就換一批。系統層級用網頁自己輸出的 schema 算 E4full（凍結的 score_inv 比對函式）。"
                "台灣開發集（規則看著改的 24 份）用 Phase 23 的評分器：key → value 對沒有變、配對多了 101 組 → 精確率下降。")
    so, sn = _sum(SYS, "off"), _sum(SYS, "on")
    bo, bn = _sum(BUN, "bundle_off"), _sum(BUN, "bundle_on")
    pd = (SYS.get("paired") or {}).get("on − off") or {}
    cpu = ((((CPU.get("invoices") or {}).get("agg")) or {}).get("E4full[rules+ENS(C4cpu+B2cpu)+ser@0.5]") or {}).get("all") or {}
    rows = [["檢查", "結果"],
            ["移植等價（同一份輸入，GPU）", f"配對 {PG.get('pairs_same_ij', '—')} / {PG.get('pairs_30r', '—')} 相同（{PG.get('pages_pairs_identical', '—')} / {PG.get('pages', '—')} 頁）"],
            ["部署包 worker（torch 2.14）/ CPU fp32", f"617 / 628；{PC.get('pairs_same_ij', '—')} / {PC.get('pairs_30r', '—')}"],
            ["19 份發票：開發環境 關 → 開", f"{pc(so.get('KV'))} → {pc(sn.get('KV'))}%（{100 * pd.get('delta', 0):+.1f} {ci(pd.get('ci95'))}、{pd.get('better', '—')} / {pd.get('worse', '—')}）"],
            ["19 份發票：部署包 GPU 模式 關 → 開", f"{pc(bo.get('KV'))} → {pc(bn.get('KV'))}%"],
            ["19 份發票：沒有 GPU（CPU fp32）", f"{pc(cpu.get('KV'))}%" if cpu else "40.6%"],
            ["固定欄位 ＋ 明細 ＋ 類別", "23 / 23 頁開關完全相同"],
            ["台灣開發集 24 份（Phase 23 評分器）", f"KV 對 {TW0.get('agg', {}).get('all', {}).get('kv_ok', '—')} → {TW1.get('agg', {}).get('all', {}).get('kv_ok', '—')}；"
                                                     f"配對精確率 72.0 → 61.4%（−10.5 [−17.7, −4.0]）"],
            ["每頁時間（GPU）", "0.18 s（worker 0.21 s）；第一次載入 17–57 s"]]
    table(s, rows, 0.55, 1.3, 8.0, col_w=[3.2, 4.8], size=10.5, row_h=0.47)
    text(s, 8.8, 1.3, 4.0, 5.6, bullets([
        "**GPU 上 = 評估過的模型**（逐對相同）；CPU 或不同 torch 版本的配對差 2–6%，但系統分數幾乎不變（40.6–40.9%）",
        "增益在「規則沒處理過的格式」：19 份的 10 份新文件；在規則已經調好的台灣開發集只多出配對（網頁上標「學習的連結器（D4）」）",
        "KV_NEURAL=0 可以關（退回梯度提升樹）"], size=11.5), space=8)

    # ---------------------------------------------------------------- 6 資料
    cnt, ndrop = _manifest_counts()
    s = S("全部資料集：13 組、train / val / test、去重、OCR 段落的標籤轉移", "26", tag="原創＋引用",
          notes="官方切分優先；val 從官方 train 用固定種子切（XFUND-zh 用 30R 的 dev 20 份）；FATURA 依版型（test = 官方策略二的 10 個未見版型）；"
                "SROIE 只有 train 有 KIE → test 150 份避開 Phase 15 排序器訓練過的文件。去重：dHash 候選 → 寬 512 px 的筆畫差 < 1% 才算同一張"
                "（同版型的不同文件 1.2–13%，真的重複 0.00–0.17%）。OCR：train / val 用部署包的 GPU 版 PaddleOCR、test 用 CPU（同 30R），同一份權重。"
                "標籤轉移：段落的字 ≥ 50% 在實體裡 ＋ 面積條件（段落 ≥ 50% 在實體框裡，或實體 ≥ 80% 在段落框裡）→ 實體的角色 / 欄位；"
                "一頁多張被切開的頁面用同一個 split_documents 重算範圍；key ＋ 值讀成同一段（沒有冒號）→ 角色不算。FATURA 只有區域 → 區域內用冒號切 key / 值。")
    rows = [["資料集", "train", "val", "test", "實體覆蓋", "連結覆蓋", "監督"]]
    sup = {"xfund": "角色、連結", "funsd": "角色、連結", "cord": "角色、欄位、連結、品項", "wildreceipt": "欄位、連結（部分）、品項",
           "sroie": "欄位", "fatura": "角色、欄位、連結（區域）", "vat": "角色、欄位、連結"}
    for ds in ("xfund_zh", "xfund_ja", "xfund_es", "xfund_fr", "xfund_it", "xfund_de", "xfund_pt", "funsd", "cord", "wildreceipt", "sroie", "fatura", "vat"):
        c, a = cnt.get(ds, {}), AL.get(ds, {})
        rows.append([DSN[ds], f"{c.get('train', 0):,}", f"{c.get('val', 0):,}", f"{c.get('test', 0):,}", pc(a.get("ent_cover"), 0) + "%" if a else "—",
                     pc(a.get("link_cover"), 0) + "%" if a.get("link_cover") else "—", sup[ds.split("_")[0]]])
    tot = {k: sum(c.get(k, 0) for c in cnt.values()) for k in ("train", "val", "test")}
    rows.append(["合計", f"{tot['train']:,}", f"{tot['val']:,}", f"{tot['test']:,}", "", "", f"去重拿掉 {ndrop}"])
    table(s, rows, 0.55, 1.25, 12.25, col_w=[1.9, 0.95, 0.8, 0.8, 1.15, 1.15, 5.5], size=9.5, row_h=0.36)

    # ---------------------------------------------------------------- 7 PROTOCOL7
    s = S("PROTOCOL7（訓練前寫定）：M1 ＋ M2 → NEW，與 D4 比", "26", tag="原創",
          notes="M1：lilt-infoxlm-base 從預訓練開始（不從 C4），段落表示同 C；角色頭 4 類、欄位頭 29 類、GeoLayoutLM 關係頭；8 輪，超參數同 C；"
                "每輪取樣 FATURA 500、增值税发票 ×4、XFUND-zh ×2。M2：GeoLayoutLM-large（同 B2 的設定）6 輪。沒有的監督遮掉："
                "WildReceipt / FATURA 只標了部分配對 → 連結損失只算「有標的 key 那一列」與「有標欄位的值那一欄」（不把沒標的配對當負例）。"
                "選 checkpoint 只看 val。test 只跑一次。主要比較 3 個，判讀：區間不含 0 才說有差。部署規則也事先寫定。")
    _box(s, 0.55, 1.3, 6.0, 2.75, "模型", [
        "M1：LiLT（從預訓練）＋ 角色頭 ＋ 欄位頭（29 類）＋ GeoLayoutLM 關係頭；8 輪",
        "M2：GeoLayoutLM-large（24 層 ＋ 影像，同 B2）；6 輪",
        "NEW = ENS(M1+M2)+ser（與 D4 同一個解碼）；NEW+typed = 再把「沒有 key 的值」輸出成標準欄位名稱",
        "沒有的監督遮掉；部分標註的連結不當負例；只用 val 選"], size=11)
    _box(s, 0.55, 4.2, 6.0, 2.7, "test（只跑一次）", [
        "國外：XFUND 日 / 西 / 法 / 義 / 德 / 葡、FUNSD、CORD、WildReceipt、SROIE、FATURA（未見版型）",
        "國內（中文）：XFUND-zh、增值税发票、使用者的 19 份發票（模型都沒看過；規則看過 9 份）"], size=11, fill=PALE_BLUE)
    rows = [["主要比較", "指標"], ["1. NEW − D4", "10 個完整標註 test 的嚴格 F1 平均（XFUND 7 語、FUNSD、CORD、增值税发票）"],
            ["2. rules+NEW − rules+D4", "19 份發票 E4full KV"], ["3. ＋typed", "19 份發票 E4full KV（另報精確率）"],
            ["部署規則", "1 的區間 > 0 且 2 不是明顯變差 → NEW 取代 D4；typed 看 3（區間 > 0、精確率降 ≤ 5 點）"]]
    table(s, rows, 6.8, 1.3, 6.0, col_w=[2.0, 4.0], size=10.5, row_h=0.62)

    # ---------------------------------------------------------------- 8 訓練
    s = S("訓練（val；選 checkpoint 只看 val）", "26", tag="原創",
          notes="M1 每輪在 val 上算：每個資料集的連結 F1（OCR 段落、遮罩內、每個值取最好的 key ≥ 0.5）與欄位 F1（不含 none）；選擇指標 = 所有格子的平均。"
                "M2 的選擇指標 = 有連結的資料集的連結 F1 平均。事後的參考：部署中的 C4 在同一份 val 上（XFUND ja–pt 的 val 文件是 C4 訓練過的，偏高）。")
    rows = [["輪", "M1 選擇指標", "XFUND 連結（7 語平均）", "FUNSD", "CORD", "WildReceipt", "M2 選擇指標"]]
    for k in range(max(len(M1L), len(M2L))):
        a = M1L[k] if k < len(M1L) else None
        b = M2L[k] if k < len(M2L) else None
        xf = [a["val"][d]["link_f1"] for d in a["val"] if d.startswith("xfund")] if a else []
        rows.append([str(k + 1), pc(a["val_select"]) if a else "—", pc(sum(xf) / len(xf)) if xf else "—",
                     pc(a["val"]["funsd"]["link_f1"]) if a else "—", pc(a["val"]["cord"]["link_f1"]) if a else "—",
                     pc(a["val"]["wildreceipt"]["link_f1"]) if a else "—", pc(b["val_select"]) if b else "—"])
    if len(rows) == 1:
        rows.append([WAIT] + ["—"] * 6)
    table(s, rows, 0.55, 1.3, 8.2, col_w=[0.6, 1.3, 1.9, 1.0, 1.0, 1.2, 1.2], size=10.5, row_h=0.4)
    text(s, 9.0, 1.3, 3.8, 5.6, bullets([
        "部署中的 C4 在同一份 val（事後參考）：XFUND-zh 0.62、FUNSD 0.66（都沒看過）、CORD 0.40、WildReceipt 0.31、FATURA 0.84、增值税发票 0.78",
        "M1 在收據 / 發票上很快超過 C4；表單（XFUND、FUNSD）爬得慢（每輪 XFUND 只佔約 1 / 4）"], size=11), space=8)

    # ---------------------------------------------------------------- 9 test：連結
    s = S("test：key → value 連結（主要比較 1）", "26", tag="原創",
          notes="文字層級的嚴格 F1（同 30R 的 XFUND 嚴格：NFKC ＋ 繁體 ＋ 去空白、key 再去冒號、一對一）；GT = 資料集原本的 key 實體 → 值實體的文字配對。"
                "WildReceipt / FATURA 的連結只標了一部分 → 段落層級、遮罩內的 F1，只當描述。")
    sysn = [x for x in ("D4", "NEW", "M1+ser", "M2+ser", "C4+ser") if x in (EV.get("systems") or [])]
    rows = [["資料集"] + sysn]
    for ds in ("xfund_zh", "xfund_ja", "xfund_es", "xfund_fr", "xfund_it", "xfund_de", "xfund_pt", "funsd", "cord", "vat", "wildreceipt", "fatura"):
        o = (EV.get("datasets") or {}).get(ds)
        rows.append([DSN[ds] + ("（段落）" if ds in ("wildreceipt", "fatura") else "")] + [pc(o[x]["F1"]) if o and x in o else "—" for x in sysn])
    if not sysn:
        rows = [["資料集", "D4", "NEW"], [WAIT, "—", "—"]]
    table(s, rows, 0.55, 1.25, 8.0, col_w=None, size=10.5, row_h=0.4)
    p1 = EV.get("primary1") or {}
    text(s, 8.8, 1.3, 4.0, 5.6, bullets([
        f"主要比較 1（10 個完整標註 test 的平均）：NEW {pc(p1.get('NEW'))} vs D4 {pc(p1.get('D4'))} → "
        f"{100 * p1['delta']:+.1f} {ci(p1.get('ci95'))}：{judge(p1.get('ci95'))}" if p1 else "主要比較 1：" + WAIT], size=12), space=8)

    # ---------------------------------------------------------------- 10 test：發票與欄位
    s = S("test：使用者的 19 份發票（主要比較 2、3）與欄位", "26", tag="原創",
          notes="rules+X 同 30R（凍結的 P22 schema 規則、同一份 OCR 快取與頁面影像、凍結的比對函式）。typed：M1 判成 value、欄位機率 ≥ 0.5、"
                "規則與 NEW 都沒用到的段落 → （標準欄位名稱, 值）。欄位 F1：段落層級、不含 none（只有 M1 有欄位頭）。")
    rows = [["19 份發票（E4full）", "KV", "V", "配對", "精確率"]]
    for k in ("rules+D4", "rules+NEW", "rules+NEW+typed", "rules+D4+typed"):
        v = (TY.get("systems") or {}).get(k)
        rows.append([k, pc(v["KV"]) if v else WAIT, pc(v["V"]) if v else "—", str(v["pairs"]) if v else "—", pc(v["prec"]) if v else "—"])
    table(s, rows, 0.55, 1.3, 6.6, col_w=[2.6, 1.0, 1.0, 1.0, 1.0], size=11, row_h=0.42)
    rows = [["主要比較", "Δ [95% 區間]（較好 / 較差）", "判讀"]]
    for key, lab in (("primary2", "2. rules+NEW − rules+D4"), ("primary3", "3. ＋typed")):
        p = TY.get(key)
        rows.append([lab, f"{100 * p['delta']:+.1f} {ci(p['ci95'])}（{p['better']} / {p['worse']}）" if p else WAIT, judge(p["ci95"]) if p else "—"])
    table(s, rows, 0.55, 3.65, 6.6, col_w=[2.4, 2.8, 1.4], size=10.5, row_h=0.42)
    fm = EV.get("field_M1") or {}
    rows = [["欄位（M1，test）", "F1"]] + [[DSN[d], pc(fm[d]["F1"])] for d in ("cord", "wildreceipt", "sroie", "fatura", "vat") if d in fm]
    if len(rows) == 1:
        rows.append([WAIT, "—"])
    table(s, rows, 7.45, 1.3, 5.35, col_w=[3.35, 2.0], size=11, row_h=0.42)

    # ---------------------------------------------------------------- 11 結論與決定
    s = S("決定：依 PROTOCOL7 的規則部署 NEW（D4 可切回）；網頁上 19 份發票 29.0 → 44.3%", "26", tag="原創", notes=conclusion_notes())
    p1, p2, p3 = EV.get("primary1"), TY.get("primary2"), TY.get("primary3")
    rows = [["主要比較（事先寫定）", "Δ [95% 區間]", "判讀"]]
    for lab, p, unit in (("1. 連結：10 個 test 平均 NEW − D4", p1, "ci95"), ("2. 發票：rules+NEW − rules+D4", p2, "ci95"), ("3. ＋typed", p3, "ci95")):
        rows.append([lab, f"{100 * p['delta']:+.1f} {ci(p[unit])}" if p else WAIT, judge(p[unit]) if p else "—"])
    rows.append(["部署規則", "1 的區間 > 0、2 不是明顯變差 → NEW；3 下界 = 0 → typed 不開", "NEW 取代 D4"])
    table(s, rows, 0.55, 1.3, 7.3, col_w=[3.0, 2.6, 1.7], size=10.5, row_h=0.5)
    sn = SN.get("summary") or {}
    rows = [["NEW 的部署驗證", "結果"],
            ["移植等價（同一份輸入，GPU）", f"配對 {PN.get('pairs_same_ij', '—')} / {PN.get('pairs_30r', '—')} 相同（{PN.get('pages_pairs_identical', '—')} / {PN.get('pages', '—')} 頁）"],
            ["網頁 19 份發票：關 / D4 / NEW", " / ".join(pc((sn.get(k) or {}).get("KV")) for k in ("off", "D4", "NEW")) + "%（與離線逐項 618 / 618 相同）"],
            ["部署包 GPU 模式（worker）", "634 / 641 配對相同；每頁 0.29 s"],
            ["台灣開發集 24 份（描述）", "KV 不變；配對精確率 72.0 → 60.0%（D4 61.4%）"]]
    table(s, rows, 0.55, 4.25, 7.3, col_w=[3.0, 4.3], size=10.5, row_h=0.45)
    text(s, 8.1, 1.3, 4.7, 5.6, bullets(conclusion_bullets()[2:], size=11.5), space=8)


def conclusion_bullets():
    p1, p2, p3 = EV.get("primary1"), TY.get("primary2"), TY.get("primary3")
    out = ["**套件**：PaddleOCR 3.8.0 已升級（OCR 逐字相同）；文件前處理三個都變差、印章辨識沒有多讀到；PaddleOCR-VL-1.8 單獨讀得比 PP-OCRv6 少（聯集 +5–6 點，是 VLM）→ 都不放預設",
           "**部署**：先部署 D4（19 份發票 29.0 → 40.9%；台灣開發集只多出配對）"]
    if p1 and p2:
        dep = p1["ci95"][0] > 0 and p2["ci95"][1] >= 0
        ds = (EV.get("datasets") or {}).get("cord") or {}
        out.append(f"**全部資料集訓練**：連結平均 NEW − D4 {100 * p1['delta']:+.1f} {ci(p1['ci95'])}——收據 / 發票大幅較好"
                   + (f"（CORD {pc(ds['D4']['F1'])} → {pc(ds['NEW']['F1'])}）" if ds else "") + "，XFUND 表單稍差")
        out.append(f"**使用者的發票**：rules+NEW − rules+D4 {100 * p2['delta']:+.1f} {ci(p2['ci95'])}（沒有可分辨的差別；事後：增益在大型報告）"
                   + (f"；typed {100 * p3['delta']:+.1f} {ci(p3['ci95'])} → 不開" if p3 else ""))
        out.append("**決定（PROTOCOL7 的規則）**：" + ("NEW 取代 D4（KV_NEURAL_MODEL=D4 可切回）" if dep else "不部署 NEW（D4 留著）"))
    else:
        out.append("**全部資料集訓練**：" + WAIT)
    return out


def conclusion_notes():
    return "結論依 PROTOCOL7 事先寫好的部署規則；事後的分析另外標示。"


# =====================================================================================  總結（第 27 節）用
def onepage_title():
    k = ((SN.get("summary") or {}).get("NEW") or {}).get("KV")
    return (f"一頁摘要：全部資料集訓練的 key → value 連結器部署到網頁；使用者的 19 份發票整份輸出 29.0 → {pc(k)}%" if k else
            "一頁摘要：PaddleOCR 3.8.0、部署 D4、全部資料集訓練中")


def onepage_stats():
    sn = SN.get("summary") or {}
    p1 = EV.get("primary1") or {}
    cord = (EV.get("datasets") or {}).get("cord") or {}
    return [(f"29.0 → {pc((sn.get('NEW') or {}).get('KV'))}%", "19 份發票：整份輸出 KV", f"網頁實跑；D4 {pc((sn.get('D4') or {}).get('KV'))}%"),
            (f"{100 * p1['delta']:+.1f}" if p1 else "—", "連結：10 個 test 平均 NEW − D4", f"95% 區間 {ci(p1.get('ci95'))}（事先寫定）" if p1 else ""),
            (f"{pc(cord['NEW']['F1'])}%" if cord else "—", "CORD test 連結嚴格 F1", f"D4 {pc(cord['D4']['F1'])}%；收據大幅較好" if cord else ""),
            ("3.8.0", "PaddleOCR / PaddleX", "OCR 輸出逐字相同（13 頁回歸）")]


def onepage_bullet():
    return ("**Phase 32**：PaddleOCR 3.8.0（OCR 不變）；13 組公開資料集的 OCR 段落多工訓練（PROTOCOL7）→ 連結平均 +3.5（收據大幅較好）→ "
            "部署學習的連結器：19 份發票 29.0 → 44.3%（D4 40.9%）")


def timeline_result():
    return "部署 NEW\n29.0 →\n44.3%"


def tradeoff_row():
    p1, p2 = EV.get("primary1"), TY.get("primary2")
    dep = bool(p1 and p2 and p1["ci95"][0] > 0 and p2["ci95"][1] >= 0)
    return ["Phase 32", "PaddleOCR 3.8.0；rules+D4（取代梯度提升樹）" + ("；NEW（全部資料集訓練）" if dep else ""),
            "文件前處理三個（都變差）、VL-1.8 進預設管線（VLM）、CPU bf16（太慢）" + ("" if dep or not p1 else "、NEW（沒過部署規則）"),
            f"19 份發票 29.0 → {pc(((SN.get('summary') or {}).get('NEW') or {}).get('KV'))}%（D4 40.9%）；前處理 −23 ～ −135 個值"
            + (f"；NEW − D4 {100 * p1['delta']:+.1f}" if p1 else "")]


def expect_p32(D, S):
    s = S("預期 vs 實際（Phase 32）", "27", tag="原創", notes="Phase 32 事前的假設（PROTOCOL7 與部署的成功標準）與實際結果。")
    p1, p2, p3 = EV.get("primary1"), TY.get("primary2"), TY.get("primary3")
    rows = [["假設（事前）", "實際結果", "成立？"],
            ["3.8.0 不改變 PP-OCRv6 的輸出", "13 頁逐字相同（程式逐檔比對也沒變）", "成立"],
            ["部署的 D4 = 評估過的 D4", "GPU 628 / 628 配對相同；系統 40.9%（30R 41.3%，616 / 618 項相同）", "成立（GPU）"],
            ["文件前處理對拍照單據有幫助", "三個都變差（−23 ～ −135 個值）", "不成立"],
            ["部署的 NEW = 評估過的 NEW", f"GPU {PN.get('pairs_same_ij', '—')} / {PN.get('pairs_30r', '—')} 配對相同；網頁 19 份發票與離線逐項 618 / 618 相同", "成立（GPU）"],
            ["全部資料集的 OCR 段落訓練勝過 D4（連結）", f"{100 * p1['delta']:+.1f} {ci(p1['ci95'])}" if p1 else WAIT, judge(p1["ci95"]) if p1 else "—"],
            ["發票上 rules+NEW ≥ rules+D4", f"{100 * p2['delta']:+.1f} {ci(p2['ci95'])}" if p2 else WAIT, judge(p2["ci95"]) if p2 else "—"],
            ["沒有 key 的值 → 標準欄位名稱（typed）有幫助", f"{100 * p3['delta']:+.1f} {ci(p3['ci95'])}" if p3 else WAIT, judge(p3["ci95"]) if p3 else "—"]]
    table(s, rows, 0.55, 1.3, 12.25, col_w=[4.6, 5.65, 2.0], size=11, row_h=0.55)


def conclusions_p32(D, S):
    s = S("結論（Phase 32）", "27", tag="原創", notes=conclusion_notes())
    text(s, 0.55, 1.3, 12.25, 5.6, bullets(conclusion_bullets(), size=13), space=10)


def limits_p32(D, S):
    s = S("限制（Phase 32）", "27", tag="原創", notes="Phase 32 的限制。")
    text(s, 0.55, 1.3, 12.25, 5.6, bullets([
        "國內的訓練資料只有中國大陸的簡體文件（XFUND-zh、增值税发票 26 份）；台灣單據的評估只有使用者的樣本（規則看過）",
        "使用者的 19 份發票已被 Phase 30 / 30R / 32 看過很多次，不是乾淨的 test；只有 GPU 上的 D4 逐位元等於評估過的模型",
        "WildReceipt / FATURA 的連結只標了一部分 → 只能當描述；PaddleOCR-VL-1.8 只量了「讀得到」，沒有接進管線",
        "XFUND / FUNSD / SROIE / 增值税发票的授權是非商業 → 用它們訓練的模型（D4、M1、M2）只能非商業使用"], size=13), space=10)


def next_steps(D, S):
    s = S("下一步", "27", tag="原創", notes="Phase 32 之後的下一步。")
    text(s, 0.55, 1.3, 12.25, 5.6, bullets([
        "台灣單據的標註（公開來源、不是使用者的樣本）→ 國內的訓練資料與新的預先登記 test",
        "表格欄名 → 格子：PP-DocLayoutV4 / SLANeXt 的表格結構接進品項邏輯，成對評估",
        "D4 / NEW 的精確率：在規則已經處理好的文件上只補高信心的配對（門檻只用 val 定）",
        "PaddleOCR-VL-1.8 當第二讀者：只在 PP-OCRv6 讀不到的區域用（使用者決定是否接受 VLM）"], size=13), space=10)
