"""第 19 節：Phase 18（2026-12-03）—— 部署包 v2：可攜執行環境、純 cmd、區網、模型輪流使用、OpenVINO / NPU。
第 20 節：Phase 19（2026-12-04）—— 不同格式的單據，每個 key 都對得上 value（零 VLM）：通用 key → value 配對、
配對 → 固定欄位的信心仲裁、店名行排序器、沒有效 / 拿掉的做法。
Phase 18 的數字取自 findings §2t 與 phase18_results/convert_onnx.md（沒有彙整的 JSON）。
Phase 19：成對比較、漏框、補框、店名排序器讀 phase19_results 中以設定命名的 JSON（compare_*、det_recall、det_complete、train_seller；
沒有檔案時顯示「—」）。eval_kv_gt / eval_kv_ocr / slot_errors.json 會被之後的實驗（Phase 20）覆寫 → 這三組用 findings §2u 記錄的
Phase 19 定案數字（KV_P19、SLOT_P19），v1 的配對數字與師大的回歸也取自 findings §2u。"""
import json
from decimal import Decimal, ROUND_HALF_UP

from deck_lib import *          # noqa: F401,F403
from build_phase17 import pc, pv

PROJ = ROOT.parent
P19 = PROJ / "phase19_results"
DS_ZH = {"SROIE": "SROIE", "WildReceipt": "WildReceipt", "FATURA": "FATURA", "CORD": "CORD", "VAT": "增值税发票"}
SLOT_ZH = {"subtotal": "小計", "total": "總計", "tax": "稅"}
# findings §2u「M4：通用 key → value 配對」：(名稱, 份數, GT 配對, GT 框 v1, GT 框 v5, OCR v1, OCR v5, OCR 文字對)
KV_P19 = [("增值税发票", 38, 388, 0.665, 0.907, 0.492, 0.954, 0.773),
          ("WildReceipt test", 453, 1463, 0.470, 0.802, 0.500, 0.818, 0.789),
          ("CORD test", 100, 413, 0.690, 0.709, 0.659, 0.765, 0.755),
          ("保留驗證：WildReceipt train", 1210, 3807, None, 0.784, None, None, None),
          ("保留驗證：CORD dev", 100, 402, None, 0.759, None, None, None)]
KV_VAT_KEY_FOUND = 0.997                    # findings §2u M5：OCR 模式下增值税发票的 key 仍找到 99.7%
# findings §2u「基準」：固定欄位的錯誤拆解（Phase 17 快取的 E4）：(資料集, 正確, 讀到但放錯, 讀到但空白, 沒讀到)
SLOT_P19 = [("SROIE", 0.654, 0.306, 0.035, 0.006), ("WildReceipt", 0.630, 0.171, 0.160, 0.040), ("FATURA", 0.836, 0.127, 0.037, 0.000),
            ("CORD", 0.892, 0.025, 0.064, 0.020), ("VAT", 0.181, 0.223, 0.595, 0.000)]


def _j(name):
    p = P19 / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _p(p):
    """McNemar p：精確值下溢成 0 時寫「< 10⁻³⁰⁰」。"""
    if p is None:
        return "—"
    return "< 10⁻³⁰⁰" if p == 0 else pv(p)


def _pp(x):
    """CI 端點（比例 → pp，1 位小數，四捨五入；0 不加正負號）。"""
    v = Decimal(repr(x * 100)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    return "0.0" if v == 0 else f"{v:+}"


def _ci(c):
    return f"[{_pp(c[0])}, {_pp(c[1])}]" if c else "—"


def _pm(r):
    """成對比較的「+變好 / −變壞」（B_only = 只有新設定對、A_only = 只有原本對）。"""
    return f"+{r.get('B_only', 0):,} / −{r.get('A_only', 0):,}" if r else "—"


def _section(D, no, title, toc_title, subtitle, items, notes):
    """分節頁的標題是 36 pt：完整節名一行放不下 → 投影片用短標題 ＋ 副標，目錄用完整節名；分節頁也附講者備註。"""
    s = D.section(no, title, subtitle, items)
    D.sections[-1] = (no, toc_title, D.sections[-1][2])
    s.notes_slide.notes_text_frame.text = notes
    return s


def _box(s, x, y, w, h, head, body, fill=LIGHT, head_col=NAVY, size=11, head_size=12.5):
    rect(s, x, y, w, h, fill=fill, line=LINE)
    text(s, x + 0.12, y + 0.06, w - 0.24, 0.36, head, size=head_size, bold=True, color=head_col)
    text(s, x + 0.12, y + 0.42, w - 0.24, h - 0.48, bullets(body, size=size), space=3)


# =====================================================================================  Phase 18
def part_p18(D, S):
    _section(D, "19", "Phase 18：部署包 v2", "Phase 18：部署包 v2（立即部署、區網、模型輪流、OpenVINO / NPU）",
             "使用者要求（2026-12-03）：立即部署、純 cmd、區網、模型輪流使用、NPU（部署電腦只有 16 GB RAM）",
             ["要求與做法、部署包的內容", "OpenVINO / NPU 實測：為什麼 NPU 反而變差", "模型輪流使用：記憶體實測、決策模型在 CPU 上的速度",
              "部署包實測：只用 cmd、中文路徑、區網、16 GB", "實測時發現並修正的錯誤"],
             notes="Phase 18 回應使用者 2026-12-03 的 5 個要求：output\\ 要能在其他電腦立即部署、.bat 改成純 cmd、同一個區網的人可以連、"
                   "E1、E2、E3… 做完就不要佔記憶體、可以的話用 NPU 加速（部署電腦只有 16 GB RAM）。這一節依序說明做法與部署包的內容、"
                   "OpenVINO / NPU 的實測、模型輪流使用的記憶體量測、只用 cmd 的部署包實測，以及實測時發現並修正的錯誤。"
                   "數字取自 findings §2t 與 phase18_results\\convert_onnx.md。")

    # ---------------------------------------------------------------- 1 要求與做法、部署包內容
    s = S("部署包 v2：使用者的 5 個要求與做法", "19", tag="原創",
          notes="逐項對照使用者的 5 個要求。(1)「立即部署」解讀為不用安裝、不用網路：把可攜的 Python 3.12（python-build-standalone 3.12.16，"
                "整個資料夾可以搬）與開發機兩個環境的套件放進 output\\runtime\\；開發機上是硬連結，複製後 py312 4.48 GB、py312gpu 5.40 GB，共約 8.4 萬個檔案。"
                "(2) .bat 全部改成純 cmd、只用 ASCII 與 CRLF 換行，中文訊息交給 webapp\\ctl.py 印，因為 cmd 用 OEM 字碼頁讀批次檔，"
                "chcp 65001 之後多位元組字元的行仍可能被切斷。(3) 網頁綁 0.0.0.0 讓區網連得到，但決策模型與 OCRia-1 的 worker 只綁 127.0.0.1，"
                "關閉伺服器的 API 只接受本機；防火牆由 allow_lan.bat 只對私人 / 網域網路開 TCP 8000。"
                "(4) E1–E4 是同一組 PaddleOCR 模型（det、rec、RepSVTR，權重約 0.3 GB）的不同後處理，沒有能單獨卸下的「E1 的模型」；"
                "佔記憶體的是 E5 決策模型（約 9 GB）與 E6 OCRia-1（約 10 GB），所以輪流做在模型層級，實體記憶體 ≤ 20 GB 時自動開啟（LOW_MEM=auto）。"
                "(5) PaddlePaddle 的 npu 指的是華為昇騰，Intel 的 NPU 要經過 OpenVINO；實測 NPU 比 OpenVINO CPU 又慢又不準，"
                "所以預設用 OpenVINO CPU，NPU 與內顯保留成選項。下方是部署包的內容與大小；16 GB 的電腦可以只複製必要項目與 E5（實測 T2 的最小複本）。")
    table(s, [["#", "要求", "做法", "結果"],
              ["1", "在其他電腦「立即」部署（不用安裝、不用網路）",
               "可攜的 Python 3.12（python-build-standalone，整個資料夾可以搬）＋ 開發機兩個環境的套件 → output\\runtime\\",
               "複本放在有空白與中文的路徑、全新的 LOCALAPPDATA 都能啟動（T1–T4）"],
              ["2", ".bat 不用 PowerShell，改成純 cmd",
               "start / stop / status / setup / allow_lan.bat：只用 ASCII、CRLF 換行；中文訊息由 webapp\\ctl.py 印",
               "只用 cmd 實測通過；.bat 裡沒有 powershell"],
              ["3", "同一個區網的人可以連",
               "網頁綁 0.0.0.0；worker 只綁 127.0.0.1；關閉 API 只接受本機；allow_lan.bat 開 TCP 8000（私人 / 網域網路）",
               "區網 IP 連得到；從區網 IP 呼叫關閉 API → 403"],
              ["4", "E1、E2、E3… 做完就不要佔記憶體，輪流使用",
               "E1–E4 是同一組 PaddleOCR 模型的不同後處理 → 在{{模型}}層級輪流：E1–E4 → E5 → E6，每段做完就放掉；LOW_MEM=auto（≤ 20 GB 時開）",
               "工作之間 10.9 → 0.97 GB；峰值只少 0.55 GB"],
              ["5", "可以的話支援 NPU（部署電腦 16 GB RAM）",
               "PaddlePaddle 的 npu 是華為昇騰 → Intel NPU 要經過 OpenVINO：paddle2onnx 轉成 ONNX，只換推論函式",
               "NPU 93.96%（−7 欄）、22.9 秒 / 份 → 預設 OpenVINO CPU（97.80%、13.8 秒）"]],
          0.55, 1.3, 12.2, col_w=[0.45, 2.75, 5.4, 3.6], size=10.5, row_h=0.6, align=["c", "l", "l", "l"])
    text(s, 0.55, 5.0, 12.2, 0.34, "部署包的內容（output\\）", size=12.5, bold=True, color=NAVY)
    parts = [("runtime\\py312", "可攜 Python 3.12\n＋ CPU 版套件", "4.48 GB"),
             ("runtime\\py312gpu", "GPU 版 PaddleOCR\n有 NVIDIA 才需要", "5.40 GB"),
             ("onnx\\", "det / rec / RepSVTR\nOpenVINO 用", "59 ＋ 73 ＋ 24 MB"),
             ("PaddleOCR 模型", "det ＋ rec ＋ RepSVTR\nE1–E4 共用", "權重約 0.3 GB"),
             ("E5 決策模型", "H2O-Lightning-4B\nCPU / GPU 都能跑", "約 9 GB"),
             ("E6 OCRia-1", "第二讀者\n只有 GPU 能用", "約 10 GB")]
    bw = 1.95
    gap = (12.2 - 6 * bw) / 5
    for i, (h, d, z) in enumerate(parts):
        x = 0.55 + i * (bw + gap)
        rect(s, x, 5.38, bw, 1.2, fill=LIGHT, line=LINE)
        text(s, x + 0.05, 5.42, bw - 0.1, 0.3, h, size=11, bold=True, color=NAVY, align="c")
        text(s, x + 0.05, 5.72, bw - 0.1, 0.5, d, size=10, color=INK, align="c", line=1.0, space=0)
        text(s, x + 0.05, 6.24, bw - 0.1, 0.3, z, size=11, bold=True, color=SEAL, align="c")
    text(s, 0.55, 6.62, 12.2, 0.34, "runtime 兩個環境共約 8.4 萬個檔案（開發機上是硬連結，不多佔空間）；16 GB 的電腦可以只複製必要項目 ＋ E5（實測 T2 的最小複本）",
         size=11, color=SLATE)

    # ---------------------------------------------------------------- 2 OpenVINO / NPU
    s = S("OpenVINO / NPU 實測（師大 182 欄）：NPU 反而變差", "19", tag="原創＋引用", refs=(14, 18),
          notes="師大 10 張、182 個確定欄位，在開發機（Core Ultra 5 125H、Intel Arc 內顯、AI Boost NPU）上比較四個推論後端。"
                "OpenVINO 讀不了 Paddle 3 的 PIR 格式（inference.json），要先用 paddle2onnx 轉成 ONNX；版本組合是試出來的，只有 paddle2onnx 2.1.0 ＋ paddlepaddle 3.1.1 可以。"
                "接法是只把 PaddleX 預測器裡的 runner 換成 OVRunner，前處理、後處理、CTC 機率掛鉤都不變，所以兩者的差異只來自數值誤差："
                "同一個輸入的最大絕對誤差 det 7×10⁻⁴、rec 3×10⁻⁵，內顯 FP32 1×10⁻⁷。OpenVINO CPU 與 Paddle 同為 97.80%（553 個欄位值只有 1 個不同），"
                "每份 13.8 秒；Paddle CPU（oneDNN 關閉）每頁 75–451 秒，所以快 5–33 倍。"
                "NPU 變差有兩個原因。第一，NPU 只接受固定尺寸與 FP16，PP-OCRv6 的偵測模型在 640×640、960×960、832×1312 都編譯失敗（VfTiling pass），"
                "偵測只能留在 CPU，而偵測正是最花時間的部分。第二，辨識模型只能 batch 1、依寬度分桶，FP16 的誤差（每個時間步 0.03–0.09）看起來很小，"
                "但 CTC 的 N-best 依路徑機率 P(π|x) = ∏ p_t(π_t) 排序（π 是一條對齊路徑，p_t 是第 t 步各字元的機率）；兩個候選的機率很接近時，"
                "每一步的小誤差在乘積中累積就會讓排序對調，而後面的 TTA 投票與約束求解都只在 N-best 中挑選，所以選出來的值改變，少對 7 欄。"
                "T = ⌊(W + 3) / 8⌋ 是辨識輸出的時間步數：模型在寬度方向的總步幅是 8，+3 來自卷積的補邊（由實測輸出長度確定）；分桶時右邊補 0，輸出只取前 T 個時間步。"
                "batch 6 的 FP16 最大誤差到 0.98，不能用。速度也沒有贏：偵測仍在 CPU、每個寬度桶第一次都要編譯、batch 1 無法平行。"
                "內顯 FP32 與 Paddle 一致，但每個新的輸入尺寸都要編譯 kernel，比 CPU 慢 4.7 倍。"
                "E5 決策模型沒有改用 NPU：它是 Qwen3.5 架構（24 層 Gated DeltaNet ＋ 8 層全注意力），OpenVINO / NPU 對這個架構的支援沒有驗證。")
    table(s, [["後端（OCR_ACCEL）", "與 Paddle 的輸出誤差", "師大 182 欄", "每份時間"],
              ["paddle（CPU，oneDNN 關閉）", "—", "97.80%", "每頁 75–451 秒"],
              ["{{openvino（CPU，預設）}}", "det 7 × 10⁻⁴、rec 3 × 10⁻⁵", "97.80%（553 個欄位值只有 1 個不同）", "{{13.8 秒}}"],
              ["igpu（Intel Arc 內顯，FP32）", "1 × 10⁻⁷", "97.80%", "64.6 秒（每種新尺寸都要編譯 kernel）"],
              ["npu（rec 在 NPU、det 在 CPU）", "rec FP16 0.03–0.09", "{{93.96%（−7 欄）}}", "22.9 秒（第一份含編譯 89 秒）"]],
          0.55, 1.3, 12.2, col_w=[3.1, 2.7, 3.4, 3.0], size=11, row_h=0.42, align=["l", "c", "c", "c"])
    text(s, 0.55, 3.5, 12.2, 0.34, "接法：OpenVINO 讀不了 Paddle 3 的 PIR 格式 → paddle2onnx 2.1.0 ＋ paddlepaddle 3.1.1 轉成 ONNX；"
         "只換 runner，前後處理與 CTC 機率掛鉤不變 → 差異只來自數值誤差", size=11, color=SLATE)
    text(s, 0.55, 3.95, 6.5, 0.36, "為什麼 NPU 反而變差", size=13.5, bold=True, color=SEAL)
    text(s, 0.55, 4.35, 6.5, 2.6, bullets([
        "NPU 只接受{{固定輸入尺寸}}與{{FP16}}",
        "偵測模型在 640×640、960×960、832×1312 都編譯失敗 → 偵測留在 CPU，而偵測最花時間",
        "辨識只能 batch 1、依寬度分桶（320–2560，右邊補 0）；batch 6 的 FP16 最大誤差 0.98 → 不能用",
        "FP16 誤差 0.03–0.09 會改變 CTC N-best 的{{排序}} → TTA 投票、約束求解都只在 N-best 中挑選 → 少對 7 欄",
        "速度也沒贏：偵測在 CPU、每個寬度桶第一次要編譯、batch 1 不能平行"], size=11.5), space=4)
    eq(s, r"P(\pi\,|\,x)=\prod_{t=1}^{T}p_t(\pi_t)", 7.35, 3.95, fs=18)
    eq(s, r"T=\lfloor (W+3)/8 \rfloor", 10.45, 4.0, fs=18)
    text(s, 7.35, 4.95, 5.4, 1.05, bullets([
        "π：一條對齊路徑；p_t(·)：第 t 個時間步各字元的機率",
        "W：文字行的寬度（補 0 前）；T：輸出的時間步（總步幅 8，+3 來自卷積補邊）",
        "兩個候選很接近時，每一步的小誤差在乘積中累積 → 排序對調"], size=11), space=3)
    r = rect(s, 7.35, 6.08, 5.4, 0.85, fill=PALE_BLUE, line=LINE)
    shape_text(r, "結論：沒有 NVIDIA GPU → 預設 OpenVINO CPU（與 Paddle 同準、快 5–33 倍）；NPU / 內顯保留成選項（start.bat npu / igpu），不建議用",
               size=11, color=INK, align="l")

    # ---------------------------------------------------------------- 3 模型輪流使用
    s = S("模型輪流使用：記憶體實測與決策模型在 CPU 上的速度", "19", tag="原創", refs=(2,),
          notes="工作分 3 段：一份文件先跑完所有頁的 E1–E4，放掉 PaddleOCR，再載入決策模型做 E5，放掉，最後 OCRia-1 做 E6（只有 GPU），放掉。"
                "決策模型放在 worker 程序：在 Python 程序裡刪掉 torch 模型，配置器不一定把記憶體還給 Windows，結束程序才可靠。"
                "實測 n06（勾 E1–E5）：GPU 可見時 53 秒、峰值 3.73 GB；把 GPU 藏起來（CUDA_VISIBLE_DEVICES=-1）改用 OpenVINO CPU 時，"
                "輪流（LOW_MEM=1）峰值 10.50 GB（worker 9.49 ＋ 網頁 0.96），完成後 0.97 GB；不輪流（LOW_MEM=0）峰值 11.05 GB，完成後 10.9 GB。"
                "峰值只差 0.55 GB，因為輪流時峰值約等於最大的單一模型加上網頁本身：M_peak ≈ max_k M_k + M_web（M_k 是第 k 個模型的記憶體，M_web 是網頁本身約 1 GB）；"
                "不輪流時是全部相加 Σ_k M_k + M_web，但 PaddleOCR 只有 1–2 GB，差距就小。要再降峰值只能讓最大的模型（決策模型 bf16 約 9.5 GB）變小，例如量化。"
                "輪流的價值在工作之間：決策模型的程序結束後，10 GB 還給系統。"
                "決策模型在 CPU 上每個選擇題約 3 分鐘：n06 有 4 題、12 次前向計算，每題要對每種選項排列各做一次 4B 模型的前向計算（含圖片 token）。"
                "前向計算量約 2 × P × L FLOPs（P = 參數量 4×10⁹，L = 輸入 token 數，約 10³）≈ 10¹³，CPU 的 bf16 實際算力約 10¹¹–10¹² FLOP/s，所以每次 10–100 秒。"
                "同樣的題目在網頁程序內慢一倍（366 / 415 秒，worker 184 / 209 秒，兩者都用約 9 個核心），原因沒有查清（可能是 Paddle、OpenVINO、torch 的執行緒池或 DLL 互相干擾），"
                "所以部署包的 start.bat 設 DECIDER_MODE=worker。知識層優先時很多頁沒有選擇題（po_047：0 題），等第一題才載入決策模型，這類文件完全不用載入。")
    stages = [("① 全部頁 E1–E4", "PaddleOCR 約 1 GB", PALE_BLUE), ("② E5", "決策模型 約 9 GB（worker 程序）", PALE_RED),
              ("③ E6", "OCRia-1（只有 GPU）", LIGHT), ("完成", "只剩網頁 約 1 GB", LIGHT)]
    sw, sg = 2.6, (12.2 - 4 * 2.6) / 3
    for i, (h, d, f) in enumerate(stages):
        x = 0.55 + i * (sw + sg)
        r = rect(s, x, 1.32, sw, 0.78, fill=f, line=LINE)
        shape_text(r, f"**{h}**\n{d}", size=11.5)
        if i < len(stages) - 1:
            a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + sw + 0.12), Inches(1.62), Inches(sg - 0.24), Inches(0.22))
            a.fill.solid(); a.fill.fore_color.rgb = rgb("A0AEC0"); a.line.fill.background()
            text(s, x + sw, 1.3, sg, 0.3, "放掉", size=10, color=MUTED, align="c")
    table(s, [["n06，勾 E1–E5", "峰值", "工作完成後", "時間"],
              ["GPU 可見", "3.73 GB", "約 1 GB（worker 已關閉）", "53 秒"],
              ["CPU ＋ OpenVINO，LOW_MEM=1（輪流；決策模型在 worker）", "10.50 GB（worker 9.49 ＋ 網頁 0.96）", "{{0.97 GB}}", "1,292 秒"],
              ["CPU ＋ OpenVINO，LOW_MEM=0（不輪流；決策模型在網頁程序內）", "11.05 GB", "10.9 GB（決策模型留著）", "1,593 秒"]],
          0.55, 2.3, 12.2, col_w=[5.0, 3.1, 2.6, 1.5], size=11, row_h=0.42, align=["l", "c", "c", "c"])
    text(s, 0.55, 4.15, 5.9, 0.36, "峰值為什麼只差 0.55 GB", size=13.5, bold=True, color=NAVY)
    eq(s, r"M_{\mathrm{peak}}^{\mathrm{rotate}}\approx\max_{k}M_k+M_{\mathrm{web}}", 0.6, 4.55, fs=17)
    eq(s, r"M_{\mathrm{peak}}^{\mathrm{keep}}\approx\sum_{k}M_k+M_{\mathrm{web}}", 0.6, 5.08, fs=17)
    text(s, 0.55, 5.65, 5.9, 1.3, bullets([
        "M_k：第 k 個模型（決策模型 bf16 約 9.5 GB、PaddleOCR 1–2 GB）；M_web：網頁本身約 1 GB",
        "峰值由最大的模型決定 → 要再降只能讓它變小（例如量化）；輪流的價值在{{工作之間}}"], size=11), space=3)
    text(s, 6.75, 4.15, 6.0, 0.36, "決策模型在 CPU 上", size=13.5, bold=True, color=NAVY)
    text(s, 6.75, 4.55, 6.0, 2.4, bullets([
        "每個選擇題約 3 分鐘：n06 有 4 題、12 次前向計算（每種選項排列一次，含圖片 token）",
        "估算：一次前向約 2·P·L ≈ 2 × 4×10⁹ × 10³ ≈ 10¹³ FLOPs；CPU 的 bf16 約 10¹¹–10¹² FLOP/s → 10–100 秒",
        "同樣的題目：worker 184 / 209 秒，網頁程序內 {{366 / 415 秒}}（都約 9 核）→ start.bat 設 DECIDER_MODE=worker（原因沒查清）",
        "延遲載入：po_047 沒有選擇題 → 不載入 → E1–E5 105 → 41 秒",
        "→ 只有 CPU 的電腦不適合即時使用 E5"], size=11), space=3)

    # ---------------------------------------------------------------- 4 部署包實測
    s = S("部署包實測：只用 cmd、中文路徑、區網、16 GB 情境", "19", tag="原創",
          notes="部署包實測都只用 cmd（bundle_cmd_test.py → phase18_results\\bundle_test\\），複本放在有空白與中文的路徑。"
                "T1：完整複本、預設參數；這台電腦的登錄檔有 NVIDIA 顯示卡，所以選 GPU 環境，但外接 GPU 沒有接上，Paddle 看不到 GPU，自動改用 CPU ＋ OpenVINO；"
                "134 秒就緒，用區網 IP 連得到，從區網 IP 呼叫關閉 API 得到 403，po_047 的 E4 22 個欄位全對，stop 後沒有殘留程序。"
                "T2：模擬 16 GB 的電腦，只複製必要項目與 E5，LOCALAPPDATA 指到空資料夾（模擬全新電腦）；44 秒就緒，po_047 勾 E1–E5 105 秒，"
                "worker 用的是部署包的 Python、用完就關閉，下一份工作重新載入 PaddleOCR 只要 7 秒。T2b：不輪流時 worker 只綁 127.0.0.1:8002。"
                "T3：npu 模式，accel=npu，stop 等程序真的結束才回報（19.6 秒）。T4：決策模型延遲載入後，po_047 沒有選擇題，不載入決策模型，E1–E5 只要 41 秒。"
                "allow_lan.bat 在沒有系統管理員權限時顯示訊息並停止；有權限的分支會改這台電腦的防火牆，所以沒有執行。"
                "限制：GPU 模式沒有從 cmd 版部署包實測（外接 GPU 測試時沒有接上，Phase 17 用 PowerShell 版測過）；"
                "區網只在本機用區網 IP 測，本機流量不經過防火牆，不能證明其他電腦連得到。")
    table(s, [["測試", "設定", "結果"],
              ["T1", "完整複本、預設參數（登錄檔有 NVIDIA → py312gpu → Paddle 看不到 GPU → 自動改 CPU ＋ OpenVINO）",
               "134 秒就緒；區網 IP 連得到；從區網 IP 呼叫關閉 API → 403；po_047 E4 22 / 22；stop 後沒有程序"],
              ["T2", "16 GB 最小複本（必要項目 ＋ E5）、cpu、LOW_MEM=1、全新的 LOCALAPPDATA",
               "44 秒就緒；po_047 E1–E5 105 秒，E4 / E5 22 / 22；worker 用部署包的 Python、用完關閉；下一份重新載入 PaddleOCR 7 秒"],
              ["T2b", "同上，LOW_MEM=0", "21 秒就緒；worker 只綁 127.0.0.1:8002；status 顯示「就緒（獨立程序，CPU）」"],
              ["T3", "完整複本、npu", "27–36 秒就緒；accel=npu；po_047 E4 22 / 22；stop 19.6 秒，之後沒有程序"],
              ["T4", "16 GB 最小複本、cpu、LOW_MEM=1、決策模型延遲載入", "po_047 E1–E5 {{41 秒}}（沒有選擇題 → 不載入決策模型），E5 22 / 22"],
              ["allow_lan.bat", "沒有系統管理員權限", "顯示「需要系統管理員」並停止（有權限的分支會改這台電腦的防火牆，沒有執行）"]],
          0.55, 1.3, 12.2, col_w=[1.4, 4.9, 5.9], size=10.5, row_h=0.56, align=["c", "l", "l"])
    text(s, 0.55, 5.35, 12.2, 1.6, bullets([
        "複本都放在有空白與中文的路徑（例如「桌面\\部署 測試」）；.bat 全部只用 cmd",
        "{{GPU 模式沒有從部署包實測}}：外接 GPU 測試時沒有接上（Phase 17 用 PowerShell 版測過）",
        "區網：本機用區網 IP 連得到，但本機流量不經過防火牆 → {{不能證明}}其他電腦連得到",
        "cmd 的細節：chcp 65001 之後多位元組字元的行仍可能被切斷 → .bat 只用 ASCII；伺服器用 start \"\" /B pythonw.exe；"
        "GPU 判斷用 nvidia-smi -L 或登錄檔的顯示卡清單（取代 WMI）"], size=11.5), space=3)

    # ---------------------------------------------------------------- 5 發現並修正的錯誤
    s = S("部署包實測時發現並修正的錯誤", "19", tag="原創",
          notes="這些錯誤都是在「模擬沒有 NVIDIA」（CUDA_VISIBLE_DEVICES=-1）與「從中文路徑的複本啟動」時才出現；以前的測試都在有 GPU、英文路徑的開發機上，所以沒測出來。"
                "(1) Paddle 的 C++ 在 Windows 用 ANSI API 開模型檔，中文路徑讀到空內容，出現 json parse_error.101；路徑不是 ASCII 時把 det、rec、RepSVTR（約 160 MB）"
                "複製到 %ProgramData%\\ocr-experiment\\models，只複製一次；OpenVINO 的 ONNX 與編譯快取、pypdfium2 讀中文路徑都沒有問題。"
                "(2) import paddle 會把 OMP_NUM_THREADS 設成 1，由網頁啟動的決策模型 worker 繼承後 torch 只用 1 個核心，一題超過 7 分鐘；"
                "沒有 CUDA 時改成 torch.set_num_threads(實體核心數)，9.3 核、一題約 3 分鐘。教訓：函式庫在 import 時改環境變數，子程序會繼承。"
                "(3) worker 一次只處理一個請求，計算中送 /shutdown 會逾時，原本等 30 秒就放著不管，留下佔 9 GB 的孤兒程序；改成不回應就強制結束程序樹。"
                "(4) start.bat 只在 GPU 分支設 VLM_PYTHON，CPU 模式下 worker 會優先用 %LOCALAPPDATA% 的開發環境；改成一律指向部署包的 runtime。"
                "(5) 只有 LF 換行的批次檔，cmd 的 goto / call 找標籤可能跨過 512 位元組的緩衝而找不到；make_bundle 一律寫 CRLF。"
                "(6) NPU 是第一次推論才編譯，裝置不存在時錯誤到第一份工作才出現；建立 OVRunner 時先查裝置，不能用就退回 OpenVINO CPU，個別尺寸編譯失敗也改用 CPU。"
                "(7) 知識層優先時很多頁沒有選擇題，決策模型卻先載入（CPU 上約 50 秒、9.5 GB）；改成第一個選擇題才載入（只改網頁的分段執行路徑，離線腳本結果不變）。"
                "其他：FLA 的 Triton kernel 沒有 CUDA 就報錯，改讓 import fla 失敗、transformers 用 torch 的實作；npu 模式 stop 太早回報，改成等程序真的結束。")
    table(s, [["錯誤", "原因", "修正 / 驗證"],
              ["中文路徑：PaddleOCR 載入失敗（json parse_error.101）", "Paddle（C++）在 Windows 用 ANSI API 開模型檔，中文路徑讀到空內容；以前的部署包都在英文路徑",
               "路徑不是 ASCII 時，把模型複製到 %ProgramData%（約 160 MB，一次）；OpenVINO、pypdfium2 讀中文路徑沒問題"],
              ["OMP 執行緒：CPU 上決策模型一題 > 7 分鐘、只用 0.98 核", "import paddle 把 OMP_NUM_THREADS 設成 1，由網頁啟動的 worker 繼承 → torch 只用 1 核",
               "沒有 CUDA 時 torch.set_num_threads(實體核心數) → 9.3 核、一題約 3 分鐘"],
              ["孤兒程序：佔 9 GB 的 worker 留著", "worker 一次只處理一個請求：計算中 /shutdown 逾時，等 30 秒就放著不管",
               "不回應就 taskkill /T /F → 計算中 stop.bat 10.1 秒關閉、沒有殘留"],
              ["worker 用到舊環境", "start.bat 只在 GPU 分支設 VLM_PYTHON → CPU 模式的 worker 優先用 %LOCALAPPDATA% 的開發環境",
               "一律指向部署包的 runtime；LOCALAPPDATA 指到空資料夾重測 → worker 用 runtime\\py312\\python.exe"],
              [".bat 只有 LF 換行", "cmd 的 goto / call 找標籤，可能跨過 512 位元組的緩衝而找不到", "make_bundle 一律寫成 CRLF"],
              ["指定 npu / igpu，但裝置不存在", "NPU 第一次推論才編譯 → 錯誤到第一份工作才出現",
               "建立時先查裝置，不能用就退回 OpenVINO CPU；個別尺寸編譯失敗也改用 CPU（test_accel_fallback.py）"],
              ["沒有選擇題也先載入決策模型", "知識層優先時很多頁 0 題（po_047），CPU 上仍先載入約 50 秒、9.5 GB",
               "第一個選擇題才載入（_LazyDecider）→ po_047 E1–E5 105 → 41 秒"],
              ["其他：FLA 沒有 CUDA 就報錯；npu 時 stop 太早回報", "FLA 的 Triton kernel 報「0 active drivers」；NPU 驅動還在釋放資源，8000 埠還佔著",
               "沒有 CUDA 時讓 import fla 失敗（改用 torch 實作）；等程序真的結束才回報 → 19.6 秒、沒有殘留"]],
          0.55, 1.3, 12.2, col_w=[2.9, 4.4, 4.9], size=10, row_h=0.6, align=["l", "l", "l"])


# =====================================================================================  Phase 19
def part_p19(D, S):
    KV1 = _j("compare_E4_KVoff_vs_E4_KVconf.json") or {}                  # 方法二：KV off → conf
    SEL = _j("compare_E4_KVconf_vs_E4_KVconf_SELLER.json") or {}           # 方法三：在方法二之上加店名排序器
    ALL = _j("compare_E4_KVoff_vs_E4_KVconf_SELLER.json") or {}            # 原本 → KV ＋ 店名
    DEC = _j("compare_E4_KVoff_vs_E4_KVconf_SELLER_DEC.json") or {}        # 原本 → 最終（＋ 補小數點）
    AR = _j("compare_E4_KVconf_SELLER_vs_E4_KVconf_SELLER_ARITH.json") or {}   # 兩條算術規則
    AD = _j("compare_E4_KVconf_SELLER_vs_E4_KVconf_SELLER_DEC.json") or {}     # 只留補小數點
    DR = _j("det_recall.json") or {}
    DC = _j("det_complete.json") or {}
    TS = _j("train_seller.json") or {}

    _section(D, "20", "Phase 19：每個 key 都對得上 value", "Phase 19：不同格式的單據，每個 key 都對得上 value（零 VLM）",
             "使用者要求（2026-12-04）：國內外不同格式的發票、收據、PO 單，每個 key 都要對到正確的 value；少漏框；精確度；零 VLM",
             ["要求與解讀：KV 的兩層、指標", "文獻：LayoutXLM、LiLT、Qianfan-OCR", "基準：錯誤是「放錯」，不是「沒讀到」",
              "方法一：通用 key → value 配對（規則 ＋ 幾何）", "方法二：配對 → 固定欄位的信心仲裁；方法三：店名行排序器",
              "沒有效 / 拿掉的做法（如實記錄）", "合計與結論"],
             notes="Phase 19 回應使用者 2026-12-04 的要求：讀完 參考資料\\20261204 的 Google 搜尋紀錄與三篇論文；國內 / 國外完全不同格式的發票、收據、PO 單，"
                   "每個 key 都要對到正確的 value；減少漏框 / 漏辨識；提升精確度；完全不用 VLM。這一節先拆解「key 對 value」的兩層與指標，再看文獻與基準，"
                   "然後是三個方法（通用 key → value 配對、配對 → 固定欄位的信心仲裁、店名行排序器），最後如實列出沒有效或拿掉的做法與合計。"
                   "成對比較、漏框與店名排序器的數字讀 phase19_results 的 JSON；配對正確率與錯誤拆解的檔案已被之後的實驗覆寫，"
                   "所以用 findings §2u 記錄的 Phase 19 定案數字。")

    # ---------------------------------------------------------------- 1 要求與解讀
    s = S("要求與解讀：「每個 key 都對得上 value」分兩層", "20", tag="原創", refs=(121,),
          notes="「每個 key 都對得上 value」可以分成兩層。第一層是固定欄位：核銷 schema 或國外 KIE 要的總計、日期、單號、店名等，值要對而且放在對的欄位，"
                "指標是固定欄位正確率（slots）；Phase 17 的 E4K 在 SROIE 65.4%、WildReceipt 63.0%、CORD 89.2%、FATURA 83.6%，而標註的值約 90% 都讀得到，"
                "所以主要錯誤是讀到了但放錯欄位。第二層是一般的 key → value 配對：文件上印的任何標籤（「交貨日期：」「Invoice No.」「TOTAL」）都要找到它的值；"
                "這是新的指標，評三件事：key 有沒有找到、配到的值的框有沒有蓋到 GT 值框（區域對）、值的文字對不對（文字對）。"
                "可以評的資料是增值税发票（XFUND 格式的 question / answer ＋ linking）、WildReceipt（*_key 與 *_value 類別）與 CORD（is_key）；本機沒有 XFUND 與 FUNSD。"
                "零 VLM 的界線：E5 的 4B 決策模型與 E6 的 OCRia-1 都不用；只看文字 ＋ 座標的小模型（梯度提升樹、LiLT）算零 VLM，但要註明授權與 CPU 速度。"
                "評測切分沿用 Phase 17，但 WildReceipt test 因為配對規則是看著它的錯誤調的，改列開發集；乾淨的測試是 FATURA（規則定案後才評），"
                "配對另外用沒看過的 WildReceipt train 與 CORD dev 做保留驗證。每個方法都做成對比較，台灣單據（師大）每一步都回歸。")
    rect(s, 0.55, 1.35, 4.75, 5.55, fill=LIGHT, line=LINE)
    text(s, 0.7, 1.42, 4.45, 0.36, "使用者的要求（2026-12-04）", size=13, bold=True, color=NAVY)
    text(s, 0.7, 1.82, 4.45, 3.0, bullets([
        "讀完 參考資料\\20261204：Google 搜尋紀錄、LayoutXLM、LiLT、Qianfan-OCR",
        "國內 / 國外完全不同格式的發票、收據、PO 單：{{每個 key 都要對到正確的 value}}",
        "減少漏框 / 漏辨識",
        "精確度提升",
        "以{{完全不用 VLM}} 為目標"], size=11.5), space=4)
    text(s, 0.7, 4.75, 4.45, 0.36, "零 VLM 的界線", size=13, bold=True, color=NAVY)
    text(s, 0.7, 5.15, 4.45, 1.7, bullets([
        "E5（4B 決策模型）、E6（OCRia-1）都不用",
        "只看文字 ＋ 座標的小模型（梯度提升樹、LiLT）算零 VLM；註明授權與 CPU 速度"], size=11.5), space=4)
    _box(s, 5.5, 1.35, 7.25, 1.75, "(a) 固定欄位放對（slots）", [
        "核銷 schema / 國外 KIE 的總計、日期、單號、店名…：值對，而且放在對的欄位",
        "Phase 17 的 E4K：SROIE 65.4%、WildReceipt 63.0%、CORD 89.2%、FATURA 83.6%",
        "標註的值約 90% 讀得到 → 主要錯誤是{{讀到了但放錯}}"], fill=PALE_BLUE)
    _box(s, 5.5, 3.22, 7.25, 1.75, "(b) 一般的 key → value 配對（KV，新指標）", [
        "文件上印的任何 key（「交貨日期：」「Invoice No.」「TOTAL」）→ 它的值",
        "評三件事：key 找到 → 值的框蓋到 GT 值框（區域對）→ 值的文字也對（文字對）",
        "可評的資料：增值税发票（XFUND 格式）、WildReceipt（*_key → *_value）、CORD（is_key）"], fill=PALE_RED, head_col=SEAL)
    text(s, 5.5, 5.12, 7.25, 0.36, "評測切分", size=13, bold=True, color=NAVY)
    text(s, 5.5, 5.5, 7.25, 1.45, bullets([
        "開發：SROIE、CORD、增值税发票、師大；WildReceipt 的配對規則看著它調 → 改列開發集",
        "測試：{{FATURA}}（規則定案後才評）；配對另用沒看過的 WildReceipt train、CORD dev 做保留驗證",
        "每個方法都做成對比較（McNemar ＋ 文件層級 bootstrap）；師大每一步都回歸"], size=11), space=3)

    # ---------------------------------------------------------------- 2 文獻
    s = S("三篇文獻：版面資訊主要幫的是「配對」", "20", tag="引用＋原創", refs=(118, 119, 120, 121),
          notes="三篇論文由子代理平行讀完（方法、數據、授權、能不能零 VLM / CPU 用）。LayoutXLM 是多語的 LayoutLMv2，輸入文字、框與影像，BASE 345M；"
                "它同時發表 XFUND（7 種語言，每種 149 份訓練、50 份測試）。任務分兩段：語意實體辨識（SER）把每段文字分成 header / question（key）/ answer（value）/ other；"
                "關係抽取（RE）把實體兩兩配成候選，頭、尾各過一層前饋網路，用雙仿射打分 s(h, t) = hᵀUt + W[h; t] + b 判斷是不是 key → value"
                "（h、t 是頭 / 尾實體的向量，U 是雙線性矩陣，W、b 是線性項）。"
                "關鍵比較：中文純文字 XLM-R 的 SER 已有 0.8774，加上版面只多 0.015，但 RE 從 0.5105 到 0.7073，多了約 0.20，所以版面資訊主要幫的是配對，不是分類；"
                "零樣本（只用英文訓練）中文 SER 0.6019、RE 0.4494，沒看過的語言 / 版面會大跌。LayoutXLM 的權重、XFUND 與 PaddleOCR 的 VI-LayoutXLM 都是 CC BY-NC-SA 4.0"
                "（非商業），公司內部業務不能用。LiLT 是文字流（任何 RoBERTa 類）與版面流（6.1M 參數）平行，用 BiACM 把兩流同一層的注意力分數相加，"
                "只吃 OCR 文字與框、不看影像，所以是零 VLM；程式碼與權重標 MIT。XFUND 中文 SER 0.8938、RE 0.7297；消融顯示只在輸出端把文字與版面串接（late fusion）"
                "比純文字還差（0.6751 vs 0.7207），要做文字與幾何的交互。限制：要有標註資料微調、論文的 RE 是在給定正確實體下評的、沒有速度數字；"
                "公司用 LiLT ＋ XLM-R（都 MIT）最安全，但論文沒有這個組合的數字。Qianfan-OCR 是 4B 級的端到端 VLM（Qwen3-4B ＋ ViT，Apache-2.0），"
                "5 個公開 KIE 基準平均 87.9，但沒有任何非 VLM 管線的 KIE 對照；可借的是想法：每個欄位準備多種跨地區的描述、用商業規則過濾資料、先分版面區塊、"
                "兩條獨立路徑一致才放行。使用者的 Google 搜尋紀錄另外建議在地格式正規化、算術校驗不合就重排候選、明細表三階段。")
    tb = table(s, [["文獻", "方法", "關鍵數字", "授權 / 能不能用"],
                   ["LayoutXLM（2021）\n＋ XFUND 資料集", "多語 LayoutLMv2：文字 ＋ 框 ＋ 影像，BASE 345M；兩段式：SER（header / question / answer / other）→ RE（實體兩兩配對、雙仿射打分）",
                    "XFUND 中文：SER 0.8924、RE 0.7073；純文字 XLM-R：SER 0.8774、{{RE 0.5105}}；零樣本（只用英文）SER 0.6019、RE 0.4494",
                    "權重、XFUND、PaddleOCR 的 VI-LayoutXLM 都是 CC BY-NC-SA 4.0（非商業）→ {{不能用}}"],
                   ["LiLT（ACL 2022）", "文字流（任何 RoBERTa 類）＋ 版面流（6.1M）＋ BiACM；只吃 OCR 文字 ＋ 框，{{不看影像}}；約 0.3B",
                    "CORD SER 0.9607；XFUND 中文 SER 0.8938、RE 0.7297（多任務 RE 0.8471）；零樣本 SER 0.6152、RE 0.4764；只在輸出端串接 0.6751 < 純文字 0.7207",
                    "程式碼與權重 MIT → 可以（LiLT ＋ XLM-R 都 MIT）；要標註資料與 GPU 微調；RE 是在給定正確實體下評的"],
                   ["Qianfan-OCR（2026）", "4B 級端到端 VLM（Qwen3-4B ＋ ViT）；每個欄位準備多種跨地區的描述、用商業規則過濾資料、先分版面區塊、兩條獨立路徑一致才放行",
                    "5 個公開 KIE 基準平均 87.9；沒有任何非 VLM 管線的 KIE 對照", "Apache-2.0；但它是 VLM → {{只借想法}}"]],
               0.55, 1.3, 12.2, col_w=[2.0, 4.0, 3.7, 2.5], size=10, row_h=1.08, align=["l", "l", "l", "l"])
    tb.table.rows[0].height = Inches(0.38)
    text(s, 0.55, 5.0, 12.2, 1.95, bullets([
        "共同訊息：{{版面主要幫的是 key → value 配對}}——XFUND 中文加了版面，SER 只多 +0.015，RE 多 +0.20 → 方法一用「幾何關係」做配對",
        "沒看過的語言 / 版面會大跌（零樣本 RE 0.45–0.48）→ 規則 ＋ 幾何不需要訓練資料；學習只用在小的特徵模型（店名行排序器）",
        "LiLT 的消融：要做「文字 × 幾何」的交互，不是各算各的再相加 → 配對的打分同時看對齊與距離",
        "Google 搜尋紀錄（使用者）的建議：在地格式正規化、算術校驗不合 → 候選重排、明細表三階段 → 算術用在補小數點；明細表、LiLT 留到下一步"],
        size=11.5), space=4)

    # ---------------------------------------------------------------- 3 基準
    s = S("基準：固定欄位的錯，幾乎都是「讀到了但放錯」", "20", tag="原創", refs=(84, 85, 81, 83, 86),
          notes="基準用 Phase 17 快取的零 VLM E4 結果，先把固定欄位的錯拆成三類（slot_errors.py）：讀到但放錯 = GT 的值在整頁 OCR 的某一行讀得到，"
                "但欄位放了別的值；讀到但空白 = 讀得到，欄位卻是空的；沒讀到 = 整頁 OCR 都沒有這個值，屬於偵測或辨識的問題，指派救不回。"
                "結果「沒讀到」只佔全部項目的 0–4%，錯的欄位裡 82–100% 是讀到了但放錯或沒放，所以這一階段的主戰場是配對與指派，不是 OCR。"
                "最差的欄位：SROIE 店名放錯 58%、地址放錯 40% 加空白 12%；WildReceipt 地址空白 50%、時間放錯 28%；FATURA 賣方放錯 56%、到期日放錯 31%、"
                "稅空白 23%、賣方稅號空白 50%；增值税发票的發票號碼 100% 放錯，買方與金額 100% 空白。"
                "漏框與漏辨識（det_recall.py）：GT 框被偵測框覆蓋 ≥ 0.5 才算有偵測到；文字比對前做 NFKC、去空白，增值税发票的 GT 轉成繁體。"
                "漏框只有 1.1–5.3%，集中在單獨的短數字（WildReceipt 的數量漏 12.0%）與直書或小字的 key（增值税发票的 question 漏 10.3%）；"
                "有框時辨識完全正確 87–95%，長字串較差（WildReceipt 地址 79.7%、增值税发票的值 79.3%）。SROIE 的標註沒有 key / value 類別，只看全部的框。")
    text(s, 0.55, 1.3, 6.5, 0.34, "固定欄位的錯誤拆解（零 VLM 的 E4，Phase 17 快取）", size=12.5, bold=True, color=NAVY)
    rows = [["資料集", "項目", "正確", "讀到但放錯", "讀到但空白", "沒讀到"]]
    share, absent = [], []
    for ds, ok, mis, emp, ab in SLOT_P19:
        n = (KV1.get(ds) or {}).get("n")                   # 項目數 = 成對比較的 n（同一批固定欄位）
        rows.append([DS_ZH[ds], f"{n:,}" if n else "—", pc(ok), pc(mis), pc(emp), pc(ab)])
        share.append((mis + emp) / (1 - ok))
        absent.append(ab)
    table(s, rows, 0.55, 1.7, 6.5, col_w=[1.55, 0.85, 0.95, 1.15, 1.15, 0.85], size=10.5, row_h=0.4, align=["l", "c", "c", "c", "c", "c"])
    text(s, 7.25, 1.3, 5.5, 0.34, "漏框 / 漏辨識（E1 偵測行 vs GT 框）", size=12.5, bold=True, color=NAVY)
    rows = [["資料集", "GT 框", "漏框", "有框時辨識全對", "整體讀到"]]
    for ds in ("WildReceipt", "CORD", "SROIE", "VAT"):
        a = ((DR.get(ds) or {}).get("by_class") or {}).get("全部")
        if a:
            rows.append([DS_ZH[ds], f"{a['n']:,}", pc(1 - a["det_recall"], 2), pc(a["rec_exact_given_det"]), pc(a["end_to_end_exact"])])
    table(s, rows, 7.25, 1.7, 5.5, col_w=[1.45, 0.95, 0.85, 1.3, 0.95], size=10.5, row_h=0.4, align=["l", "c", "c", "c", "c"])
    lo, hi = (min(share) * 100, max(share) * 100) if share else (0, 0)
    text(s, 0.55, 4.25, 12.2, 2.7, bullets([
        f"錯的固定欄位裡，{{{{{lo:.0f}–{hi:.0f}% 是「讀到但放錯 / 空白」}}}}；「沒讀到」只佔全部的 {min(absent) * 100:.0f}–{max(absent) * 100:.0f}%"
        " → 主戰場是{{配對與指派}}，不是 OCR" if share else "—",
        "最差的欄位：SROIE 店名放錯 58%、地址放錯 40% ＋ 空白 12%；WildReceipt 地址空白 50%、時間放錯 28%；FATURA 賣方放錯 56%、到期日放錯 31%；"
        "增值税发票 發票號碼放錯 100%、買方 / 金額空白 100%",
        "漏框集中在兩種文字：單獨的短數字（WildReceipt 數量漏 12.0%）、直書或小字的 key（增值税发票 question 漏 10.3%）；"
        "長字串較常讀錯（WildReceipt 地址全對 79.7%、增值税发票的值 79.3%）",
        "定義：讀到但放錯 = 值在整頁 OCR 的某一行讀得到，欄位卻放了別的值；讀到但空白 = 讀得到、欄位空白；沒讀到 = 整頁 OCR 都沒有（指派救不回）；"
        "漏框 = GT 框被偵測框覆蓋 < 0.5"], size=11.5), space=4)

    # ---------------------------------------------------------------- 4 方法一
    s = S("方法一：通用 key → value 配對（規則 ＋ 幾何，沒有訓練）", "20", tag="原創＋引用", refs=(118, 119),
          notes="kv_link.py 照 LayoutXLM / LiLT 的兩段式（先分出 key，再找 key 的值），但兩段都用規則與幾何，不用模型、也沒有訓練，只用 OCR 的文字與框。"
                "第一段切段：多語 key 詞庫涵蓋中簡繁（含 OCR 形近誤讀）、英、德、法、西、義、荷、印尼、馬來、日，黏在一起的 key（SALESTAX、ORDERTOTAL）也認得；"
                "同一行的「key：值」拆開；表單把標籤字拉開排版（「名　稱：」「合　計」）時先併框；直書的「購買方 / 銷售方」只當區塊標籤。"
                "第二段找值：對每個 key k 與候選值 v 算分數。同一行 3.0；同一列右邊 s = 2.0 − 0.5·min(1, |c_y(k) − c_y(v)| / h) − 0.2·max(0, x₀(v) − x₁(k)) / W，"
                "其中 c_y 是框中心的高度、h 是全頁行高的中位數、W 是頁寬、x₀ 與 x₁ 是框的左、右邊；所以先比對得多齊（以行高為單位、權重 0.5），"
                "再比多遠（以頁寬為單位、權重 0.2）。正下方 s = 1.5 − 0.2·Δy / h（Δy 是值在 key 下方的距離）；欄頭往下同一欄 s = 1.0，有幣別符號 +0.6，該列有「合計」+1.5。"
                "型別不合的候選直接不配（金額要像錢：百分比、10 位以上數字、代碼都不是；日期要能解析），表單印好的字（縣市、註記欄）不是值。"
                "最後依分數由高到低做全域一對一指派，每個值只給一個 key；同一行有日期 ＋ 時間或好幾個金額時拆成各自的值。"
                "為什麼先比對齊：只比水平距離時，下一列的 key 離值稍微近一點就會搶走這一列的值，這是 WildReceipt 配對從 51% 到 81% 過程中最大的一步。"
                "下方列出的錯誤類型，每一個都是看錯誤例子找到並修正的（v1 → v5）。")
    steps = [("① 切段：哪些字是 key（同 SER）", [
                 "多語 key 詞庫：中簡繁 ＋ OCR 形近誤讀、英、德、法、西、義、荷、印尼、馬來、日；黏字也認（SALESTAX、ORDERTOTAL）",
                 "同一行「key：值」拆開；拉開的標籤字（「名　稱：」「合　計」）先併框；直書「購買方 / 銷售方」只當區塊"], 1.55),
             ("② 找值：key 配哪個值（同 RE）", [
                 "候選：同一行、同一列右邊（容許約 3° 歪斜）、正下方、欄頭往下同一欄",
                 "型別要相容：金額要像錢（百分比、10 位以上數字、代碼都不是）；表單印好的字不是值"], 1.4),
             ("③ 全域一對一指派", [
                 "所有 (key, 值) 依分數由高到低指派，每個值只給一個 key；同一行有日期 ＋ 時間或好幾個金額 → 拆開"], 1.05)]
    y = 1.3
    for head, body, h in steps:
        _box(s, 0.55, y, 6.3, h, head, body, size=10.5, head_size=12)
        y += h + 0.1
    text(s, 7.05, 1.3, 5.7, 0.36, "幾何打分（k = key、v = 候選值）", size=12.5, bold=True, color=NAVY)
    eq(s, r"s_{\mathrm{right}}=2.0-0.5\,\min\left(1,\frac{|c_y(k)-c_y(v)|}{h}\right)-0.2\,\frac{\max(0,\,x_0(v)-x_1(k))}{W}", 7.1, 1.72, fs=15, max_w=5.6)
    eq(s, r"s_{\mathrm{below}}=1.5-0.2\,\frac{\Delta y}{h},\qquad s_{\mathrm{line}}=3.0", 7.1, 2.45, fs=15, max_w=5.6)
    eq(s, r"s_{\mathrm{col}}=1.0+0.6\,\mathbf{1}[\mathrm{currency}]+1.5\,\mathbf{1}[\mathrm{total\ row}]", 7.1, 3.02, fs=15, max_w=5.6)
    text(s, 7.05, 3.5, 5.7, 1.7, bullets([
        "c_y：框中心的高度；h：全頁行高的中位數；W：頁寬；x₀、x₁：框的左、右邊；Δy：值在 key 下方的距離",
        "1[·]：條件成立為 1（有幣別符號；該列有「合計」）",
        "{{先比對齊、再比距離}}：只比水平距離時，下一列的 key 會搶走這一列的值（WildReceipt 51% → 81% 中最大的一步）"], size=10.5), space=3)
    text(s, 0.55, 5.55, 12.2, 0.34, "修掉的錯誤類型（v1 → v5，每一個都是看錯誤例子找到的）", size=12, bold=True, color=NAVY)
    text(s, 0.55, 5.9, 12.2, 1.05,
         "「58.22」被當成時間（58 分 22 秒）；同一列只看水平距離；黏字 key；key 裡的數字 / 百分比（TAX1、9.00%TAX）被當成值；「（小寫）」被當成 key；"
         "密碼區的代碼被當成金額；稅率的檢查太鬆；欄頭往下只取最下面（拿到價稅合計）；「地址、電話」被拆成兩個 key；直書區塊標籤搶值；嵌在品名裡的「手機」被當成 key",
         size=11, color=INK)

    # ---------------------------------------------------------------- 5 配對結果
    s = S("配對結果：v1 → v5；沒看過的資料差不多（沒有過度擬合）", "20", tag="原創",
          notes="eval_kv.py 有兩種模式：GT 框模式把 GT 的框與文字當成 OCR 結果，只評配對方法本身；OCR 模式用 Phase 17 快取的 E1 偵測行，是端到端的數字，"
                "漏框、辨識錯、行合併都算進去。每個 GT 配對評三件事：key 有沒有被某個預測的 key 段落蓋到；那個 key 配到的值，框有沒有蓋到 GT 值框"
                "（交集 / GT 面積 ≥ 0.3 或交集 / 預測面積 ≥ 0.5）——表中的「值的區域對」；值的文字（NFKC、去空白、小寫，金額比數值）是否等於 GT 值——「文字對」。"
                "v1 → v5 每一版都是看錯誤例子修的，所以增值税发票、WildReceipt test、CORD test 是開發集；沒看過的 WildReceipt train（1,210 份）與 CORD dev（100 份）"
                "只能用 GT 框模式（沒有 OCR 快取），結果與開發集差不多，表示規則沒有過度擬合。文字對比區域對低，是配對對了、但值的 OCR 讀錯字。"
                "表中是 findings §2u 記錄的 Phase 19 定案數字（eval_kv 的結果檔之後被 Phase 20 的實驗覆寫）。")
    rows = [["資料集（份數）", "GT 配對", "GT 框模式：值的區域對\nv1 → v5", "OCR 模式：值的區域對\nv1 → v5", "OCR 模式：值的文字對"]]
    for name, docs, n, g1, g5, o1, o5, ot in KV_P19:
        if g1 is None:                                   # 保留驗證：只有 GT 框模式
            rows.append([f"{name}（{docs:,}）", f"{n:,}", f"{{{{{pc(g5)}}}}}", "—（沒有 OCR 快取）", "—"])
        else:
            rows.append([f"{name}（{docs:,}）", f"{n:,}", f"{pc(g1)} → {pc(g5)}", f"{pc(o1)} → {{{{{pc(o5)}}}}}", pc(ot)])
    tb = table(s, rows, 0.55, 1.3, 12.2, col_w=[3.6, 1.2, 2.6, 2.6, 2.2], size=11, row_h=0.46, align=["l", "c", "c", "c", "c"])
    tb.table.rows[0].height = Inches(0.62)
    kp = {r[0]: r for r in KV_P19}
    text(s, 0.55, 4.25, 12.2, 2.7, bullets([
        "兩種模式：GT 框模式 = 把 GT 的框與文字當成 OCR 結果（只評配對方法）；OCR 模式 = Phase 17 快取的 E1 偵測行（漏框、辨識錯、行合併都算進去）",
        "區域對 = key 配到的值，框蓋到 GT 值框（交集 / GT 面積 ≥ 0.3 或 交集 / 預測面積 ≥ 0.5）；文字對 = 值的文字也相同",
        f"規則是看著上面三個資料集的錯誤調的 → 它們是開發集；{{{{沒看過的}}}} WildReceipt train / CORD dev "
        f"{pc(kp['保留驗證：WildReceipt train'][4])} / {pc(kp['保留驗證：CORD dev'][4])}，"
        f"與開發集的 {pc(kp['WildReceipt test'][4])} / {pc(kp['CORD test'][4])} 差不多 → 沒有過度擬合",
        f"增值税发票：OCR 模式下 key 找到 {pc(KV_VAT_KEY_FOUND)}（key 和值常在同一個偵測框裡）；"
        f"文字對 < 區域對：配對對了，但值的 OCR 讀錯字（WildReceipt {pc(kp['WildReceipt test'][6])} vs {pc(kp['WildReceipt test'][7])}）"],
        size=11.5), space=4)

    # ---------------------------------------------------------------- 6 方法二
    s = S("方法二：配對 → 固定欄位的信心仲裁（KV_MODE=conf）", "20", tag="原創＋引用", refs=(120,),
          notes="schema._apply_kv 把方法一的配對結果接到固定欄位：規則與排序器先選，配對再補或換。國外單據：配對的信心依位置（同一行 0.9、同一列右邊 0.85、"
                "同一欄 0.8、下方 0.7），高於現有的值才換。台灣單據（統一發票、收據、採購單）的規則與知識層最強，所以只補空的，而且不補金額；大陸增值税发票不算台灣單據。"
                "現有的值沒通過格式檢查時，配對可以換：統一發票號碼不是 2 個英文字母 ＋ 8 個數字、「key ＋ 值」黏在一起、8 碼統編卻配對到 15 / 18 碼的稅號。"
                "好幾個「總計」時，先看 key 多明確（Grand Total、Amount Due、含稅、四捨五入 > Total > Due），同一級取最大的金額。"
                "同一欄位的配對彼此矛盾時信心乘 0.8，這是 Qianfan-OCR「兩條獨立路徑一致才放行」的變形。"
                "結果是 KV off 與 KV conf 的成對比較（compare_items.py）：McNemar 精確檢定只看結果不同的項目，b = 原本對、現在錯，c = 原本錯、現在對，"
                "p = 2·P(Bin(b + c, 0.5) ≤ min(b, c))；95% CI 以文件為單位重抽 2000 次，FATURA 另做版型層級的重抽。"
                "FATURA 是測試集，規則定案後才第一次評；到期日 66% → 100%、稅 67% → 94%。增值税发票的發票號碼、買方、買方稅號、金額原本都是 0。"
                "師大固定欄位 160 個值 137 對，不變（台灣單據只補空的）。WildReceipt 的基準 63.52% 已含兩個與配對無關的修正（國外發票的時間欄位、11.39AM 這種用點的時間），"
                "兩邊都有；findings 表中較早的 62.96% → 66.19% 是修正前的數字。調整時發現一個錯：只比英數字的黏字檢查遇到中文值時兩邊都變空字串、被判成相同，"
                "已知買受人被蓋掉，已修成要有數字才比。")
    rect(s, 0.55, 1.3, 12.2, 2.1, fill=LIGHT, line=LINE)
    text(s, 0.7, 1.36, 5.95, 2.0, bullets([
        "國外單據：配對的信心（同一行 0.9、同一列右邊 0.85、欄 0.8、下方 0.7）{{高於現有的值才換}}",
        "台灣單據（統一發票 / 收據 / 採購單）：{{只補空的}}，而且不補金額（台灣的算術 / 收銀機規則比較可靠）",
        "現有的值沒通過格式檢查 → 配對可以換（發票號碼不是 2 英 ＋ 8 數、「key ＋ 值」黏在一起、8 碼統編 vs 15 / 18 碼稅號）"], size=10.5), space=3)
    text(s, 6.75, 1.36, 5.9, 2.0, bullets([
        "好幾個「總計」：先看 key 多明確（Grand Total / Amount Due / 含稅 / 四捨五入 > Total > Due），同一級取最大的金額",
        "同一欄位的配對彼此矛盾 → 信心 × 0.8（Qianfan：兩條獨立路徑一致才放行）",
        "大陸增值税发票不算台灣單據；中文值的「黏字」檢查要有數字才比（否則已知買受人被蓋掉）"], size=10.5), space=3)
    rows = [["資料集", "角色", "固定欄位正確率\nKV off → conf", "變好 / 變壞", "McNemar p", "差的 95% CI（pp）"]]
    for ds, role in (("FATURA", "{{測試}}（規則定案後才評）"), ("VAT", "開發"), ("WildReceipt", "開發（配對看著它調）"), ("SROIE", "開發"), ("CORD", "開發")):
        r = KV1.get(ds)
        if not r:
            continue
        ci = r.get("ci95") or {}
        cis = f"文件 {_ci(ci.get('doc'))}；版型 {_ci(ci.get('template'))}" if ci.get("template") else _ci(ci.get("doc"))
        rows.append([DS_ZH[ds], role, f"{pc(r['acc_A'], 2)} → {pc(r['acc_B'], 2)}", _pm(r), _p(r.get("p")), cis])
    rows.append(["師大（固定欄位 160 個值）", "開發（回歸）", "137 → 137 對（不變）", "—", "—", "—"])
    tb = table(s, rows, 0.55, 3.55, 12.2, col_w=[2.3, 2.5, 2.3, 1.5, 1.4, 2.2], size=10.5, row_h=0.4, align=["l", "l", "c", "c", "c", "c"])
    tb.table.rows[0].height = Inches(0.55)
    text(s, 0.55, 6.55, 12.2, 0.4, "FATURA：到期日 66% → 100%、稅 67% → 94%；增值税发票：發票號碼 0 → 100%、買方 0 → 97%、買方稅號 0 → 95%、金額 0 → 100%、稅 12 → 100%",
         size=11, color=SLATE)

    # ---------------------------------------------------------------- 7 方法三：店名行排序器
    ev = TS.get("eval") or {}
    tr = TS.get("train") or {}
    s = S("方法三：沒有 key 的店名 → 行排序器", "20", tag="原創",
          notes="店名通常沒有標籤，只能靠版面。GT 店名在閱讀順序的位置：SROIE 第 1 / 2 / 3 行分別 45% / 28% / 11%，WildReceipt 第 1 行 74%，"
                "但 FATURA 在第 6–7 行（上面是標題與 logo），所以「取第一行」不能跨格式。原本的選法：只用規則 SROIE 52%、WildReceipt 52%；"
                "Phase 15 的欄位排序器 SROIE 41%、WildReceipt 63%，會選到 CASH、USER、Qty、HGH 這種字。"
                "行排序器（seller_rank.py）對頁上每一行 ℓ 算特徵 φ(ℓ)，用梯度提升樹 f 打分，取分數最高的一行：ℓ̂ = argmax_ℓ f(φ(ℓ))。"
                "特徵包括位置（閱讀順序、置中）、字高（相對全頁中位數）、字的種類（公司字尾、INVOICE / CASH / TOTAL 這種通用字、地址或登記號碼的線索、日期 / 時間 / 電話）、"
                "上下文（下一行是不是地址或登記號碼）與配對角色（是不是 key、是不是別的欄位的值，來自方法一）；樹因此學到「標題下面、地址上面」這種相對位置。"
                "標籤是與 GT 店名最像的一行（相似度 ≥ 80，也試這一行 ＋ 下一行）。訓練資料是 Phase 15 的 foreign_train，排除評測文件與 FATURA 的測試版型，"
                "三個資料集的總權重相同；在 CPU 上執行。評分是店名完全相同才算對；上限是頁上有一行（或兩行合併）與 GT 相似度 ≥ 80 的比例，"
                "到上限的差距主要是選對了行、但有一兩個字讀錯。「店名跨兩行就合併」在 SROIE 小幅進步、在 WildReceipt 明顯退步，所以不用。"
                "接進固定欄位後（在方法二之上的成對比較）三個資料集都顯著進步。")
    text(s, 0.55, 1.3, 5.6, 0.34, "GT 店名在閱讀順序的位置", size=12.5, bold=True, color=NAVY)
    text(s, 0.55, 1.66, 5.6, 1.3, bullets([
        "SROIE：第 1 / 2 / 3 行 45% / 28% / 11%",
        "WildReceipt：第 1 行 74%",
        "FATURA：第 6–7 行（上面是標題、logo）→ 不能只取第一行"], size=11), space=2)
    text(s, 0.55, 2.85, 5.6, 0.34, "原本的選法", size=12.5, bold=True, color=NAVY)
    text(s, 0.55, 3.2, 5.6, 1.0, bullets([
        "只用規則：SROIE 52%、WildReceipt 52%",
        "Phase 15 的排序器：SROIE 41%、WildReceipt 63%（會選到 CASH、USER、Qty、HGH 這種字）"], size=11), space=2)
    text(s, 6.4, 1.3, 6.35, 0.34, "每一行 ℓ 的特徵 φ(ℓ) → 梯度提升樹 f（CPU）", size=12.5, bold=True, color=NAVY)
    text(s, 6.4, 1.66, 6.35, 1.2,
         "閱讀順序、置中、字高（相對全頁中位數）、公司字尾、通用字（INVOICE、CASH、TOTAL…）、地址 / 登記號碼線索、日期 / 時間 / 電話、"
         "下一行是不是地址或登記號碼、是不是 key、是不是別的欄位的值（方法一的結果）", size=11, color=INK)
    eq(s, r"\hat{\ell}=\arg\max_{\ell}\ f\left(\phi(\ell)\right)", 6.45, 2.95, fs=17)
    ntr = "、".join(f"{k} {v[0]}" for k, v in tr.items()) if tr else "—"
    text(s, 9.0, 2.9, 3.75, 1.3, bullets([
        "標籤：與 GT 店名最像的一行（相似度 ≥ 80）",
        f"訓練：{ntr} 份（排除評測文件與 FATURA 測試版型；三個資料集總權重相同）"], size=10.5), space=2)
    rows = [["資料集（評測份數）", "現在的 schema", "行排序器", "＋ 跨兩行就合併", "上限（有一行 / 兩行 ≥ 80 相似）"]]
    for ds, name in (("SROIE", "SROIE"), ("WildReceipt", "WildReceipt"), ("FATURA", "FATURA（測試版型沒看過）")):
        e = ev.get(ds)
        if e:
            rows.append([f"{name}（{e['n']:,}）", pc(e["schema"]), f"{{{{{pc(e['model'])}}}}}", pc(e["model+join"]), pc(e["oracle_line"])])
    table(s, rows, 0.55, 4.35, 12.2, col_w=[3.4, 1.9, 1.9, 2.1, 2.9], size=11, row_h=0.42, align=["l", "c", "c", "c", "c"])
    j = {ds: (ev[ds]["model+join"] - ev[ds]["model"]) * 100 for ds in ("SROIE", "WildReceipt") if ds in ev}
    gain = "、".join(f"{DS_ZH[ds]} {(SEL[ds]['acc_B'] - SEL[ds]['acc_A']) * 100:+.1f} pp（{_pm(SEL[ds])}，p = {_p(SEL[ds]['p'])}）"
                     for ds in ("SROIE", "WildReceipt", "FATURA") if ds in SEL)
    text(s, 0.55, 6.15, 12.2, 0.8, bullets([
        ("「店名跨兩行就合併」：" + "、".join(f"{DS_ZH[d]} {v:+.1f}" for d, v in j.items()) + " → 不用；到上限的差距主要是 OCR（選對了行，但有一兩個字讀錯）") if j else "—",
        "接進固定欄位（在方法二之上，成對）：" + gain], size=11), space=2)

    # ---------------------------------------------------------------- 8 沒有效 / 拿掉的做法
    s = S("沒有效 / 拿掉的做法（如實記錄）", "20", tag="原創",
          notes="這頁如實列出沒有效或拿掉的做法。補框（det_complete.py）：低門檻偵測（thresh 0.2、box 0.3、unclip 2.0）或放大 2 倍再偵測，只留與原本的框不重疊的新框，"
                "再用辨識信心 ≥ 0.6 過濾。WildReceipt 100 份，漏框只少了一點，留下的新框裡有假框；增值税发票留下的新框全是底紋造成的假框，沒有補回任何 GT 框。"
                "偵測召回本來就 95–99%，不是瓶頸，所以不啟用；增值税发票漏掉的 key 也不影響配對，OCR 模式下 key 仍找到 99.7%，因為 key 和值常在同一個偵測框裡。"
                "算術一致性的起因是網頁實測：一張收據的稅「.74」變成 74；原本以為是 kv_link 去分隔符號時把開頭的點去掉（已修），但這張其實是 OCR 本身就把「.74」讀成「74」。"
                "於是加兩條規則：A 補小數點——小計 ＋ 稅 ≠ 總計時，稅 ÷ 100 能讓等式成立就補小數點；B 還原——配對改的金額破壞了原本成立的等式就還原。"
                "B 在 FATURA 測試集 10 錯 0 對（McNemar p = 0.002）：FATURA 有折扣，小計 ＋ 稅本來就不等於總計，還原把對的值改回錯的（小計 6 個、總計 4 個）。"
                "所以拿掉 B，只留 A；這是看了測試集結果後的修改，在此如實記錄；拿掉後 FATURA 回到已經評過的設定（與只加店名排序器時完全相同）。A 單獨的效果很小。")
    text(s, 0.55, 1.3, 6.0, 0.36, "低門檻補框（det_complete.py）：{{不啟用}}", size=13, bold=True, color=NAVY)
    text(s, 0.55, 1.7, 6.0, 0.6, "低門檻偵測（thresh 0.2 / box 0.3 / unclip 2.0），只留與原本框不重疊的新框，再用辨識信心 ≥ 0.6 過濾",
         size=10.5, color=SLATE)
    rows = [["資料集", "漏框\n原本 → 補框", "留下的\n新框", "其中\n假框", "補回的\nGT 框"]]
    for ds in ("WildReceipt", "VAT"):
        d = DC.get(ds)
        if d:
            g = d["gt"]
            rows.append([f"{DS_ZH[ds]}（{d['docs']} 份、{g:,} 框）", f"{pc((g - d['det0']) / g, 2)} → {pc((g - d['det_low']) / g, 2)}",
                         str(d["kept_low"]), f"{{{{{d['kept_low_fp']}}}}}" if d["kept_low_fp"] == d["kept_low"] else str(d["kept_low_fp"]),
                         f"{d['gain_low_kept']}（原本漏 {g - d['det0']}）"])
    tb = table(s, rows, 0.55, 2.3, 6.0, col_w=[2.0, 1.35, 0.8, 0.75, 1.1], size=10.5, row_h=0.5, align=["l", "c", "c", "c", "c"])
    tb.table.rows[0].height = Inches(0.6)
    up = "；".join(f"{DS_ZH[ds]} 留下 {DC[ds]['kept_up']}、假框 {DC[ds]['kept_up_fp']}、補回 {DC[ds]['gain_up_kept']}" for ds in ("WildReceipt", "VAT") if ds in DC)
    text(s, 0.55, 4.05, 6.0, 2.9, bullets([
        "放大 2 倍再偵測：" + up,
        "偵測召回本來就 95–99%，{{不是瓶頸}}；收據只補回少數漏框，增值税发票只抓到底紋",
        f"增值税发票漏的 key 不影響配對：OCR 模式 key 仍找到 {pc(KV_VAT_KEY_FOUND)}（key 和值常在同一個框）"], size=11), space=3)
    text(s, 6.85, 1.3, 5.9, 0.36, "算術一致性（小計 ＋ 稅 ＝ 總計）", size=13, bold=True, color=NAVY)
    text(s, 6.85, 1.7, 5.9, 1.4, bullets([
        "起因：網頁實測一張收據的稅「.74」→ 欄位變成 74（OCR 本身就讀成「74」）",
        "規則 A 補小數點：等式不成立時，稅 ÷ 100 能讓等式成立 → 補小數點",
        "規則 B 還原：配對改的金額破壞了原本成立的等式 → 還原"], size=10.5), space=2)

    def cell(d, ds):
        r = d.get(ds)
        if not r:
            return "—"
        t = _pm(r) + ("" if r.get("A_only", 0) + r.get("B_only", 0) == 0 else f"（p = {_p(r.get('p'))}）")
        return f"{{{{{t}}}}}" if r.get("A_only", 0) > r.get("B_only", 0) else t
    rows = [["規則", "SROIE", "WildReceipt", "FATURA（測試）"],
            ["A ＋ B", cell(AR, "SROIE"), cell(AR, "WildReceipt"), cell(AR, "FATURA")],
            ["只留 A（最終）", cell(AD, "SROIE"), cell(AD, "WildReceipt"), cell(AD, "FATURA")]]
    table(s, rows, 6.85, 3.2, 5.9, col_w=[1.4, 1.35, 1.55, 1.6], size=10.5, row_h=0.45, align=["l", "c", "c", "c"])
    fb = (AR.get("FATURA") or {}).get("by_slot(壞,好)") or {}
    bad = "、".join(f"{SLOT_ZH.get(k, k)} {v[0]}" for k, v in fb.items() if v[0])
    text(s, 6.85, 4.65, 5.9, 2.3, bullets([
        f"FATURA 有折扣 → 小計 ＋ 稅 本來就不等於總計 → 規則 B 把對的值改回錯的（{bad}）",
        "{{拿掉規則 B}}，只留補小數點；這是看了測試集結果後的修改 → 如實記錄",
        "拿掉後 FATURA 回到已評過的設定（與只加店名排序器時完全相同）"], size=11), space=3)

    # ---------------------------------------------------------------- 9 合計與結論
    s = S("Phase 19 合計：零 VLM 的固定欄位（E4；原本 → 現在）", "20", tag="原創",
          notes="合計是 Phase 19 最終設定（方法一的配對 ＋ 方法二的信心仲裁 ＋ 方法三的店名排序器 ＋ 補小數點）與原本（KV off）的成對比較，全部是零 VLM 的 E4。"
                "SROIE、WildReceipt、FATURA 讀 compare_E4_KVoff_vs_E4_KVconf_SELLER_DEC.json；CORD 與增值税发票不受算術規則影響（加兩條算術規則時 0 個項目改變），"
                "讀 compare_E4_KVoff_vs_E4_KVconf_SELLER.json。FATURA 是唯一乾淨的測試集（10 個沒看過的版型，規則定案後才評），McNemar 的精確 p 值小到浮點數下溢；"
                "文件層級的 95% CI 很窄，版型層級（只有 10 個叢集）的重抽較寬，是比較保守的區間。其他都是開發集。"
                "師大固定欄位 160 個值 137 對，不變，因為台灣單據只補空的、不補金額。"
                "教訓：先拆錯誤再決定改哪一段（沒讀到只有 0–4%，所以改 OCR 或補框都不會有大收穫）；版面關係（對齊、同一欄、區塊）是跨格式泛化的關鍵，"
                "文字詞庫只負責辨認是哪一種 key；規則要在沒看過的資料上驗證，每一步成對檢定，台灣單據每一步都回歸。"
                "剩下的錯主要是地址（SROIE 48%、WildReceipt 23%）、店名的 OCR 錯字，以及 FATURA 合成的 GSTIN（只有 2 位數字，真的約 6 位），後者刻意不針對測試集調。")
    rows = [["資料集", "角色", "固定欄位正確率", "變好 / 變壞", "McNemar p", "差的 95% CI（pp）"]]
    for ds, role in (("FATURA", "{{測試}}（規則定案後才評）"), ("VAT", "開發"), ("SROIE", "開發"), ("WildReceipt", "開發（配對看著它調）"), ("CORD", "開發")):
        r = DEC.get(ds) or ALL.get(ds)
        if not r:
            continue
        ci = r.get("ci95") or {}
        cis = f"文件 {_ci(ci.get('doc'))}；版型 {_ci(ci.get('template'))}" if ci.get("template") else _ci(ci.get("doc"))
        rows.append([DS_ZH[ds], role, f"{pc(r['acc_A'], 2)} → {{{{{pc(r['acc_B'], 2)}}}}}", _pm(r), _p(r.get("p")), cis])
    rows.append(["師大（固定欄位 160 個值）", "開發（回歸）", "137 → 137（不變）", "—", "—", "—"])
    table(s, rows, 0.55, 1.3, 12.2, col_w=[2.3, 2.5, 2.3, 1.5, 1.4, 2.2], size=10.5, row_h=0.42, align=["l", "l", "c", "c", "c", "c"])
    text(s, 0.55, 4.45, 12.2, 2.5, bullets([
        "先拆錯誤，再決定改哪一段：「沒讀到」只有 0–4% → 改 OCR、補框都不會有大收穫；進步幾乎全部來自{{配對與指派}}（沒讀到的比例沒變）",
        "版面關係（對齊、同一欄、區塊）是跨格式泛化的關鍵；文字詞庫只負責「這是哪一種 key」",
        "規則要在{{沒看過的資料}}上驗證（WildReceipt train、CORD dev、FATURA 測試版型）；每一步成對檢定；台灣單據每一步都回歸（師大 137 / 160 不變）",
        "剩下的錯：地址（SROIE 48%、WildReceipt 23%）、店名的 OCR 錯字、FATURA 合成的 GSTIN（只有 2 位數字，刻意不針對測試集調）",
        "限制：乾淨的測試只有 FATURA（合成資料）；配對的保留驗證只有 GT 框模式；LiLT 這一階段沒有做"], size=11.5), space=4)
