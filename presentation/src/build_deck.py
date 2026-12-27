"""Build the full experiment deck (python-pptx). Run: python build_deck.py（DECK_OUT=<路徑> 可另存，例如原檔在 PowerPoint 開著時）"""
import os
import sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from deck_lib import *          # noqa: F401,F403
from refs import REFS
import build_phase10_12 as P1012
import build_phase14 as B14
import build_phase15 as B15
import build_phase17 as B17
import build_phase18_19 as B1819
import build_phase20 as B20
import build_phase21 as B21
import build_phase22 as B22
import build_phase23 as B23
import build_phase30r as B30R
import build_phase32 as B32
import build_phase33 as B33

PROJ = ROOT.parent
RES = PROJ / "phase5_results"
P8 = PROJ / "phase8_results"
IMG = PROJ / "images"
OUTFILE = Path(os.environ["DECK_OUT"]) if os.environ.get("DECK_OUT") else ROOT / "OCR_零VLM決策模型_完整實驗簡報.pptx"   # 原檔在 PowerPoint 開著時可另存


class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(SW), Inches(SH)
        self.blank = self.prs.slide_layouts[6]
        self.n = 0
        self.ref_use = defaultdict(list)
        self.sections = []

    def _base(self, dark=False):
        s = self.prs.slides.add_slide(self.blank)
        self.n += 1
        bg = s.background.fill; bg.solid(); bg.fore_color.rgb = rgb(NAVY if dark else WHITE)
        return s

    def _pageno(self, s, dark=False):
        text(s, 12.15, 7.02, 0.65, 0.32, str(self.n), size=10, color="A0AEC0" if dark else MUTED, align="r")

    def slide(self, title, sec, tag=None, refs=(), notes=None, sub=None, own=None):
        s = self._base()
        r = rect(s, 0.55, 0.43, 0.5, 0.5, fill=SEAL, radius=0.14)
        shape_text(r, str(sec), size=15 if len(str(sec)) < 3 else 11, color=WHITE, bold=True)
        text(s, 1.2, 0.36, 10.2, 0.66, title, size=24, bold=True, color=NAVY, anchor="m")
        if sub:
            text(s, 1.2, 0.98, 10.6, 0.36, sub, size=13, color=SLATE)
        if tag:
            fill, col = {"原創": (PALE_RED, SEAL), "引用": (PALE_BLUE, BLUE)}.get(tag, (LIGHT, NAVY))
            p = rect(s, 11.55, 0.47, 1.25, 0.4, fill=fill, radius=0.5)
            shape_text(p, tag, size=11, color=col, bold=True)
        parts = []
        if own:
            parts.append(own)
        for k in refs:
            self.ref_use[k].append(self.n)
            parts.append(f"{REFS[k][0]} [{k}]")
        if parts:
            text(s, 0.55, 7.02, 11.5, 0.32, "出處：" + "；".join(parts), size=9, color=MUTED)
        self._pageno(s)
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        return s

    def section(self, no, title, subtitle, items):
        s = self._base(dark=True)
        self.sections.append((no, title, self.n))
        r = rect(s, 0.9, 2.2, 1.3, 1.3, fill=SEAL, radius=0.16)
        shape_text(r, str(no), size=40 if len(str(no)) < 3 else 26, color=WHITE, bold=True)
        text(s, 2.55, 2.05, 10.0, 0.9, title, size=36, bold=True, color=WHITE)
        text(s, 2.55, 2.95, 10.0, 0.6, subtitle, size=16, color="CBD5E0")
        text(s, 2.55, 3.95, 9.8, 2.8, bullets(items, size=15), color="E2E8F0", space=8)
        self._pageno(s, dark=True)
        return s


D = Deck()
S = D.slide

# =====================================================================================  0. 封面與摘要
def part0():
    s = D._base(dark=True)
    r = rect(s, 0.9, 1.25, 0.75, 0.75, fill=SEAL, radius=0.16); shape_text(r, "印", size=22, color=WHITE, bold=True)
    text(s, 0.9, 2.2, 11.6, 1.6, ["AxiomOCR：零 VLM 的台灣單據 OCR", "PaddleOCR × 約束求解 × 領域知識（E1–E6）"],
         size=38, bold=True, color=WHITE, line=1.05, space=4)
    text(s, 0.9, 3.95, 11.4, 0.9, "完整實驗報告（Phase 1–33）：目標、方法、架構、每一步的取捨與理由、預期與實際結果、統計檢定；"
         "外部文件解析模型評估、零 VLM 領域知識層、部署、跨格式 key → value 配對、沒看過的國內外單據驗收", size=16, color="CBD5E0")
    for i, (big, small) in enumerate([("140 頁 / 3,340 欄位", "合成台灣 PO 基準集（紅章、格線、手寫、退化）"),
                                       ("師大 10 張 / 182 欄位", "真實核銷單據：手寫發票、收銀機、電子發票、收據、郵局證明單"),
                                       ("2026-11-19 → 12-27", "Colab → 本機 GPU → 網頁 → 知識層 → 部署包 → 跨格式配對 → 台灣單據 → 國內外驗收")]):
        x = 0.9 + i * 3.95
        b = rect(s, x, 5.15, 3.7, 1.25, fill="2A3756", radius=0.08)
        text(s, x + 0.2, 5.27, 3.3, 0.5, big, size=17, bold=True, color=WHITE)
        text(s, x + 0.2, 5.75, 3.3, 0.6, small, size=11.5, color="CBD5E0")
    D._pageno(s, dark=True)

    s = S(B33.onepage_title(), "0", tag="原創",
          notes="研究問題：在完全不使用 VLM 的前提下，PaddleOCR + 決策模型是否比純 PaddleOCR 更準、而且人工介入更少？"
                "合成基準集上答案是肯定的，但增益的主要來源不是決策模型本身，而是 Phase 5 重新設計的「緊貼 ROI 多軌 OCR + 限定字元集 CTC + 領域約束求解」；"
                "決策模型負責最後 0.4 個百分點。真實的師大 10 張核銷單據（Phase 11–12）：零 VLM、零 LLM 的「E4 + 領域知識層」達到 95.6%，"
                "主要靠台灣發票本身的冗餘資訊（統編對營業登記、大寫 = 總計、稅 5%、期別對日期）；Phase 15 加第二辨識模型後 96.2%；"
                "Phase 17 手寫日期偵測補框（只補新框 ＋ 日期文法 ＋ 期別）後 97.8%。Phase 17 也用 6 個資料集 3,137 份做成對比較："
                "決策模型排在知識層之後（有證據不問、有把握才換）就不會傷害，國外收據上顯著加分。"
                "用 OCRia-1 當第二讀者的 E6 是 96.7%，加知識層 98.4%（之後各階段都維持 98.4%）。"
                "Phase 19–20 處理不同格式的單據（國外發票、收據、台灣車票與乘車證明）：零 VLM 的通用 key → value 配對、配對到固定欄位的信心仲裁、"
                "店名 / 地址行排序器（店名預設用 LiLT），FATURA 的 10 個測試版型固定欄位 83.6% → 97.5%；台灣 15 張的配對 22.9% → 75.0% 是開發集的數字。"
                "合成的數字來自同一份 140 頁基準集；師大與台灣 15 張的數字是開發集（規則是看著它們設計的）。"
                "Phase 21 用沒看過的台灣單據（Wikimedia Commons 40 張，抽樣規則事先寫好、GT 由子代理看圖轉錄）當測試集：Phase 20 版與 Phase 21 版先凍結，各跑一次。"
                "Phase 22（使用者回報簡報的 9 成以上與體感差很多）：計分稽核發現大數字來自合成資料與開發集、師大的主分數只問值有沒有出現在輸出、配對只算召回；"
                "所以這一頁改成先放沒看過的單據的嚴格數字（召回、整份全對），合成的 99.70% 放最後並標明欄位位置已知。")
    stats = B33.onepage_stats()
    for i, (big, lab, cmp_) in enumerate(stats):
        x = 0.55 + i * 3.08
        rect(s, x, 1.3, 2.88, 1.78, fill=LIGHT, radius=0.06)
        text(s, x + 0.15, 1.36, 2.6, 0.72, big, size=32 if len(big) <= 7 else 22, bold=True, color=SEAL if i in (0, 1) else (NAVY if i == 2 else SLATE))
        text(s, x + 0.15, 2.08, 2.6, 0.42, lab, size=12, bold=True, color=INK)
        text(s, x + 0.15, 2.5, 2.6, 0.5, cmp_, size=10, color=SLATE)
    text(s, 0.55, 3.2, 12.2, 3.75, bullets([
        "**結論 1（合成）**：零 VLM 的 PaddleOCR + 決策模型（E5）顯著優於純 PaddleOCR：92.78% → 99.70%；主要增益來自多軌 OCR + 限定字元集 CTC + 約束求解（E4 99.31%）",
        "**結論 2（真實單據，Phase 12）**：不用 VLM、也不用 LLM，「E4 + 領域知識層」在師大 10 張達到 95.6%（Phase 10 版本 70.3%）；"
        "知識層只在既有 OCR 候選中選、或由統編登記 / 大寫 = 總計 / 稅 5% / 日期文法推導，不生成新字。",
        "**結論 3（Phase 11）**：OCRia-1 當第二讀者的 E6 是 96.7%（加知識層 98.4%）；代價是 10 GB VRAM、VLM 會自己補字",
        "**結論 4（Phase 17）**：決策模型只能在 OCR 候選中挑選，而且要排在知識層之後（有證據的值不問）：" + _p17_claim(),
        "**結論 5（Phase 14）**：GPU 版 PaddleOCR → 零 VLM 每頁 1.2–4.5 s；E6 每頁 13–39 s（原約 178 s）、98.4% 不變；"
        "核銷固定欄位（值對且放對欄位）零 VLM 84.4%、E6 86.9%",
        "**結論 6（Phase 15）**：排序器（國外 72.3% → 81.7%）、版型記憶（FATURA 97.4%）、第二辨識模型、環狀章展開 ＋ 街道表"
        "（章上地址 0% → 78%）；固定欄位零 VLM 85.6%、E6 87.5%",
        "**結論 7（Phase 19–20）**：不同格式的單據用零 VLM 的「通用 key → value 配對 ＋ 店名 / 地址排序器（LiLT）」："
        "FATURA 測試集固定欄位 83.6% → 97.5%；台灣 15 張配對 22.9% → 75.0%（開發集）",
        B21.onepage_bullet(),
        B22.onepage_bullet(),
        B23.onepage_bullet(),
        B30R.onepage_bullet(),
        B32.onepage_bullet(),
        B33.onepage_bullet(),
        "**限制**：師大、台灣 15 張、使用者 GT 24 份是開發集（數字高估新格式）；沒看過的測試集都不大；剩下的錯主要是手寫、印章字形、印了 key 卻沒配到的值。",
    ], size=9.5), space=1.5)


def part0b():
    s = S("實驗時間線：每一步的結果決定下一步", "0", tag="原創",
          notes="這張是整份簡報的地圖，由左到右依時間：Phase 1–4（Colab，Gemini 協助設計）→ 診斷 → Phase 5–5b（本機重做，合成基準集）→ "
                "Phase 7–12（網頁與真實單據、外部模型、零 VLM 知識層）→ Phase 13–15（公開資料集、GPU 加速與核銷固定欄位、學習式欄位角色與環狀章）→ "
                "Phase 16–17（部署包、E5 在 GPU 模式、6 個資料集 3,137 份的成對比較、知識層優先的決策模型、手寫日期補框）→ "
                "Phase 18（部署包 v2：可攜執行環境、純 cmd、區網、模型輪流使用、OpenVINO / NPU；沒有 NVIDIA 時預設 OpenVINO CPU）→ "
                "Phase 19（不同格式的單據：通用 key → value 配對、配對 → 固定欄位的信心仲裁、店名行排序器，零 VLM；FATURA 測試集 83.6% → 97.3%）→ "
                "Phase 20（台灣發票收據 15 張：key → value 配對 22.9% → 75.0%（開發集）；地址行排序器、key 分類器、以金額為錨點的明細、"
                "LiLT 店名行；營養標示論文的行聚類只在車票的閱讀順序保留）→ "
                "Phase 21（沒看過的台灣單據 40 張當測試集，Phase 20 版與 Phase 21 版凍結後各跑一次；key 讀錯的容錯、低解析度自動放大、勾選框、部署量測；"
                "測試集配對 37.6% → 37.9%（沒有效果），開發集 79.2% 沒有轉移 → 下一步是新格式的 key → value 配對；"
                "專案命名 AxiomOCR，程式碼與 E1–E6 模型發佈到 GitHub / Hugging Face）。"
                "每一格寫的是該階段最關鍵的結果，以及它導致的下一步決策。")
    steps = [("Phase 1", "Cell 1–5", "管線建立\n合成發票 1 頁", "兩者完全相同\n→ 太簡單"),
             ("Phase 2", "Cell 6–7", "FUNSD 50 頁\nYes/No 門檻\n掃描", "EM +0.5 pp\n但 NED 每個 τ\n都下降"),
             ("Phase 3", "Cell 8", "校準診斷\nECE / AUROC", "AUROC 0.45\n→ 放棄\nP(Yes) 門檻"),
             ("Phase 4", "Cell 9–12", "零 VLM 多軌\n分歧仲裁", "CER 變差\n紅章漏框\nTop-2 沒觸發"),
             ("診斷", "F1–F9", "原始碼驗證\n找出 9 個缺陷", "決定在目標領域\n重新設計"),
             ("Phase 5", "E1–E4", "140 頁台灣 PO\n多軌 + 約束求解", "92.78%\n→ 99.31%\n人工 10.07\n→ 0.20"),
             ("Phase 5b", "E5 + 大樣本", "本機 GPU\n真正的決策模型", "99.70%\n人工 0.04\n挑選 99.14%"),
             ("Phase 7–8", "網頁＋發票", "自動版面分析\n上傳辨識網頁", "3INVOICE\n0/10 → 9/10"),
             ("Phase 10", "核銷 PDF", "簡體字\n欄位省略 13 項", "9 張單據主要\n欄位都抓到"),
             ("Phase 11", "外部＋E6", "3 個外部模型\n雙讀者融合", "師大 10 張\n70.3% → 96.7%"),
             ("Phase 12", "知識層", "統編登記\n算術、日期文法", "零 VLM / LLM\n95.6%"),
             ("Phase 13–14", "GPU 加速", "公開資料集\n核銷固定欄位\n電子發票 QR", "零 VLM\n1.2–4.5 s\nE6 13–39 s\n固定 84.4%"),
             ("Phase 15", "學習＋環狀章", "欄位角色排序\n版型記憶\n環狀章＋街道表", "國外 81.7%\n182 欄 96.2%\n固定 85.6%"),
             ("Phase 16–17", "部署＋E5", "部署包\nE5 GPU 模式\n6 資料集 3,137 份", "E5 ≥ E4K\n手寫日期補框\n182 欄 97.8%"),
             ("Phase 18", "部署 v2", "可攜環境\n純 cmd、區網\nOpenVINO / NPU", "Open-\nVINO\n97.8%\n13.8 s / 份\nNPU 94.0%"),
             ("Phase 19", "KV 配對", "key → value\n配對\n店名排序器", "FATURA 測試\n83.6% →\n97.3%\n零 VLM"),
             ("Phase 20", "台灣＋實驗", "台灣 15 張\n地址 / key\n明細、LiLT", "台灣配對\n22.9% →\n75.0%\n零 VLM"),
             ("Phase 21", "測試集", "Commons 40 張\nkey 讀錯\n放大、勾選", B21.timeline_result()),
             ("Phase 22", "未知單據", "計分稽核\n決策模型重評\n第二批測試", B22.timeline_result()),
             ("Phase 23", "零 VLM KV", "行重組\n一圖多張\n車票判型", B23.timeline_result()),
             ("Phase 30R", "復現 30", "LiLT ＋\nGeoLayoutLM\n集成、VLM", B30R.timeline_result()),
             ("Phase 32", "全部資料", "3.8.0\n部署 D4\nOCR 段落\n訓練", B32.timeline_result()),
             ("Phase 33", "驗收", f"沒看過的\n單據、嚴格\n不用 VLM\n{'三' if B33.V3 else '兩'}輪驗收", B33.timeline_result())]
    step, bw = 0.532, 0.496                               # 23 格：0.55 + 22 × 0.532 + 0.496 = 12.75
    for i, (ph, cells, what, res) in enumerate(steps):
        x = 0.55 + i * step
        hot = ph.startswith(("Phase 5", "Phase 7", "Phase 11", "Phase 12", "Phase 15", "Phase 16", "Phase 19", "Phase 20", "Phase 21", "Phase 22", "Phase 23", "Phase 30", "Phase 32", "Phase 33"))
        c = SEAL if hot else (SLATE if ph == "診斷" else NAVY)
        b = rect(s, x, 1.5, bw, 0.75, fill=c, radius=0.1)
        shape_text(b, f"{ph}\n{cells}", size=7.5, color=WHITE, bold=True)
        text(s, x - 0.03, 2.4, bw + 0.06, 1.0, what, size=7.5, color=INK, align="c")
        rect(s, x, 3.45, bw, 1.15, fill=LIGHT, radius=0.08)
        text(s, x + 0.02, 3.5, bw - 0.04, 1.05, res, size=7.5, color=SEAL if hot else SLATE, align="c", anchor="m")
        if i < len(steps) - 1:
            a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + bw + 0.004), Inches(1.75), Inches(step - bw - 0.008), Inches(0.25))
            a.fill.solid(); a.fill.fore_color.rgb = rgb("A0AEC0"); a.line.fill.background()
    text(s, 0.55, 4.72, 12.2, 2.25, bullets([
        "Phase 1–4 在 Google Colab（T4）執行，程式由 Gemini 協助撰寫；數字取自 OCR.ipynb 的輸出與 images/ 的兩張圖。",
        "Phase 5 / 5b 在本機重做：E1–E4 在 CPU 上執行（140 頁），E5 在 RTX 5060 Ti 上執行；結果在 phase5_results/。",
        "Phase 7–10：上傳辨識網頁（webapp/）與真實文件（3INVOICE、核銷範例 PDF）的失敗分析；結果在 phase8_results/、phase10_results/。",
        "Phase 11–12：外部文件解析模型評估、E6 雙讀者融合、零 VLM 領域知識層；師大 10 張單據；結果在 phase11_results/、phase12_results/。",
        "Phase 13–14：公開資料集實測、GPU 加速（零 VLM 每頁 1.2–4.5 s、E6 13–39 s）、核銷固定欄位、電子發票 QR Code；結果在 phase14_results/。",
        "Phase 15：13 篇新文獻、學到的欄位角色排序器（國外 72.3% → 81.7%）、版型記憶、第二辨識模型、環狀章展開 ＋ 街道表；結果在 phase15_results/。",
        "Phase 16–17：部署包（output/）、E5 在 GPU 模式、6 個資料集 3,137 份的成對比較、知識層優先的決策模型、手寫日期補框；結果在 phase17_results/。",
        "Phase 18：部署包 v2（可攜 Python、純 cmd、區網、模型輪流使用、OpenVINO / NPU）；結果在 phase18_results/。",
        "Phase 19：通用 key → value 配對、配對 → 固定欄位的信心仲裁、店名行排序器（零 VLM）；結果在 phase19_results/。",
        "Phase 20：台灣發票收據 15 張、地址行排序器、key 分類器、以金額為錨點的明細、LiLT 店名行、營養標示論文的行聚類；結果在 phase20_results/。",
        "Phase 21：沒看過的台灣測試集（Commons 40 張，兩版凍結各跑一次）、key 讀錯的容錯、低解析度放大、勾選框、部署量測、AxiomOCR 發佈；結果在 phase21_results/。",
        "Phase 22：環境檢驗報告逐階段追查、計分稽核（嚴格重算）、熱力圖、決策模型重評、根因修正 ＋ 學習的連結器、第二批測試集；結果在 phase22_results/。",
        "Phase 23 / 30R / 32：零 VLM 行重組；復現 Phase 30（LiLT ＋ GeoLayoutLM）；全部資料集的 OCR 段落訓練與部署（phase23 / 30r / 32_results/）。Phase 33：三輪驗收（phase33_results/）。",
    ], size=9), space=0.5)

    s = S("目錄", "0")
    D._toc_slide = s     # filled after all sections exist


# =====================================================================================  1. 背景與目標
def part1():
    D.section("1", "背景與目標", "要解決什麼問題、怎樣才算成功",
              ["台灣廠商 PO 單的四個難點", "研究目標與可驗證的成功標準", "參考研究：Nace.AI Drex「讀取—查核—修正」", "決策模型的選型與原理"])

    s = S("問題：台灣採購單為什麼讓 OCR 出錯", "1", tag="原創",
          notes="右邊是 Phase 5 基準集的一張壓力頁（po_131），紅框 = 被章蓋到的欄位，藍框 = 手寫欄位。"
                "這四類困難都是台灣 PO 的日常：公司大小章、審核章常常直接蓋在數量或金額上；表格框線緊貼數字；"
                "廠商手寫補數量；文件經過傳真或手機翻拍後模糊。好消息是 PO 單有強烈的內部結構："
                "數量 × 單價 = 金額、金額加總 = 小計、稅額 = 小計 × 5%、統一編號有檢核碼——這些約束後來成為 Phase 5 最大的增益來源。")
    text(s, 0.55, 1.35, 6.6, 5.5, [
        {"t": "① 紅色印章蓋在數字上", "size": 16, "bold": True, "color": NAVY, "space": 2},
        {"t": "公司章、審核章與黑字重疊：偵測框漏抓、數字被當成章上的字。純 OCR 在蓋章欄位只有 62.0%。", "size": 13, "space": 10},
        {"t": "② 表格框線緊貼數字", "size": 16, "bold": True, "color": NAVY, "space": 2},
        {"t": "直線被讀成 1、I、|，或把數字的首尾切掉。", "size": 13, "space": 10},
        {"t": "③ 手寫數量與金額", "size": 16, "bold": True, "color": NAVY, "space": 2},
        {"t": "原子筆數字（本研究用 MNIST 真人手寫）與印刷體混排。純 OCR 手寫欄位 89.7%。", "size": 13, "space": 10},
        {"t": "④ 掃描 / 傳真退化", "size": 16, "bold": True, "color": NAVY, "space": 2},
        {"t": "旋轉、降解析度、模糊、雜訊、JPEG 壓縮。", "size": 13, "space": 10},
        {"t": "可利用的結構：數量 × 單價 = 金額、Σ 金額 = 小計、稅 = 5%、統一編號檢核碼、料號主檔", "size": 13.5, "bold": True, "color": SEAL},
    ], line=1.1)
    picture(s, FIGS / "S2_page_stress.png", 7.35, 1.25, 5.45, 5.65)

    s = S("研究目標與可驗證的成功標準", "1", tag="原創",
          notes="把「準確率逼近 100%、人工介入逼近 0」轉成可以量測、可以被否證的定義。"
                "關鍵是第四列：人工介入不是看信心分數主觀決定，而是用選擇性預測（selective prediction）：先保證被自動接受的欄位錯誤率 ≤ α，"
                "再看有多少欄位必須送人工。這樣不同系統之間才能公平比較。")
    table(s, [["目標", "可驗證的定義", "量測方式（本研究）"],
              ["零 VLM", "不使用任何會生成文字的視覺語言模型；決策模型只在給定選項之間輸出機率", "決策模型只讀選項標籤 token 的 logits，不生成文字"],
              ["優於純 PaddleOCR", "同一個 PaddleOCR 模型、同一批欄位：準確率提高，且差異在統計上顯著", "McNemar 配對檢定 p < 0.05，且以頁為單位 bootstrap 的 95% CI 下限 > 0"],
              ["準確率逼近 100%", "欄位完全比對（正規化後）正確的比例；整頁所有欄位都對的比例（STP）", "Acc、STP；依情境分組：乾淨 / 蓋章 / 手寫 / 壓力頁"],
              ["人工介入逼近 0", "在「自動接受的欄位錯誤率 ≤ α」有 95% 信心保證下，每頁仍需人工確認的欄位數", "SGR（Clopper–Pearson 上界）在偶數頁定門檻，只在奇數頁回報"]],
          0.55, 1.4, 12.2, col_w=[2.2, 5.3, 4.7], size=12.5, row_h=0.62)
    text(s, 0.55, 5.0, 12.2, 1.8, bullets([
        "研究問題：在完全不使用 VLM 的前提下，PaddleOCR + 決策模型能否比純 PaddleOCR 更準確，並且減少人工介入？",
        "目標場景：廠商線上 / 手寫 PO 單與發票（繁體中文標籤、紅章、緊貼格線、手寫數量）。",
        "部署限制：希望能在一般廠商電腦（CPU）執行；GPU 只當加速選項。",
    ], size=13.5), space=5)

    s = S("參考研究：Nace.AI Drex「讀取—查核—修正」", "1", tag="引用", refs=(1,),
          notes="這是整個實驗的出發點（使用者第一個問題就是分析這篇）。Drex 是 Nace.AI 的決策模型：不生成文字，只對型別化的問題回傳每個選項的機率。"
                "NDI 先把文件讀成版面感知 Markdown，Drex 拿頁面影像逐塊核對，存疑的部分才交給 agentic 修正管線重寫；"
                "若修正結果為空或明顯變短，就保留原讀取（防呆回退）。本研究借用了「三階段」與「防呆回退」，"
                "但使用者要求零 VLM，所以不能用生成式修正器——這是本研究和 Drex 最大的差異。"
                "注意：表格是廠商自己跑的、競品是 9 月的數字、內部金融資料集不公開；加入 Drex 後在內部金融表格反而從 97.5 降到 95.5。")
    table(s, [["解析器", "Parse\nIndex", "OmniDoc-\nBench", "MDP-\nBench", "RealDoc-\nBench", "內部\n金融", "每千頁\n成本"],
              ["**NDI + Drex**", "**0.834**", "**95.7**", "**91.9**", "0.857", "95.5", "$7.00"],
              ["NDI（只有解析）", "0.820", "92.6", "85.9", "0.868", "97.5", "$7.00"],
              ["LlamaParse Agentic", "0.820", "—", "—", "—", "97.0", "$13.80"],
              ["GPT-6 Astra (low)", "0.813", "—", "—", "0.917", "—", "$70.57"],
              ["Mistral OCR 4", "0.796", "—", "—", "—", "97.5", "$4.00"]],
          0.55, 1.4, 7.6, col_w=[1.9, 1.0, 1.15, 0.95, 1.05, 0.75, 0.8], size=11, row_h=0.42)
    text(s, 0.55, 4.15, 7.6, 2.7, bullets([
        "修正時間（中位數）：ParseBench 15.6 → 9.8 秒（−37%），RealDocBench 20.2 → 12.5 秒（−38%），MDPBench 26.7 → 19.1 秒（−28%）。",
        "決策模型每題約 50 ms、每百萬題約 US$2（部落格自述）。",
        "防呆回退：修正結果為空或明顯變短 → 保留原讀取。",
        "注意：廠商自測；內部金融表格加入 Drex 後反而 97.5 → 95.5（過度修正）。",
    ], size=12.5), space=4)
    rect(s, 8.45, 1.4, 4.35, 5.45, fill=LIGHT, radius=0.04)
    text(s, 8.65, 1.5, 4.0, 5.3, [
        {"t": "本研究借用了什麼", "size": 15, "bold": True, "color": NAVY},
        {"t": "讀取 → 查核 → 修正 三階段", "b": 0, "size": 13},
        {"t": "只處理存疑的區塊（省運算）", "b": 0, "size": 13},
        {"t": "防呆回退（Cell 4 的 0.5 倍長度規則）", "b": 0, "size": 13, "space": 12},
        {"t": "本研究改了什麼", "size": 15, "bold": True, "color": SEAL},
        {"t": "{{零 VLM}}：不能用生成式模型重寫文字，修正候選只能來自 PaddleOCR 自己", "b": 0, "size": 13},
        {"t": "決策模型改用開源的 H2O-Lightning-4B（Drex 不開放權重）", "b": 0, "size": 13},
        {"t": "Phase 5 加入領域約束（算術、檢核碼），這是 Drex 沒有的", "b": 0, "size": 13},
    ])

    s = S("參考架構圖：NDI + Drex 文件處理管線", "1", tag="引用", refs=(1,),
          notes="依部落格的文字描述繪製（部落格沒有提供架構圖）。輸入是 30 種格式的文件；"
                "① Read：NDI 產生版面感知 Markdown；② Check：Drex 以頁面影像和讀取結果為輸入，對每個區塊回答型別化問題，輸出校準機率；"
                "③ Correct：只重寫存疑部分，結果為空或明顯變短時保留原讀取。部落格沒有寫出「明顯變短」的具體門檻。")
    picture(s, FIGS / "R1_drex.png", 0.55, 1.35, 12.2, 5.0)
    text(s, 0.55, 6.45, 12.2, 0.45, "圖：依 Nace.AI 部落格（2026-11-11）的文字描述繪製；決策模型的輸入是頁面影像與讀取結果，部落格沒有提到是否使用裁切圖。",
         size=11, color=SLATE)

    s = S("決策模型選型：為什麼是 H2O-Lightning-4B", "1", tag="引用", refs=(2, 51, 52, 53),
          notes="選型是在 Gemini 對話中做的（2026-11-19）。H2O-Lightning-4B 的排名和訓練資訊已從本機下載的模型卡核對；"
                "其他候選（pplx-decider、Mammoth-1、HDM-4B）的數字來自 Gemini，HDM-4B 只查到二手報導，因此標示為未查證。"
                "選擇的關鍵理由是：必須能看圖（要拿影像核對 OCR）、4B 等級（T4 16GB / 本機 16GB 放得下）、有完整模型卡與讀法。")
    table(s, [["候選", "底座 / 大小", "看圖", "選或不選的理由", "查證狀態"],
              ["**H2O-Lightning-4B**", "Qwen3.5-4B 微調", "✓", "ImageJevBench 開源模型綜合第 1；bf16 約 9 GB，16 GB GPU 放得下；模型卡規定了完整讀法 → {{選用}}", "模型卡已讀 [2]"],
              ["pplx-decider-flash-v1.3", "約 4.5B", "✓", "有 Locate 輸出頭、可一次問多題 → 列為之後的對照，未實測", "未查證 [51]"],
              ["HDM-4B", "Qwen3.5-4B + 自我路由", "✗", "只訓練純文字；觸發慢思考時中位延遲 3.86 秒 → 排除", "二手報導 [52]"],
              ["pplx-decider-v1.3 / Mammoth-1", "約 27B", "✓", "bf16 需要約 49–50 GB 顯示記憶體 → 排除", "未查證 [51]"],
              ["Drex / Drex Max（Nace.AI）", "—", "✓", "Drex 只透過 API 提供；Drex Max 27B 太大 → 不用", "部落格 [1]"]],
          0.55, 1.4, 12.2, col_w=[2.5, 1.75, 0.6, 5.35, 2.0], size=11.5, row_h=0.6)
    text(s, 0.55, 5.25, 12.2, 1.6, bullets([
        "模型卡上的成績（[2]）：ImageJevBench v0.3.0 開源模型綜合第 1（46 個中）；JevBench 綜合第 2（170 個中）；JevBench 公開題 two-way 206/231、one-way 202/231。",
        "訓練：Qwen3.5-4B 三階段微調，共 2,223,151 筆樣本，22.3% 含圖；視覺編碼器沒有被微調。題型 choice 72.1%、是非 18.5%、score 5.9%、Box 3.5%。",
    ], size=12.5), space=4)

    s = S("什麼是決策模型：一次前向傳播，只輸出選項機率", "1", tag="引用", refs=(2, 7),
          notes="決策模型和一般生成式 LLM 用同樣的 Transformer 架構，但用法不同：它不自迴歸地生成文字，"
                "而是在提示詞最後預填「Answer:」，做一次前向傳播，只讀「答案位置」上幾個標籤 token（' A'、' B'…）的 logits，"
                "再做 softmax 得到每個選項的機率。因為它只能在給定選項中選，不可能憑空寫出新字元——這正好符合零 VLM 的精神："
                "修正候選全部來自 PaddleOCR，決策模型只負責看圖挑選。溫度 T 是模型卡為圖片題擬合的校準參數，T = 1.0。")
    rect(s, 0.55, 1.4, 5.85, 2.45, fill=LIGHT, radius=0.05)
    text(s, 0.75, 1.5, 5.5, 2.3, [
        {"t": "生成式 VLM（本研究不用）", "size": 15, "bold": True, "color": SLATE},
        {"t": "看圖 → 逐 token 生成文字", "b": 0, "size": 13},
        {"t": "可能憑空寫出不存在的字元（幻覺）", "b": 0, "size": 13},
        {"t": "延遲隨輸出長度增加；需要較大 GPU", "b": 0, "size": 13},
    ])
    rect(s, 6.9, 1.4, 5.9, 2.45, fill=PALE_RED, radius=0.05)
    text(s, 7.1, 1.5, 5.55, 2.3, [
        {"t": "決策模型（本研究使用）", "size": 15, "bold": True, "color": SEAL},
        {"t": "看圖 + 題目 + 選項 → 一次前向傳播", "b": 0, "size": 13},
        {"t": "只讀選項標籤的 logits → 每個選項的機率", "b": 0, "size": 13},
        {"t": "只能在 PaddleOCR 給的候選中挑選，不會生成新字元", "b": 0, "size": 13},
    ])
    text(s, 0.55, 4.1, 6.0, 0.4, "選項機率（模型卡的讀法）", size=14, bold=True, color=NAVY)
    eq(s, r"p(L)=\frac{\exp(\ell_L/T)}{\sum_{L'\in\mathcal{L}}\exp(\ell_{L'}/T)}", 0.75, 4.55, fs=24)
    text(s, 6.9, 4.1, 5.9, 2.75, bullets([
        "ℓ_L：答案位置上標籤 token L 的 logit（' A' = 357、' B' = 417、' C' = 351、' D' = 414）",
        "𝓛：本題的標籤集合（例如 {A, B, C}）",
        "T：溫度。圖片題 T = 1.0（模型卡擬合的校準值）",
        "三種題型：choice（選一）、noul（是非：A = true、B = false）、score（等級）",
    ], size=13), space=5)


# =====================================================================================  2. 引用模型架構
def part2():
    D.section("2", "引用的模型與架構", "PaddleOCR（PP-OCRv6）與 H2O-Lightning-4B（Qwen3.5-4B）",
              ["PaddleOCR 3.x 管線與 PP-OCRv6 偵測 / 辨識模型", "LCNetV4 block、DB 可微分二值化、CTC 解碼", "H2O-Lightning-4B：視覺編碼器 + Gated DeltaNet / Gated Attention 混合解碼器", "原生 one-way 讀法"])

    s = S("PaddleOCR 3.x 管線：本研究用到哪些模型", "2", tag="引用", refs=(14, 15, 24),
          notes="PaddleOCR 3.7.0 的 OCR pipeline 由五個模組串成。文件方向分類和去扭曲在本研究都關閉（頁面已經是正的）。"
                "文字行方向分類器在 Phase 1–4 開啟、Phase 5 關閉（ROI 一定是水平的）。"
                "偵測和辨識都用 PP-OCRv6 medium（2026-06 發表，與 PaddleOCR 3.7.0 一起釋出）。"
                "右表是 PP-OCRv6 論文自己公布的數字（內部基準），不是本研究量的。")
    mods = [("文件方向分類\nPP-LCNet_x1_0_doc_ori", "關閉", "plain"), ("文件去扭曲\nUVDoc", "關閉", "plain"),
            ("文字偵測\nPP-OCRv6_medium_det", "Phase 1–5", "use"), ("文字行方向分類\nPP-LCNet_x1_0_textline_ori", "只有 Phase 1–4", "use"),
            ("文字辨識\nPP-OCRv6_medium_rec", "Phase 1–5\n（Phase 5 只用它）", "use")]
    for i, (m, st, k) in enumerate(mods):
        y = 1.4 + i * 1.03
        b = rect(s, 0.55, y, 3.6, 0.85, fill=PALE_BLUE if k == "use" else LIGHT, line=BLUE if k == "use" else LINE, radius=0.08)
        shape_text(b, m, size=12, color=INK)
        text(s, 4.25, y + 0.12, 2.3, 0.65, st, size=11.5, color=SEAL if k == "use" else MUTED, bold=k == "use", anchor="m")
        if i < 4:
            a = s.shapes.add_shape(MSO_SHAPE.DOWN_ARROW, Inches(2.25), Inches(y + 0.86), Inches(0.2), Inches(0.16))
            a.fill.solid(); a.fill.fore_color.rgb = rgb("A0AEC0"); a.line.fill.background()
    text(s, 0.55, 6.6, 6.0, 0.3, "輸出：rec_texts、rec_scores、rec_polys（文字、分數、多邊形）", size=11, color=SLATE)
    table(s, [["PP-OCRv6", "參數量\n（det + rec）", "偵測\nHmean", "辨識\n準確率", "CPU 端到端\n（秒/張）"],
              ["tiny", "1.5M（0.43 + 1.1）", "80.6", "73.5", "0.20"],
              ["small", "7.7M（2.48 + 5.2）", "84.1", "81.3", "0.59"],
              ["**medium（本研究）**", "**34.5M（15.5 + 19）**", "**86.2**", "**83.2**", "**1.40**"],
              ["PP-OCRv5_server", "—", "81.6", "78.1", "—"]],
          6.75, 1.4, 6.05, col_w=[1.6, 1.85, 0.8, 0.8, 1.0], size=11, row_h=0.48)
    text(s, 6.75, 4.0, 6.05, 2.8, bullets([
        "PP-OCRv6 的 det 和 rec 共用 LCNetV4 主幹，只靠不同的 stride 設定切換任務。",
        "預設參數（PaddleX OCR.yaml）：短邊下限 64、DB 門檻 0.3、框分數 0.6、unclip_ratio 1.5。",
        "數字取自 PP-OCRv6 論文（內部基準；CPU 為 Intel Xeon 8350C + OpenVINO）。",
        "本研究全程關閉 MKLDNN：Paddle 3.x 的 PIR + oneDNN 在 Colab 與本機 Windows 都會報錯。",
    ], size=12.5), space=4)

    s = S("參考架構圖：PP-OCRv6 文字偵測（medium）", "2", tag="引用", refs=(14, 16, 21, 22, 23, 25, 56),
          notes="由下往上讀。整頁影像進入 LCNetV4 主幹（四個 stage，輸出 stride 4/8/16/32 的 C2–C5），"
                "RepLKFPN 由上而下融合各尺度特徵，每層用 DilatedReparamBlock（大核 7×7 depthwise，訓練時有多個 dilated 分支，推論時合併）細化。"
                "DB head 同時預測文字機率圖 P 與自適應門檻圖 T；訓練時用可微分的近似二值圖 B̂ 讓門檻也能學。"
                "推論只用 P：二值化 → 取輪廓 → 框分數過濾 → 用 Vatti 多邊形偏移把縮小的文字核擴回原大小（D = A·r/L）。"
                "DB head 內部的層（conv–BN–ReLU–轉置卷積）依 DBNet 原論文；PP-OCRv6 論文只寫「DB head」。")
    picture(s, FIGS / "R2_ppocrv6_det.png", 0.55, 1.3, 8.4, 5.6, align="l")
    text(s, 9.15, 1.4, 3.65, 5.4, [
        {"t": "讀法", "size": 14, "bold": True, "color": NAVY},
        {"t": "Input 在最下方，Output 在最上方（仿 Transformer Fig. 1）", "b": 0, "size": 12},
        {"t": "藍：卷積主幹；橘：頸部；紫：輸出頭；虛線：只在訓練時使用", "b": 0, "size": 12, "space": 10},
        {"t": "可微分二值化（DB）", "size": 14, "bold": True, "color": NAVY},
        {"t": "標準二值化 B = 1[P > t] 不可微；DB 用 sigmoid 近似，讓門檻圖 T 一起被學習", "b": 0, "size": 12},
        {"t": "k = 50 使近似接近階梯函數", "b": 0, "size": 12, "space": 10},
        {"t": "Unclip", "size": 14, "bold": True, "color": NAVY},
        {"t": "D = A·r / L：A = 多邊形面積、L = 周長、r = 1.5", "b": 0, "size": 12},
    ])

    s = S("LCNetV4 block 與 DB 公式", "2", tag="引用", refs=(14, 16, 21, 22, 25),
          notes="LCNetV4 block 是 MetaFormer 形式：token mixer（depthwise 卷積 + SE）負責空間混合，channel mixer（1×1 擴張 → GELU → 1×1 壓縮）負責通道混合，各自有殘差。"
                "訓練時 token mixer 有三個並聯分支（3×3 DW、1×1 DW、BN 恆等），推論時可以用線性代數合併成單一 3×3 DW 卷積（RepVGG 的結構重參數化），所以推論成本不增加。"
                "DB 公式：B̂ 是用 sigmoid 近似的二值圖，k 是放大係數；當 P 與 T 很接近時梯度最大，這讓模型專注在文字邊界。")
    picture(s, FIGS / "R3_lcnetv4_block.png", 0.55, 1.3, 4.9, 5.55, align="l")
    text(s, 5.8, 1.35, 7.0, 0.4, "LCNetV4 block（PP-OCRv6 Eq. 1–2）", size=15, bold=True, color=NAVY)
    eq(s, r"\hat{x}=\mathrm{SE}(\mathrm{DW}(x))+x,\qquad y=W_2\,\sigma(W_1\hat{x})+\hat{x}", 5.9, 1.8, fs=20)
    text(s, 5.8, 2.45, 7.0, 0.9, bullets(["DW：3×3 depthwise 卷積（訓練時為 3 分支重參數化）；SE：squeeze-and-excitation 通道注意力",
                                          "W₁ 擴張 2 倍、σ = GELU、W₂ 壓縮回原通道數（BN 零初始化，訓練初期近似恆等）"], size=12), space=3)
    text(s, 5.8, 3.5, 7.0, 0.4, "DB 可微分二值化（DBNet）", size=15, bold=True, color=NAVY)
    eq(s, r"\hat{B}_{i,j}=\frac{1}{1+e^{-k\,(P_{i,j}-T_{i,j})}},\quad k=50", 5.9, 3.95, fs=20)
    eq(s, r"D=\frac{A\cdot r}{L}\quad(\mathrm{unclip},\ r=1.5)", 5.9, 4.75, fs=20)
    text(s, 5.8, 5.45, 7.0, 1.4, bullets(["P：文字機率圖；T：自適應門檻圖；B̂：近似二值圖（只在訓練時計算損失）",
                                          "訓練損失：L = L_shrink（Dice + Focal）+ L_binary + L_thresh（L1）；推論只用 P > 0.3",
                                          "A、L：縮小文字核多邊形的面積與周長；D：向外擴張的距離（Vatti 多邊形偏移）"], size=12), space=3)

    s = S("參考架構圖：PP-OCRv6 文字辨識（medium）", "2", tag="引用", refs=(14, 17, 18, 19, 20),
          notes="左欄是 LCNetV4 辨識主幹：輸入高度固定 48；Stage 3、4 用 (2,1) stride 只降高度、不降寬度，最後沿高度平均池化，"
                "讓影像的每一個「行」（寬度方向的位置）成為一個時間步。右欄是 EncoderWithLightSVTR：1×1 降到 192 維、1×7 depthwise 做局部混合、"
                "再用 2 個 Transformer block 做全域混合，最後 CTC 頭（Linear + Softmax）輸出每個時間步在字典上的機率分佈 P。"
                "NRTR 注意力解碼頭只在訓練時引導 CTC（GTC 的做法），推論只走 CTC。紅色方塊是本研究在 Phase 5 加的類別層級 hook。")
    picture(s, FIGS / "R4_ppocrv6_rec.png", 0.55, 1.3, 8.2, 5.6, align="l")
    text(s, 8.95, 1.4, 3.85, 5.4, [
        {"t": "重點", "size": 14, "bold": True, "color": NAVY},
        {"t": "辨識模型只看「一行文字」的裁切圖，不知道版面", "b": 0, "size": 12},
        {"t": "輸出 P 是 T × V 矩陣：T 個時間步，每步是 V 個字元（含 blank）的分佈", "b": 0, "size": 12},
        {"t": "PaddleOCR 只回傳貪婪解碼的字串 + 平均分數，P 本身被丟掉", "b": 0, "size": 12, "space": 10},
        {"t": "本研究怎麼用", "size": 14, "bold": True, "color": SEAL},
        {"t": "Phase 5 攔截 P（類別層級 hook），在 P 上做限定字元集解碼和 N-best", "b": 0, "size": 12},
        {"t": "Phase 5 只呼叫辨識模型（rec-only），不跑偵測 → 一個 ROI 對一個字串", "b": 0, "size": 12},
    ])

    s = S("公式詳解：CTC 機率與解碼", "2", tag="原創＋引用", refs=(18,),
          notes="CTC 允許「時間步數 T」多於「字元數」：每個時間步可以輸出 blank 或一個字元，"
                "多對一映射 𝔅 先合併連續重複，再刪除 blank。完整的序列機率要對所有可映射到 y 的路徑 π 求和；"
                "PaddleOCR 實際用的是貪婪的最佳路徑近似（每步取 argmax）。"
                "本研究在 P 上加了兩件事（紅字，原創）：限定字元集（不合法的字元機率歸零再正規化），"
                "以及 N-best（在最不確定的位置做替換 / 刪除 / 插入）。插入只能發生在 argmax 是 blank 的時間步——第一版沒有這個限制，造成 E3 從 96.9% 掉到 71.9%。")
    picture(s, FIGS / "M1_ctc_decoding.png", 0.55, 1.25, 12.2, 3.95)
    eq(s, r"p(y\mid x)=\sum_{\pi\in\mathfrak{B}^{-1}(y)}\prod_{t=1}^{T}p_t(\pi_t)\qquad\hat{\pi}_t=\arg\max_k\,p_t(k),\ \ \hat{y}=\mathfrak{B}(\hat{\pi})", 0.7, 5.25, fs=19)
    text(s, 0.55, 6.45, 12.2, 0.5, "𝔅：合併連續重複、刪除 blank 的映射；π：長度 T 的路徑；p_t(k)：第 t 步輸出字元 k 的機率。PaddleOCR 用右式（最佳路徑）近似左式。",
         size=12, color=SLATE)

    s = S("參考架構圖：H2O-Lightning-4B（Qwen3.5-4B）", "2", tag="引用", refs=(2, 3, 4, 8, 9),
          notes="影像先經過視覺編碼器：每 16×16 像素一個 patch（Conv3d，時間維度 2 是為了影片，靜態圖會複製一份），加上學習式位置嵌入，"
                "經過 24 層 ViT，再用 patch merger 把 2×2 相鄰 token 串接、投影成 2560 維——所以每 32×32 像素變成一個視覺 token。"
                "文字用 Qwen2Tokenizer（模型卡特別要求，不是新版的 Qwen3_5Tokenizer）。兩者在序列中依序排列，位置用 interleaved M-RoPE（時間、高、寬三組頻率）。"
                "解碼器 32 層 = 8 個重複單元，每個單元是 3 層 Gated DeltaNet（線性注意力）+ 1 層 Gated Attention（全注意力），每層後接 SwiGLU FFN。"
                "讀出：最後 RMSNorm → 與 embedding 共用的 LM head（fp32）→ 只取標籤 token 的 logit → softmax。")
    picture(s, FIGS / "R5_h2o_overview.png", 0.55, 1.3, 12.2, 5.6)

    s = S("參考架構圖：Gated DeltaNet 層與 Gated Attention 層", "2", tag="引用", refs=(3, 5, 6, 12, 13),
          notes="左：Gated DeltaNet（24 層）。輸入投影成 q、k、v、z、b、a；q、k、v 先過長度 4 的因果卷積與 SiLU，q、k 再做 L2 正規化。"
                "核心是 gated delta rule：每個頭維護一個 128×128 的記憶矩陣 S，α 讓舊記憶衰減，β 控制寫入強度，(I − β k kᵀ) 先擦掉 k 方向的舊內容再寫入新的 v kᵀ。"
                "輸出 o = S q，再經過門控 RMSNorm（乘上 SiLU(z)）和輸出投影。記憶體大小固定，不隨序列長度成長。"
                "右：Gated Attention（8 層）。q_proj 同時產生 query 和逐頭的 gate；q、k 各自做 RMSNorm；只對每頭 256 維中的 64 維做旋轉位置編碼；"
                "16 個 query 頭共用 4 組 key/value（GQA）；注意力輸出乘上 sigmoid(gate)——Qiu et al. 指出這能加入非線性並抑制 attention sink。"
                "細節依本機 transformers 5.23 的 modeling_qwen3_5.py 原始碼核對。")
    picture(s, FIGS / "R6_gdn_gated_attention.png", 0.55, 1.3, 12.2, 5.6)

    s = S("公式詳解：Gated Delta Rule 為什麼這樣寫", "2", tag="引用", refs=(5,),
          notes="把 S 看成一個線性聯想記憶：讀取時用 key 查出 value（S k ≈ v）。delta rule 是對「預測誤差」做一步線上梯度下降："
                "目標是最小化 ½‖S k − v‖²，梯度是 (S k − v) kᵀ，步長 β。整理後就是 S(I − β k kᵀ) + β v kᵀ：先擦除 k 方向上的舊內容，再寫入新的關聯。"
                "Gated DeltaNet 再乘上衰減 α ∈ (0,1)，讓模型可以整體遺忘（類似 Mamba2 的閘門）。"
                "和 softmax 注意力相比：注意力每一步要看全部歷史（O(L²) 計算、KV cache 隨長度成長），delta rule 只維護固定大小的 S（O(L·d²)）。"
                "Qwen3.5 每 4 層放 1 層全注意力，補上精確檢索的能力。")
    text(s, 0.55, 1.4, 6.0, 0.4, "① delta rule：對記憶做一步線上回歸", size=15, bold=True, color=NAVY)
    eq(s, r"\mathcal{L}_t(S)=\frac{1}{2}\,\|S\,k_t-v_t\|^2,\qquad \nabla_S\mathcal{L}_t=(S\,k_t-v_t)\,k_t^{\top}", 0.7, 1.9, fs=20)
    eq(s, r"S_t=S_{t-1}-\beta_t\,(S_{t-1}k_t-v_t)\,k_t^{\top}=S_{t-1}\,(I-\beta_t k_t k_t^{\top})+\beta_t\,v_t k_t^{\top}", 0.7, 2.75, fs=20)
    text(s, 0.55, 3.55, 6.0, 0.4, "② 加上閘門（Gated DeltaNet）", size=15, bold=True, color=NAVY)
    eq(s, r"S_t=\alpha_t\,S_{t-1}\,(I-\beta_t k_t k_t^{\top})+\beta_t\,v_t k_t^{\top},\qquad o_t=S_t\,q_t", 0.7, 4.05, fs=20)
    eq(s, r"\beta_t=\sigma(W_b x_t),\qquad \alpha_t=\exp\!\left(-e^{A}\cdot\mathrm{softplus}(W_a x_t+b_{dt})\right)", 0.7, 4.85, fs=20)
    text(s, 0.55, 5.65, 12.2, 1.25, bullets([
        "S_t ∈ ℝ^{128×128}：每個頭的記憶矩陣；k_t、q_t 經 L2 正規化（‖k‖ = 1，使 I − β k kᵀ 的特徵值落在 [1 − β, 1]，數值穩定）",
        "β_t ∈ (0,1)：寫入強度（學習率）；α_t ∈ (0,1)：整體衰減（遺忘）；A、b_dt：每頭的可學參數（程式中的 A_log、dt_bias）",
    ], size=12.5), space=3)
    rect(s, 8.75, 1.4, 4.05, 4.05, fill=LIGHT, radius=0.05)
    text(s, 8.95, 1.5, 3.7, 3.9, [
        {"t": "與 softmax 注意力比較", "size": 14, "bold": True, "color": NAVY},
        {"t": "注意力：每步看全部歷史，計算 O(L²)，KV cache 隨長度 L 成長", "b": 0, "size": 12},
        {"t": "Gated DeltaNet：固定大小記憶，計算 O(L·d²)，適合長輸入", "b": 0, "size": 12},
        {"t": "Qwen3.5：3 層線性 + 1 層全注意力，兼顧效率與精確檢索", "b": 0, "size": 12},
        {"t": "本研究的輸入很短（約 1 張特寫 + 100 個文字 token），效率差異不大；Windows 沒有 fla 核心，走 PyTorch 參考實作", "b": 0, "size": 12},
    ])

    s = S("參考架構圖：解碼器層外框、SwiGLU FFN、ViT block", "2", tag="引用", refs=(3, 8, 10, 11),
          notes="左：32 層解碼器共用同一個外框（pre-norm）：RMSNorm → token mixer → 殘差 → RMSNorm → SwiGLU FFN → 殘差。"
                "Qwen3.5 的 RMSNorm 權重以 (1 + w) 形式參數化（w 初始化為 0）。中：SwiGLU = down(SiLU(gate(x)) ⊙ up(x))，中間維度 9216。"
                "右：視覺編碼器的 ViT block 用 LayerNorm（不是 RMSNorm）、16 頭自注意力（2D RoPE）與 GELU MLP。")
    picture(s, FIGS / "R7_layer_wrappers.png", 0.55, 1.3, 12.2, 5.6)

    s = S("原生 one-way 讀法：prompt 格式與讀出", "2", tag="原創＋引用", refs=(2, 37, 38),
          notes="左邊是實際送進模型的完整字串（以 po_047 第 4 列的數量為例）。格式完全照模型卡的 serve_config.json 和 h2o_lightning_shim.py："
                "固定的 system prompt、圖片放在文字前、record 用緊湊 JSON、question / options 版面、assistant 預填「Answer:」，"
                "而且因為 Qwen3.5 的 chat template 會插入空的 <think></think>，要用 continue_final_message 讓模型接在 Answer: 後面。"
                "本機驗證：渲染結果和 shim 逐字相同；24/24 個 tokenizer probe 一致；重現模型卡範例 receipt 0.894（卡上 0.894）。"
                "Phase 1–4 用的是自訂格式（右下），沒有 system prompt，等於讓模型回答沒訓練過的格式（缺陷 F9）。"
                "循環排列去偏是原創應用（方法來自 Zheng et al. 2024 對選項位置偏誤的研究）。")
    picture(s, FIGS / "R8_native_prompt.png", 0.55, 1.3, 12.2, 5.1)
    text(s, 0.55, 6.5, 12.2, 0.45, "two-way（雙向）讀法需要 h2o 改過的 vLLM（只支援 Linux），本機與 Colab 都只能用 one-way → 本研究量到的是 one-way 的表現（模型卡：JevBench one-way 202/231，two-way 206/231）。",
         size=11.5, color=SLATE)


# =====================================================================================  3. Phase 1–2
def part3():
    D.section("3", "Phase 1–2（Cells 1–7）", "建立「PaddleOCR + 決策模型」管線，在 FUNSD 上掃描門檻",
              ["Cell 1–4：環境、四層漏斗、雙視角裁切、Yes/No + 選擇題仲裁", "Cell 5：合成發票概念驗證", "Cell 6–7：FUNSD 50 頁離線收集與門檻掃描"])

    s = S("原創架構圖：Phase 1–2 管線（Cells 1–8）", "3", tag="原創＋引用", refs=(1, 2, 33, 55, 51),
          notes="這是 Phase 1–2 實際執行的管線（Gemini 依 Drex 三階段設計）。Stage 1 在 CPU 上跑 PaddleOCR；"
                "四層漏斗依信心分數和規則把區塊分流：Tier 1 直接放行，Tier 2/3 送決策模型做是非題查核，Tier 4 直接重讀。"
                "雙視角裁切同時給模型一張加寬的特寫和一張整頁縮圖。P(Yes) ≥ τ 就接受；否則做增強重讀，產生候選 B，再出 A/B/C 選擇題。"
                "紅字是事後在 Phase 5 前找到的缺陷（F2、F3、F6、F9），後面「診斷」一節會詳細說明。")
    picture(s, FIGS / "O1_phase12_pipeline.png", 0.55, 1.3, 12.2, 5.6)

    s = S("Cells 1–4：每個設計當時的理由與事後檢討", "3", tag="原創＋引用", refs=(1, 2, 33, 51),
          notes="「當時的理由」欄取自 Gemini 對話（2026-11-19 21:39–22:16）。「事後檢討」欄是 Phase 5 前用原始碼與資料分析驗證的結果。"
                "最重要的一點：每個設計都有合理的動機，但組合起來有兩個根本問題——決策模型看的是加寬圖（裡面有鄰居文字），"
                "而且問的是不在訓練分佈內的格式。")
    table(s, [["Cell", "做了什麼", "當時的理由", "事後檢討"],
              ["1 環境", "CPU 版 Paddle + GPU 版 torch；SHIM_NOUL_FLOOR = 0", "避免 CUDA 衝突、Paddle 搶顯存；想拿到連續的原始機率", "這個變數只對 shim 伺服器有效，notebook 直接讀 logits 時沒有作用"],
              ["2 漏斗", "四層路由：conf ≥ 0.96 放行；含數字 / 勾選框強制送審；灰區；< 0.50 直接重讀", "純信心分數會漏掉「高信心錯字」與勾選框", "Tier 2 的規則太寬：Cell 5 有 83% 區塊被送審"],
              ["3 裁切", "Image 1：左右外擴 1.5h、上下 0.5h；Image 2：整頁縮圖加紅框", "給模型上下文，分辨欄位角色（例如小計 vs 總計）", "加寬圖裡有鄰居文字 → 是非題定義不清（F3）；後來的重讀也用它（F2）"],
              ["4 仲裁", "是非題 P(Yes) ≥ τ 接受；否則 2.5× + CLAHE 重讀 → A/B/C 選擇題；防呆回退", "仿 Drex 讀取–查核–修正；防止修正把文字截斷", "自訂 prompt 不是模型的訓練格式（F9）；原 OCR 永遠在 A（F6）"]],
          0.55, 1.4, 12.2, col_w=[1.1, 3.6, 3.6, 3.9], size=11.5, row_h=0.95)
    text(s, 0.55, 6.25, 12.2, 0.6, "CLAHE：限制對比的自適應直方圖等化（clip 2.0、8×8 區塊）；2.5× 放大用 bicubic 插值。", size=12, color=SLATE)

    s = S("Cell 5 結果：合成發票 1 頁，兩者完全相同", "3", tag="原創", refs=(51,),
          notes="預期（Gemini）：證明管線可以跑通，並展示決策模型能核對數字與勾選框。"
                "實際：管線可以跑通，但純 PaddleOCR 已經全對，所以沒有任何可改進的空間——這一頁無法鑑別兩個系統。"
                "決策模型對 5 個送審區塊都給 0.90–0.93 的 P(Yes)，全部接受；唯一的 CER 來自 GT 是「[ ] Pending」而 OCR 是「[] Pending」。"
                "延遲 10.1 → 17.9 秒：Colab 沒有 causal-conv1d 與 flash-linear-attention 核心，模型退回 PyTorch 參考實作，每次推論約 1.5 秒。")
    picture(s, FIGS / "D1_cell5_invoice.png", 0.55, 1.35, 5.6, 3.2)
    text(s, 0.55, 4.6, 5.6, 0.4, "圖：用 Cell 5 的程式重新產生的測試發票（1000×560，高斯模糊 0.6）", size=11, color=SLATE)
    table(s, [["指標", "Exp 1 純 PaddleOCR", "Exp 3 + H2O-4B"],
              ["全頁 NED", "0.9884", "0.9884"], ["全頁 CER", "0.0116", "0.0116"],
              ["Numeric EM", "100.00%", "100.00%"], ["送審比例", "0%", "83.33%"], ["耗時（秒/頁）", "10.07", "17.86"]],
          6.5, 1.35, 6.3, col_w=[2.1, 2.1, 2.1], size=12, row_h=0.42)
    text(s, 6.5, 4.05, 6.3, 2.85, bullets([
        "6 個區塊中 5 個含數字或勾選框 → 被 Tier 2 強制送審；P(Yes) 全在 0.903–0.933，全部接受。",
        "唯一的字元錯誤：GT「[ ] Pending」、OCR「[] Pending」，兩個系統一樣。",
        "{{判讀}}：題目太簡單，純 OCR 已經全對 → 無法鑑別；需要更難、而且有 GT 的資料 → Cell 6 改用 FUNSD。",
    ], size=13), space=6)

    s = S("Cell 6：FUNSD 50 頁、空間對齊與離線機率收集", "3", tag="原創＋引用", refs=(26, 51),
          notes="FUNSD 是 1980–90 年代菸草業英文掃描表單（199 頁，測試集 50 頁），每個詞有框與文字。"
                "PaddleOCR 輸出的是「行」，GT 是「詞」，所以用空間包含度對齊：某個 GT 詞框有一半以上面積落在 OCR 行框內，就算這行的成員，依 x 座標串起來當作這行的 GT。"
                "這個對齊方式後來被診斷為標籤雜訊的主要來源（F4）：空格與標點的切分不同，嚴格比對下 55% 的區塊被標成錯誤，但整體 CER 只有 7%。"
                "做法是單次推論、把所有機率存檔（offline_eval_logs.json），之後 Cell 7、8 都在這份日誌上離線分析，不用重跑模型。")
    text(s, 0.55, 1.4, 6.2, 0.4, "對齊規則：行級 OCR 框對應詞級 GT 框", size=15, bold=True, color=NAVY)
    eq(s, r"\mathrm{contain}(B_{ocr},B_{w})=\frac{|B_{ocr}\cap B_{w}|}{|B_{w}|}\ \geq\ 0.5", 0.7, 1.9, fs=22)
    text(s, 0.55, 2.75, 6.2, 2.0, bullets([
        "符合的 GT 詞依左邊界 x 由左到右串接，成為這一行的 GT。",
        "沒有任何 GT 詞對上的 OCR 框視為雜訊框，排除（49 個）。",
        "每個非 Tier 1 區塊都記錄：P(Yes)、增強重讀的候選 B、A/B/C 選擇結果與機率。",
    ], size=13), space=5)
    table(s, [["項目", "數值"], ["頁數", "50（FUNSD 測試集）"], ["有效對齊區塊", "2,447"], ["排除的未對齊框", "49"],
              ["送 Yes/No 查核（Tier 2/3）", "980"], ["總耗時", "5,831 秒（約 117 秒/頁）"]],
          7.1, 1.4, 5.7, col_w=[2.9, 2.8], size=12.5, row_h=0.45)
    text(s, 0.55, 5.0, 12.2, 1.85, bullets([
        "{{事後發現（F4）}}：行級 OCR 對詞級 GT 的嚴格比對會把「PM/RJR」vs「PM/ RJR」、漏掉的標點等算成錯 → 980 個區塊中 55% 被標成「OCR 錯誤」，但整體 CER 只有 7%，比例不合理。",
        "這個標籤雜訊會直接影響 Cell 8 的 AUROC / ECE（正確答案本身就有雜訊）。",
    ], size=13), space=5)

    s = S("公式詳解：Cell 7 的評估指標", "3", tag="原創＋引用", refs=(28, 51),
          notes="NED 與 CER 都以 Levenshtein 編輯距離 d 為基礎（插入、刪除、替換各算 1）。"
                "Numeric EM 的實作是「GT 中的每個數字字串是否出現在預測中」（存在判斷），不是多重集合比對——"
                "這會讓吞進鄰居文字、剛好包含 GT 數字的候選得分（缺陷 F5 的一部分）。"
                "過度修正率只看原本 OCR 就對的區塊；送審率看的是真正觸發 Stage 3 的比例。效用分數是 Gemini 為了選 τ 定義的：對過度修正給 1.5 倍懲罰。")
    rows = [(r"\mathrm{CER}=\frac{d(\hat{y},y)}{|y|}", "字元錯誤率：d = Levenshtein 距離，|y| = GT 長度"),
            (r"\mathrm{NED}=1-\frac{d(\hat{y},y)}{\max(|\hat{y}|,|y|)}", "正規化編輯相似度（越高越好），對每個區塊取平均"),
            (r"\mathrm{NumEM}=\frac{\sum_{g\in G}\mathbf{1}[g\in\hat{N}]}{|G|}", "G：GT 中所有數字字串；N̂：預測中的數字字串（存在即算對）"),
            (r"\mathrm{OC}=\frac{\#\{\hat{y}^{A}=y,\ \hat{y}^{final}\neq y\}}{\#\{\hat{y}^{A}=y\}}", "過度修正率：原本 OCR 對、修正後變錯的比例"),
            (r"\mathrm{Esc}=\frac{\#\{\mathrm{Stage\ 3\ triggered}\}}{\#\{\mathrm{blocks}\}}", "送審率：觸發增強重讀與選擇題的區塊比例"),
            (r"U(\tau)=\mathrm{NumEM}(\tau)-1.5\cdot\mathrm{OC}(\tau)", "效用分數：用來挑選最佳門檻 τ*")]
    for i, (tex, desc) in enumerate(rows):
        y = 1.4 + i * 0.9
        eq(s, tex, 0.7, y, fs=18, max_w=5.6)
        text(s, 6.6, y + 0.08, 6.2, 0.7, desc, size=13, color=INK, anchor="m")

    s = S("Cell 7 結果：門檻掃描與 Pareto 圖", "3", tag="原創", refs=(51,),
          notes="左圖：橫軸是是非題的接受門檻 τ，藍線 Numeric EM（左軸），紅線過度修正率（右軸），綠色虛線是純 PaddleOCR 的 89.3%。"
                "右圖：每個點是一個 τ，橫軸過度修正率、縱軸 Numeric EM，顏色是送審率。"
                "Gemini 當時的判讀：每個 τ 的 EM 都高於基準，τ* = 0.60 最平衡（+0.51 pp，過度修正 1.17%）。"
                "本研究的判讀：(1) 增益只有 +0.4 到 +0.7 pp，沒有做配對檢定；(2) Mean NED 在每個 τ 都低於純 PaddleOCR 的 0.9360——"
                "也就是說字元層級的正確度其實變差了；(3) τ* 落在掃描範圍的邊界（0.60），代表最佳點可能在更低處；"
                "(4) τ 越高送審越多、過度修正越多，EM 幾乎不動 → 決策模型的 P(Yes) 可能沒有鑑別力。這個懷疑由 Cell 8 證實。")
    picture(s, IMG / "image-001.png", 0.55, 1.3, 7.9, 3.4, align="l")
    table(s, [["τ", "Numeric EM", "過度修正", "送審率", "Mean NED"],
              ["純 OCR", "89.33%", "0%", "0%", "0.9360"],
              ["**0.600**", "**89.84%**", "1.17%", "6.09%", "0.9317"],
              ["0.700", "89.77%", "1.82%", "10.01%", "0.9285"],
              ["0.800", "89.92%", "3.38%", "17.53%", "0.9216"],
              ["0.900", "90.07%", "4.49%", "33.67%", "0.9155"],
              ["0.950", "90.07%", "4.81%", "40.13%", "0.9123"]],
          8.65, 1.3, 4.15, col_w=[0.75, 0.95, 0.85, 0.75, 0.85], size=10.5, row_h=0.4)
    text(s, 0.55, 4.85, 12.2, 2.0, bullets([
        "Gemini 當時的判讀：每個 τ 的 EM 都高於基準，τ* = 0.60 最平衡（+0.51 pp）。",
        "{{本研究重新判讀}}：增益只有 +0.4 到 +0.7 pp 且沒有配對檢定；Mean NED 在每個 τ 都低於純 OCR（0.9360）→ 字元層級其實變差。",
        "τ 越高送審越多、過度修正越多，EM 幾乎不動 → 懷疑 P(Yes) 沒有鑑別力 → Cell 8 檢查校準。",
        "註：0.9360 是 Cell 10 的 Exp 1 在同樣 2,447 個區塊、同樣公式下算出的；Cell 7 本身沒有算基準 NED。",
    ], size=12.5), space=4)


# =====================================================================================  4. Phase 3–4
def part4():
    D.section("4", "Phase 3–4（Cells 8–12）", "校準診斷 → 轉向零 VLM 多軌分歧仲裁",
              ["Cell 8：ECE / AUROC 與 reliability diagram", "取捨決策：放棄 P(Yes) 門檻", "Cell 9–12：去格線、紅章濾除、CTC Top-2", "Phase 1–4 結果總覽"])

    s = S("公式詳解：校準與鑑別指標（Cell 8）", "4", tag="引用", refs=(29, 30, 31, 32),
          notes="把 980 個送 Yes/No 查核的區塊依 P(Yes) 分成 10 個等寬區間。ECE 是各區間「平均信心」與「實際正確率」差距的加權平均；"
                "MCE 是最大差距；Brier 是機率的均方誤差；AUROC 是隨機抽一個 OCR 正確和一個 OCR 錯誤的區塊，前者 P(Yes) 較高的機率（0.5 = 隨機）。"
                "這裡的「正確」y = 1 代表 PaddleOCR 原文字與（行級對齊的）GT 完全相同。")
    rows = [(r"\mathrm{ECE}=\sum_{m=1}^{M}\frac{|B_m|}{n}\,\left|\mathrm{acc}(B_m)-\mathrm{conf}(B_m)\right|", "M = 10 個等寬區間；acc = 區間內 OCR 正確比例；conf = 區間內平均 P(Yes)"),
            (r"\mathrm{MCE}=\max_{m}\ \left|\mathrm{acc}(B_m)-\mathrm{conf}(B_m)\right|", "最差區間的校準落差"),
            (r"\mathrm{Brier}=\frac{1}{n}\sum_{i=1}^{n}(p_i-y_i)^2", "p_i = P(Yes)，y_i ∈ {0, 1}：OCR 是否正確"),
            (r"\mathrm{AUROC}=\Pr\left[p_i>p_j\ |\ y_i=1,\ y_j=0\right]", "0.5 = 無鑑別力；1 = 完美分開正確與錯誤")]
    for i, (tex, desc) in enumerate(rows):
        y = 1.45 + i * 1.2
        eq(s, tex, 0.7, y, fs=19, max_w=6.6)
        text(s, 7.5, y + 0.1, 5.3, 0.8, desc, size=13, anchor="m")
    text(s, 0.55, 6.25, 12.2, 0.6, "Gemini 當時設定的合格線：ECE < 0.08 且 AUROC > 0.82 才代表決策模型的機率可以拿來路由。", size=12.5, color=SLATE)

    s = S("Cell 8 結果：P(Yes) 無法分辨 OCR 對錯", "4", tag="原創", refs=(51,),
          notes="左圖 reliability diagram：藍色長條是各區間的實際正確率，虛線是完美校準，紅色斜線區是落差。"
                "最反常的是 [0.9, 1.0] 區間：模型平均信心 0.92，但這些區塊只有 25.8% 是 OCR 正確的——信心越高反而越常錯。"
                "右圖：綠色（OCR 正確）與橘色（OCR 錯誤）的 P(Yes) 分佈幾乎重疊，橘色甚至更偏右。"
                "AUROC 0.452 < 0.5。可能原因有三個，當時無法分開：(a) 問題定義不清：加寬圖裡有鄰居文字，卻問「是否完全等於」；"
                "(b) FUNSD 行級 vs 詞級的標籤雜訊；(c) 模型本身或 prompt 格式。Phase 5b 的大樣本測試後來顯示：在定義清楚的題目、原生格式下，AUROC 是 0.934。")
    picture(s, IMG / "image-002.png", 0.55, 1.3, 7.9, 3.4, align="l")
    table(s, [["指標", "嚴格比對", "忽略大小寫"], ["ECE", "0.3202", "0.3085"], ["MCE", "0.6619", "0.6558"],
              ["Brier", "0.3706", "0.3649"], ["**AUROC**", "**0.4522**", "0.4497"]],
          8.65, 1.3, 4.15, col_w=[1.35, 1.4, 1.4], size=11.5, row_h=0.42)
    table(s, [["P(Yes) 區間", "n", "平均信心", "實際正確率"], ["[0.7, 0.8]", "184", "0.754", "0.582"],
              ["[0.8, 0.9]", "395", "0.856", "0.491"], ["**[0.9, 1.0]**", "163", "0.920", "**0.258**"]],
          8.65, 3.5, 4.15, col_w=[1.2, 0.7, 1.1, 1.15], size=11, row_h=0.34)
    text(s, 0.55, 5.1, 12.2, 1.8, bullets([
        "980 個區塊；AUROC 0.452 < 0.5（比隨機還差）；最高信心區間只有 25.8% 是 OCR 正確的。",
        "三個可能原因：(a) 題目定義不清——加寬圖有鄰居文字卻問「是否完全等於」；(b) FUNSD 標籤雜訊（F4）；(c) 模型或 prompt 格式（F9）。",
        "{{決策}}：P(Yes) 不能拿來當「OCR 是否出錯」的分類器 → 放棄是非題門檻路由（下一頁）。",
    ], size=13), space=5)

    s = S("取捨決策 #1（Cell 8 之後）：放棄 P(Yes) 門檻", "4", tag="原創＋引用", refs=(51,),
          notes="這是 Phase 1–4 最重要的一次轉向（2026-11-19 23:59，使用者同時重申「堅決不碰 VLM」）。"
                "Gemini 原本建議把 Stage 3 換成 4-bit Qwen3-VL 異質修正器，但這違反零 VLM 的目標。"
                "改成「多軌純 OCR + 分歧觸發」：只有兩條以上的純 OCR 軌道讀出不同結果時，才請決策模型看圖選擇。"
                "這個想法的優點是決策模型不需要從零辨識，只需要做判別式的視覺核對。後來 Phase 5 保留了「多軌 + 只在必要時才問」的精神，"
                "但把觸發條件從「字串不同」改成「約束無法分辨」。")
    for i, (title, col, items) in enumerate([
            ("放棄", SEAL, ["用 P(Yes) ≥ τ 決定要不要修正（AUROC 0.45，校準誤差 0.32）",
                            "在 Stage 3 加入生成式 VLM 修正器（違反「零 VLM」目標）"]),
            ("改成", NAVY, ["多軌純 OCR：原圖 / 去格線 / 去紅章，各自重跑 PaddleOCR",
                            "分歧觸發：所有軌道結果一致 → 直接放行，決策模型 0 次呼叫",
                            "有分歧才出動態選擇題，請決策模型看圖挑選"]),
            ("理由", SLATE, ["P(Yes) 沒有鑑別力，門檻再怎麼調都只是換一種過度修正",
                             "選擇題只需要「看圖比對兩個字串」，比「判斷整行是否完全正確」容易",
                             "PO 單的典型錯誤（格線被讀成 1、紅章蓋字）可以用影像前處理產生不同候選"])]):
        x = 0.55 + i * 4.12
        rect(s, x, 1.45, 3.92, 4.4, fill=LIGHT, radius=0.05)
        text(s, x + 0.2, 1.55, 3.6, 0.5, title, size=18, bold=True, color=col)
        text(s, x + 0.2, 2.15, 3.6, 3.6, bullets(items, size=13.5), space=8)
    text(s, 0.55, 6.1, 12.2, 0.75, "預期（當時）：只在真正有歧義時才呼叫決策模型 → 過度修正下降、延遲下降，而且能修好格線 / 紅章造成的錯字。",
         size=13, color=SLATE)

    s = S("原創架構圖：Phase 4 零 VLM 多軌分歧仲裁（Cells 9–12）", "4", tag="原創＋引用", refs=(33, 34, 35, 18, 51),
          notes="Phase 4 逐步加入三條軌道：Cell 9 / 10 的去格線軌（Track B）、Cell 11 的 HSV 紅章濾除軌（Track C）、Cell 12 的 CTC Top-2 候選。"
                "候選去重後，只有一個唯一字串就直接輸出；有多個時才出動態選擇題（A–D + 雜訊選項）。"
                "紅字是後來找到的問題：重讀用的仍是加寬裁切圖（F2）、Top-2 hook 從未觸發（F1）、原 OCR 永遠放在 A（F6）。")
    picture(s, FIGS / "O2_phase4_pipeline.png", 0.55, 1.3, 12.2, 5.6)

    s = S("Cell 9：去格線 + CLAHE（模擬廠商 PO）", "4", tag="原創＋引用", refs=(33, 34, 51),
          notes="形態學開運算 = 先侵蝕再膨脹：用一條很長的水平（或垂直）結構元素，只有夠長的直線能「撐過」侵蝕，數字筆畫會被消掉，"
                "於是開運算的結果就只剩表格線。把它膨脹一點後在原圖抹白，就去掉了格線。垂直結構元素長度要 ≥ 0.65 倍高度，避免把數字 1 當成格線。"
                "CLAHE 再把淡的手寫筆跡對比拉高。實測：模擬 PO 的 10 個區塊中 8 個進入重讀，只有 1 個有分歧（勾選框那行），決策模型保留原文。"
                "預期：去格線能修掉格線被讀成 1 / | 的錯誤。實際：這張合成 PO 太乾淨，純 OCR 已經全對，看不出效果。")
    eq(s, r"A\circ S=(A\ominus S)\oplus S", 0.7, 1.45, fs=22)
    text(s, 0.55, 2.15, 6.0, 2.5, bullets([
        "A：反相二值圖（自適應高斯門檻，區塊 25、C = 10）",
        "S：水平 1 × 0.35W 或垂直 0.65H × 1 的直線結構元素；⊖ 侵蝕、⊕ 膨脹",
        "開運算只留下比 S 長的直線 → 膨脹 3×3 後在原圖抹白",
        "CLAHE：clip 2.5、8×8 區塊；整張先放大 2.5 倍（bicubic）",
    ], size=12.5), space=4)
    picture(s, FIGS / "D2_cell9_vendor_po.png", 6.75, 1.35, 6.05, 3.0)
    text(s, 6.75, 4.35, 6.05, 0.35, "圖：用 Cell 9 的程式重新產生的模擬 PO（文字緊貼中央格線）", size=11, color=SLATE)
    table(s, [["結果（10 個區塊）", "數值"], ["Tier 1 直接放行", "2"], ["進入去格線重讀", "8"], ["兩軌分歧 → 決策模型", "1（勾選框那行）"],
              ["採用新候選", "0（保留原文，P = 0.564）"], ["耗時", "26.0 秒"]],
          0.55, 4.75, 6.0, col_w=[3.0, 3.0], size=11.5, row_h=0.36)
    text(s, 6.75, 4.85, 6.05, 2.0, bullets([
        "預期：修掉「格線被讀成 1、|」的錯誤。",
        "{{實際}}：這張合成 PO 太乾淨，純 OCR 已經全對 → 無法鑑別；要在 FUNSD 50 頁上量（Cell 10）。",
    ], size=13), space=6)

    s = S("Cell 10 結果：FUNSD 50 頁分歧仲裁", "4", tag="原創", refs=(26, 37, 51),
          notes="和 Cell 7 比，過度修正從 1.17–4.81% 降到 0.52%，這是分歧觸發的功勞。但 CER 從 7.16% 惡化到 8.73%，延遲變成 2.2 倍。"
                "原因在修正樣本中看得很清楚：'HIDN' 被重讀成 140 個字元的頁尾聲明——因為重讀的是左右外擴 1.5 倍行高的加寬圖，把鄰居文字也讀進來（F2）。"
                "另一個訊號：568 次仲裁中 506 次（89%）保留選項 A，而原 OCR 永遠放在 A——這是選項位置偏誤的典型徵兆（F6，Zheng et al. 2024）。")
    table(s, [["指標（2,447 個對齊區塊）", "Exp 1 純 PaddleOCR", "Exp 3 分歧仲裁"],
              ["Numeric EM", "89.33%", "89.55%"], ["Mean NED", "0.9360", "0.9369"], ["**CER**", "7.16%", "{{8.73%}}"],
              ["過度修正率", "0%", "0.52%"], ["決策模型呼叫率", "0%", "22.76%"], ["延遲中位數 / P90（秒/頁）", "42.1 / 63.6", "93.7 / 150.7"]],
          0.55, 1.4, 6.2, col_w=[2.6, 1.8, 1.8], size=11.5, row_h=0.4)
    text(s, 0.55, 4.35, 6.2, 2.5, bullets([
        "分流：2,496 框 → 1,028 進入重讀 → 568 有分歧送決策模型。",
        "決策結果：採用新候選 54、保留原文 506（{{89%}}）、判為雜訊 8。",
        "過度修正 1.17–4.81% → 0.52%：分歧觸發有效。",
        "CER 反而變差、延遲 2.2 倍 → 下一頁的例子說明原因。",
    ], size=12.5), space=4)
    table(s, [["原 OCR", "採用的候選", "GT", "結果"],
              ["'.'", "'K. A. Sparrow'", "'K. A. Sparrow'", "✓"], ["'FRM:'", "'FROM:'", "'FROM:'", "✓"],
              ["'D. . nro'", "'D. J. Landro'", "'D. J. Landro'", "✓"], ["'7'", "'?'", "'?'", "✓"],
              ["'Philip's 66'", "'Phllp's 66'", "'Philip's 66'", "✗ 去線傷到 i"],
              ["'HIDN'", "'THISFACSIMILE…'（140 字）", "'THIS FACSIMILE…'", "✗ 吃進鄰居"]],
          7.0, 1.4, 5.8, col_w=[1.2, 1.95, 1.65, 1.0], size=10.5, row_h=0.42)
    text(s, 7.0, 4.55, 5.8, 2.3, bullets([
        "長度暴增：重讀的是左右外擴 1.5h 的加寬圖 → 把鄰居文字讀進來（{{F2}}）。",
        "細筆畫被去線侵蝕：'i' → 'l'。",
        "89% 判給 A，而原 OCR 永遠在 A → 可能是選項位置偏誤（{{F6}}）。",
    ], size=12.5), space=5)

    s = S("Cell 11：HSV 紅章濾除（台灣紅章 PO）", "4", tag="原創＋引用", refs=(35, 51),
          notes="紅色在 HSV 色相環的兩端，所以要取兩個區間。暗墨保護的想法：紅章蓋在白紙上時 G、B 通道還有 90–150，"
                "但紅章和黑字重疊的地方 G、B 都很低（< 75），這些像素保留，避免數字被抹斷。"
                "實測：1,500 的數量那行被 Track B 修好一部分（POSD → PCSD）；但最關鍵的總金額 $192,750.00 被方形章蓋住，"
                "在 Stage 1 的文字偵測階段根本沒有被框出來——Track C 是在偵測之後的裁切圖上做的，所以永遠救不回來（偵測階段盲區）。"
                "這直接促成 Phase 5 的設計：欄位位置由版面模板提供（ROI），不再依賴偵測器。")
    text(s, 0.55, 1.4, 6.2, 0.4, "紅章遮罩（HSV 雙區間 + 暗墨保護）", size=15, bold=True, color=NAVY)
    eq(s, r"M=\left[H\in[0,12]\cup[165,180]\right]\wedge\left[S\geq45\right]\wedge\left[V\geq40\right]\wedge\left[\max(G,B)\geq75\right]", 0.65, 1.9, fs=16, max_w=6.2)
    text(s, 0.55, 2.55, 6.2, 2.0, bullets([
        "H、S、V：OpenCV HSV（H ∈ [0, 180]）；G、B：RGB 的綠、藍通道",
        "紅章像素比例 ≥ 1.5% 才觸發；遮罩膨脹 3×3 後抹成紙色",
        "接著去格線，再用 2×2 侵蝕把被印泥切斷的筆畫接起來",
    ], size=12.5), space=4)
    picture(s, FIGS / "D3_cell11_stamped_po.png", 6.95, 1.35, 5.85, 2.9)
    text(s, 6.95, 4.25, 5.85, 0.35, "圖：用 Cell 11 的程式重新產生的紅章 PO", size=11, color=SLATE)
    table(s, [["指標", "Exp 1 純 OCR", "Exp 3 三軌仲裁"], ["Numeric EM", "90.00%", "90.00%"], ["NED", "0.9252", "0.9252"], ["CER", "7.48%", "7.48%"]],
          0.55, 4.7, 6.2, col_w=[2.2, 2.0, 2.0], size=11.5, row_h=0.38)
    text(s, 6.95, 4.75, 5.85, 2.1, bullets([
        "Qty 那行：'POSD' → 'PCSD'（Track B 採用，P = 0.654）。",
        "{{總金額 $192,750.00 被章蓋住，偵測階段根本沒框出來}} → 後面所有軌道都救不回來。",
        "→ Phase 5：欄位位置改由版面模板提供（ROI），不再依賴偵測器。",
    ], size=12.5), space=5)

    s = S("Cell 12：CTC Top-2 混淆候選（hook 從未觸發）", "4", tag="原創＋引用", refs=(18, 49, 51),
          notes="想法本身是對的：PaddleOCR 的辨識頭在每個時間步都有完整的字元分佈，只取 argmax 會丟掉「第二名很接近」的資訊。"
                "margin = 第一名機率 − 第二名機率；margin < 0.45 的位置換成第二名，就得到高價值的候選。"
                "但結果是 11 個區塊沒有任何一個混淆字元，連被紅章干擾的 'POSD' 也沒有——在 margin 門檻這麼寬鬆的情況下，這不合理。"
                "後來在 PaddleX 3.7.2 原始碼與最小範例中確認：hook 掛在 instance 上，但 Python 的隱式呼叫 post_op(...) 只會查找類別上的 __call__，"
                "所以 hook 根本沒被呼叫（F1）。而且 pipeline 會依寬高比重排裁切圖，索引也對不上（F1b）。")
    eq(s, r"m_j=p^{(1)}_{t_j}-p^{(2)}_{t_j}<0.45\ \Rightarrow\ \mathrm{replace}\ c_j\ \mathrm{with}\ c^{(2)}_j", 0.7, 1.5, fs=20)
    text(s, 0.55, 2.3, 6.3, 2.2, bullets([
        "p⁽¹⁾、p⁽²⁾：第 j 個輸出字元所在時間步的第一、第二名機率（排除 blank）",
        "取 margin 最小的 1–2 個位置換成第二名 → 候選；再和去格線 / 紅章候選一起去重",
        "預期：抓出 8 / 3、0 / 6、1 / 7、O / 0 這類形近字，不用額外推論",
    ], size=12.5), space=4)
    table(s, [["結果（同一張紅章 PO，11 個區塊）", "數值"], ["偵測到的混淆字元", "{{0}}"], ["送選擇題", "1（Qty 那行，選回原文 P = 0.616）"],
              ["其他", "4 個 Tier 1 放行、6 個唯一候選"]],
          7.1, 1.45, 5.7, col_w=[2.8, 2.9], size=11.5, row_h=0.42)
    text(s, 7.1, 3.35, 5.7, 1.2, "11 個區塊、margin 門檻 0.45（很寬鬆）卻 0 個混淆字元，連受紅章干擾的 'POSD' 都沒有 → 不合理 → 檢查原始碼。", size=12.5, color=SEAL)
    rect(s, 0.55, 4.7, 12.25, 2.15, fill=LIGHT, radius=0.04)
    text(s, 0.75, 4.8, 11.9, 2.0, [
        {"t": "後來確認的原因（F1，詳見「診斷」一節）", "size": 14, "bold": True, "color": NAVY},
        {"t": "hook 寫成 ``post_op.__call__ = types.MethodType(...)``：改的是 instance 屬性；Python 執行 ``post_op(preds)`` 時只查 ``type(post_op).__call__`` → hook 從未執行。", "b": 0, "size": 12.5},
        {"t": "PaddleX 的 OCR pipeline 在辨識前會依寬高比重新排序裁切圖 → 即使 hook 有執行，索引也會對錯區塊（F1b）。", "b": 0, "size": 12.5},
    ])

    s = S("Phase 1–4 結果總覽", "4", tag="原創", refs=(51,),
          notes="把 Phase 1–4 所有數字放在一起看：沒有任何一個實驗在統計上證明「PaddleOCR + 決策模型」優於純 PaddleOCR。"
                "增益都在 +0.2 到 +0.5 個百分點之間，沒有配對檢定；字元層級的指標（NED、CER）反而變差。"
                "但這些實驗也留下三個有用的結論：分歧觸發能壓低過度修正；紅章會讓偵測器漏框；CTC 機率裡有可用的資訊（只是沒拿到）。")
    table(s, [["階段", "資料", "純 PaddleOCR", "加上決策模型", "結論"],
              ["Cell 5", "合成發票 1 頁（6 行）", "NED 0.9884、Num-EM 100%", "完全相同", "太簡單，無法鑑別"],
              ["Cell 6–7", "FUNSD 50 頁，是非題門檻 τ", "Num-EM 89.33%、NED 0.9360", "τ = 0.60：89.84%、NED {{0.9317}}", "EM +0.5 pp，但每個 τ 的 NED 都較低"],
              ["Cell 8", "980 個是非題區塊", "—", "ECE 0.320、{{AUROC 0.452}}", "P(Yes) 無法分辨對錯"],
              ["Cell 9", "模擬 PO（格線）", "全對", "全對", "無法鑑別"],
              ["Cell 10", "FUNSD 50 頁，分歧仲裁", "EM 89.33%、CER 7.16%", "EM 89.55%、{{CER 8.73%}}", "增益很小、CER 變差、延遲 2.2 倍"],
              ["Cell 11", "紅章 PO 1 頁", "Num-EM 90%", "90%", "被章蓋住的總金額沒被偵測到"],
              ["Cell 12", "紅章 PO，CTC Top-2", "—", "0 個混淆字元", "hook 實際上沒有生效（F1）"]],
          0.55, 1.4, 12.2, col_w=[1.1, 2.6, 2.7, 2.7, 3.1], size=11.5, row_h=0.56)
    text(s, 0.55, 6.05, 12.2, 0.8, "總結：Phase 1–4 沒有統計上可證明的增益；但留下三個有用的觀察：分歧觸發能壓低過度修正、紅章會讓偵測器漏框、CTC 機率裡有可用的資訊。",
         size=13, color=NAVY, bold=True)


# =====================================================================================  5. 診斷
def part5():
    D.section("5", "診斷與轉向", "用原始碼、最小範例與資料分析找出 F1–F9，決定 Phase 5 的設計",
              ["F1–F9 缺陷總表", "F1：Python special method lookup 與 PaddleX 原始碼", "F2–F4：加寬裁切、問題定義、標籤雜訊", "根據診斷：放棄什麼、改成什麼"])

    s = S("缺陷總表 F1–F9（依影響程度排序）", "5", tag="原創", refs=(49, 50, 37, 2),
          notes="F1–F8 在 2026-11-20 診斷，F9 在 2026-11-21 讀模型卡後發現。每一項都附上證據；"
                "其中 F1 用 PaddleX 3.7.2 的原始碼與最小範例重現確認，F9 用模型卡附的 shim 程式逐字比對確認。")
    table(s, [["#", "問題", "證據", "Phase 5 的修正"],
              ["F1", "Cell 12 的 CTC hook 從未觸發；pipeline 會重排裁切圖", "11 區塊 0 混淆；predictor.py:183、pipeline.py:465", "hook 掛在類別上 + 自己做 ROI rec-only + 自我檢查"],
              ["F2", "重讀用的是加寬裁切圖，把鄰居文字讀進來", "55% 重讀有分歧；'HIDN' → 140 字；CER 7.16 → 8.73%", "所有重讀都用緊貼 ROI + 只辨識"],
              ["F3", "是非題定義不清（圖裡有鄰居卻問「完全等於」）", "AUROC 0.45", "只在緊貼特寫上出選擇題 / 驗證題"],
              ["F4", "FUNSD 行級 vs 詞級的標籤雜訊", "55% 被標成錯，但 CER 只有 7%", "可控 GT 的目標領域基準集"],
              ["F5", "指標問題：Numeric EM 是存在判斷；沒有檢定；沒量人工介入", "差距 +0.2 到 +0.5 pp", "欄位完全比對 + McNemar + bootstrap + SGR"],
              ["F6", "選項位置偏誤：原 OCR 永遠在 A", "Cell 10 有 89% 判給 A", "循環排列取平均；保留原順序當消融"],
              ["F7", "資料不符目標領域（FUNSD = 英文菸草表單）", "合成 PO 純 OCR 已 90–100%", "140 頁台灣 PO（紅章、格線、MNIST 手寫、退化）"],
              ["F8", "延遲：整頁 det+rec 重跑；每次附整頁縮圖", "42 → 94 秒/頁", "rec-only、去重、只送特寫"],
              ["F9", "決策模型的 prompt 不是訓練格式", "模型卡 serve_config.json、shim", "原生 one-way 讀法；舊格式保留為消融"]],
          0.55, 1.35, 12.2, col_w=[0.5, 3.9, 3.9, 3.9], size=11, row_h=0.5)

    s = S("F1 深入：為什麼 instance 上的 __call__ 不會被呼叫", "5", tag="原創＋引用", refs=(49, 50),
          notes="Python 的隱式特殊方法呼叫（例如 obj(...) 會呼叫 __call__）只會在「型別」上查找，不看 instance 的 __dict__。"
                "這是語言參考 §3.3.12 明文規定的行為，目的是效率與一致性。所以 Cell 12 的那行指定雖然沒有報錯（也印出「成功掛載」），"
                "但實際呼叫時走的是類別上的原始 __call__。本機最小範例：instance patch 回傳 'orig'，class patch 回傳 'HOOKED'。"
                "PaddleX 3.7.2 的 TextRecRunnerPredictor.process 在 predictor.py 第 183 行用的就是 self.post_op(...)，所以確認被繞過。"
                "修正：把 hook 掛在類別上，並用一個只有在我們呼叫 rec-only 時才不是 None 的 buffer 控制是否記錄；"
                "再用擷取到的機率重新貪婪解碼，必須和 PaddleOCR 回傳的字串 100% 相同（88/88，batch 1 / 8 / 32 都一樣）。")
    code1 = ["class Op:", "    def __call__(self, x): return 'orig'", "", "op = Op()", "op.__call__ = lambda x: 'HOOKED'   # instance", "op(1)            # → 'orig'  （hook 被繞過）",
             "", "Op.__call__ = lambda self, x: 'HOOKED'  # class", "op(1)            # → 'HOOKED'"]
    rect(s, 0.55, 1.4, 6.1, 3.3, fill="1E293B", radius=0.04)
    text(s, 0.75, 1.5, 5.8, 3.1, [{"t": ln or " ", "size": 13, "color": "E2E8F0", "name": MONO, "space": 1} for ln in code1])
    code2 = ["cls = type(self.post_op)", "cls._p5_orig_call = cls.__call__", "def hooked(op_self, pred, *a, **k):",
             "    buf = getattr(op_self, '_p5_buffer', None)", "    if buf is not None:", "        buf.append(np.array(pred[0]))",
             "    return cls._p5_orig_call(op_self, pred, *a, **k)", "cls.__call__ = hooked"]
    rect(s, 6.85, 1.4, 5.95, 3.3, fill="1E293B", radius=0.04)
    text(s, 7.05, 1.5, 5.7, 3.1, [{"t": "# Phase 5 的修正（cell_03_ocr.py）", "size": 12, "color": "9AE6B4", "name": MONO, "space": 1}] +
         [{"t": ln, "size": 12, "color": "E2E8F0", "name": MONO, "space": 1} for ln in code2])
    text(s, 0.55, 4.95, 12.2, 1.9, bullets([
        "語言規則：隱式呼叫 ``obj(...)`` 只查 ``type(obj).__call__``，不看 instance 屬性（Python 語言參考 §3.3.12）。",
        "PaddleX 3.7.2：``predictor.py:183`` 呼叫 ``self.post_op(batch_preds, …)`` → instance hook 被繞過；``pipeline.py:465–476`` 依寬高比排序裁切圖 → 索引錯位（F1b）。",
        "驗證：用擷取到的 P 重新貪婪解碼，與 PaddleOCR 輸出 {{88/88}} 完全相同（batch 1 / 8 / 32）。",
    ], size=12.5), space=5)

    s = S("根據 Phase 1–4 的結果：放棄什麼、改成什麼", "5", tag="原創", refs=(37, 39, 41, 42),
          notes="這張表是 Phase 5 設計的直接來源。每一列左邊是 Phase 1–4 的做法，中間是 Phase 5 的做法，右邊是依據（哪一個證據或缺陷）。"
                "整體原則：先把「辨識」本身量準（欄位 ROI 由模板提供），再把便宜而且可靠的資訊（多軌一致性、CTC 機率、領域約束）用到極限，"
                "最後才讓決策模型處理剩下真正需要看圖的情況，並用選擇性預測量人工介入。")
    table(s, [["Phase 1–4 的做法（放棄）", "Phase 5 的做法（採用）", "依據"],
              ["整頁偵測後才處理，蓋章的數字可能沒被框到", "欄位 ROI 由版面模板提供，直接裁切", "Cell 11 偵測盲區；把辨識本身獨立出來量"],
              ["在加寬圖上重跑 det + rec", "緊貼 ROI 上只跑辨識（rec-only），4 條 TTA 軌道", "F2：吃進鄰居、CER 變差"],
              ["instance hook 取 Top-2", "類別層級 hook + 限定字元集解碼 + N-best", "F1：hook 沒觸發；PO 欄位字元集已知"],
              ["P(Yes) 門檻決定是否修正", "領域約束求解器（算術、檢核碼、主檔）先決定", "F3：AUROC 0.45；PO 有強烈的內部結構"],
              ["每個分歧都問決策模型；原 OCR 放在 A", "只問約束鎖不住的欄位；循環排列去偏", "F6：89% 判給 A"],
              ["自訂 prompt、附整頁縮圖", "原生 one-way 格式、只送緊貼特寫", "F9；縮圖對字元判別沒幫助、延遲高"],
              ["FUNSD + Numeric EM，無檢定", "台灣 PO 基準集 + 欄位完全比對 + McNemar / bootstrap", "F4、F5、F7"],
              ["沒有量人工介入", "選擇性預測（SGR）：保證錯誤率 ≤ α 下的每頁人工欄位數", "目標本身就是「人工介入逼近 0」"]],
          0.55, 1.35, 12.2, col_w=[4.0, 4.6, 3.6], size=11.5, row_h=0.6)


# =====================================================================================  6. Phase 5 方法
def part6():
    D.section("6", "Phase 5 方法（原創）", "目標領域基準集、消融 E1–E5、約束求解、選擇性預測",
              ["完整系統架構與消融設計（含預期）", "合成台灣 PO 基準集", "TTA 軌道、修正版 CTC hook、限定字元集 + N-best", "約束 MAP 求解器、E5 呼叫政策、去偏", "選擇性預測（SGR）與統計檢定"])

    s = S("原創架構圖：Phase 5 完整系統（E1–E5 + 選擇性閘門）", "6", tag="原創", refs=(14, 2, 39),
          notes="上排：兩條 PaddleOCR 路徑。整頁 OCR（E1）依中心點把文字行指派到欄位；欄位 ROI 緊貼裁切後做 4 條影像軌道，"
                "全部只跑辨識模型，類別層級 hook 拿到每軌的 CTC 機率矩陣。E1b 是 T0 原圖那一軌的文字，是最強的純 OCR 基準（同樣知道版面）。"
                "E2 是 4 軌 + 整頁的多數決；E3 用限定字元集與 N-best 擴充候選並計算證據分數。"
                "下排：約束 MAP 求解器（E4）用算術、檢核碼、主檔挑出一致的組合或推導缺漏的值；決策模型（E5）只處理約束鎖不住的欄位；"
                "最後的選擇性閘門依信心分數決定自動接受或送人工。")
    picture(s, FIGS / "O3_phase5_system.png", 0.55, 1.3, 12.2, 5.6)

    s = S("消融設計 E1–E5 與事前預期", "6", tag="原創",
          notes="所有系統用同一份基準集、同一個 PaddleOCR 模型（PP-OCRv6 medium），每一個系統只比前一個多一個元件，"
                "所以兩兩配對比較就能看出每個元件的貢獻。「事前預期」是跑之前寫下的假設；實際結果在第 7–8 節，最後的總結會逐條對照。"
                "E5 的預期來自 Cell 9 的損益平衡模擬：決策模型在這些題目上至少要 95% 準確，才會修好的比改壞的多。")
    table(s, [["系統", "內容（比前一個多什麼）", "決策模型", "事前預期"],
              ["E1", "純 PaddleOCR 整頁 det + rec → 依 ROI 指派文字行", "—", "偵測可能合併 / 切開欄位，略差於 E1b"],
              ["**E1b**", "純 PaddleOCR 對 ROI 只辨識一次（最強的純 OCR 基準）", "—", "基準"],
              ["E2", "多數決：整頁 + 4 條 TTA 軌道（原圖 / 去章 / 去章+去格線 / 二值化）", "—", "蓋章欄位明顯提升"],
              ["E3", "E2 + 限定字元集 CTC 解碼 + N-best 候選（證據分數 ev）", "—", "O/0、S/5 類錯誤減少；候選池變大"],
              ["E4", "E3 + 領域約束求解器（Q×P = A、Σ、稅 5%、總計、統編、ERP 料號）", "—", "大幅提升，尤其被章蓋到的數字"],
              ["**E5**", "E4 + H2O-Lightning-4B（只處理約束鎖不住的欄位）", "✓", "決策模型準確率 ≥ 約 95% 才有淨增益；上限 +0.42 pp"]],
          0.55, 1.4, 12.2, col_w=[0.85, 5.6, 1.05, 4.7], size=12, row_h=0.6)
    text(s, 0.55, 5.85, 12.2, 1.0, "前提假設：欄位 ROI 來自版面模板（每家廠商一份模板，或表格結構辨識）→ 單獨量測「辨識」準確率；實際部署時要另外處理版面定位。",
         size=12.5, color=SLATE)

    s = S("原創架構圖：合成台灣 PO 基準集產生器", "6", tag="原創", refs=(27,),
          notes="為什麼要合成：需要大量、有欄位級 GT、而且包含台灣 PO 特有難點的資料；真實 PO 有隱私問題，標註成本高。"
                "產生器依序：版面 → 內容（GT 由規則保證一致）→ 廠商算錯（只在壓力頁，8% 的列，GT 是紙上印的錯數字，系統必須保留它並送人工）"
                "→ 手寫（MNIST 真人數字、藍色原子筆）→ 紅章（圓章、方章，章上有廠商名或日期）→ 掃描 / 傳真退化。固定亂數種子，可以完全重現。")
    picture(s, FIGS / "O6_benchmark_generator.png", 0.55, 1.3, 12.2, 3.1)
    table(s, [["分組", "頁數", "欄位", "被章蓋到", "手寫", "廠商算錯"],
              ["一般頁（po_000–099）", "100", "2,412", "207", "—", "0"],
              ["壓力頁（po_100–139）", "40", "928", "190", "—", "19"],
              ["**全部**", "**140**", "**3,340**", "**397**", "**298（其中 223 未蓋章）**", "**19**"]],
          0.55, 4.55, 7.6, col_w=[2.3, 0.8, 0.9, 1.1, 1.6, 0.9], size=11.5, row_h=0.42)
    text(s, 8.4, 4.55, 4.4, 2.3, bullets([
        "評估時情境互斥：乾淨 2,720、蓋章 397、手寫（未蓋章）223。",
        "欄位：單號、日期、統編、每列料號 / 數量 / 單價 / 金額、小計、稅、總計。",
        "壓力頁 100–108 在調整求解器時看過 → 109–139 另外回報。",
    ], size=12), space=4)

    s = S("基準集範例：一般頁與壓力頁", "6", tag="原創",
          notes="左邊是一般頁 po_047：2 個章、1 列手寫、輕度退化。右邊是壓力頁 po_131：多個章、6 列中 5 列有手寫、重度退化。"
                "紅框是被章蓋到（ROI 與章的重疊比例 ≥ 15%）的欄位，藍框是手寫欄位。後面 E5 修正的例子大多來自這兩頁這類情況。")
    picture(s, FIGS / "S1_page_normal.png", 0.55, 1.3, 6.0, 5.6)
    picture(s, FIGS / "S2_page_stress.png", 6.8, 1.3, 6.0, 5.6)

    s = S("TTA 影像軌道：同一個 ROI 讀四次", "6", tag="原創＋引用", refs=(34, 35, 36),
          notes="每個欄位 ROI 產生四張圖：T0 原圖、T1 去紅章（HSV 雙區間 + 暗墨保護，與 Cell 11 相同原理，但門檻改為紅色比例 ≥ 0.2%）、"
                "T2 再去格線（水平 ≥ 0.5W、垂直 ≥ 0.9H，比 Cell 9 更保守）、T3 Otsu 二值化。四張圖都只跑辨識模型。"
                "沒有紅章或格線時，T1/T2 會和 T0 完全相同，辨識前先用 MD5 去重，每頁從 30 秒降到 17 秒。"
                "圖中三個例子：po_047 的單價 370 被章上的日期干擾，T0 讀成 115.05.09370，去章後 3 被抹掉一部分只剩 70；"
                "po_105 的 51 幾乎被方章蓋住，四軌都讀不出——這種情況只能靠約束推導或決策模型；po_131 的手寫 151，T0 讀成 51，去章後三軌都讀對。")
    picture(s, FIGS / "S3_tta_tracks.png", 0.55, 1.3, 9.2, 5.6, align="l")
    text(s, 9.95, 1.35, 2.85, 0.4, "Otsu 二值化", size=14, bold=True, color=NAVY)
    eq(s, r"t^{*}=\arg\max_{t}\ \omega_0\,\omega_1\,(\mu_0-\mu_1)^2", 9.95, 1.8, fs=15, max_w=2.85)
    text(s, 9.95, 2.45, 2.85, 4.4, bullets([
        "ω₀、ω₁：門檻 t 兩側像素比例；μ₀、μ₁：兩側平均灰階 → 最大化類間變異",
        "T1 去紅章：HSV 紅色區間，且 max(G, B) ≥ 75 才抹（保護被章蓋住的黑字）",
        "T2 去格線：形態學開運算抓長直線（水平 ≥ 0.5W、垂直 ≥ 0.9H）",
        "相同的裁切圖只辨識一次（MD5 去重）：30 → 17 秒/頁",
        "例子顯示每一軌都可能讀錯 → 需要投票、候選池與約束",
    ], size=12), space=4)

    s = S("限定字元集解碼與 N-best 候選", "6", tag="原創", refs=(18,),
          notes="欄位型別決定允許的字元集合：數量只允許數字和千分位逗號；金額多了小數點、$、NT；日期允許 / - .；統編只允許數字；料號允許大寫英數與連字號。"
                "把不合法字元的機率歸零再正規化，章上的中文字、字母 O 都會被壓掉，O 會變成 0、S 變成 5、B 變成 8。"
                "N-best：在 margin 最小的幾個位置產生替換 / 刪除 / 插入候選，分數是相對於最佳路徑的 log 機率變化（≤ 0）。"
                "第一版的錯誤：把「重複字元被合併」的時間步也當成插入點——那一步的第二名通常就是同一個字元，插入後 15 變 155，"
                "而且因為 Δlog p > 0 排在原字串前面；E3 從 96.9% 掉到 71.9%（4 頁冒煙測試）。修正：只在 argmax 是 blank 的時間步插入。")
    table(s, [["欄位型別", "允許字元 𝒜"], ["數量 int", "0–9 ,"], ["金額 money", "0–9 , . $ N T"], ["日期 date", "0–9 / - ."],
              ["統編 taxid", "0–9"], ["料號 / 單號 code", "A–Z 0–9 -"]],
          0.55, 1.4, 4.2, col_w=[1.8, 2.4], size=12, row_h=0.42)
    text(s, 5.05, 1.35, 7.7, 0.4, "限定字元集解碼", size=15, bold=True, color=NAVY)
    eq(s, r"\tilde{p}_t(k)=\frac{p_t(k)\,\mathbf{1}[k\in\mathcal{A}\cup\{\varnothing\}]}{\sum_{k'}p_t(k')\,\mathbf{1}[k'\in\mathcal{A}\cup\{\varnothing\}]},\qquad \hat{y}=\mathfrak{B}\left(\arg\max_k \tilde{p}_t(k)\right)", 5.15, 1.8, fs=17, max_w=7.6)
    text(s, 5.05, 2.75, 7.7, 0.4, "N-best 候選（每軌最多 4 個）", size=15, bold=True, color=NAVY)
    eq(s, r"m_j=\tilde{p}^{(1)}_{t_j}-\tilde{p}^{(2)}_{t_j},\qquad \Delta\log p(u)=\log\tilde{p}^{(2)}_{t_j}-\log\tilde{p}^{(1)}_{t_j}\leq 0", 5.15, 3.2, fs=17, max_w=7.6)
    text(s, 5.05, 3.95, 7.7, 2.9, bullets([
        "替換：第 j 個字元換成第二名；第二名是 blank 時 = 刪除",
        "插入：只在 argmax = blank 的時間步，且第二名機率 > 0.15",
        "取 margin 最小的 4 個編輯，每個產生一個候選；分數 Δlog p 用於證據加權",
        "{{第一版錯誤}}：在「重複字元被合併」的步也插入 → 15 變 155，E3 從 96.9% 掉到 71.9%；修正後回到 96.9%",
    ], size=12.5), space=5)
    text(s, 0.55, 4.25, 4.2, 2.6, bullets([
        "O → 0、S → 5、B → 8：形近字直接被修正",
        "章上的中文字、英文字被壓掉",
        "副作用：章上的日期數字（如 115.05.09）仍是合法字元，會留在候選中",
    ], size=12), space=4)

    s = S("候選證據 ev(v)：把多軌、N-best、整頁 OCR 合成一個分數", "6", tag="原創＋引用", refs=(45, 46),
          notes="E2 是最簡單的多數決：5 票（4 軌 + 整頁），同票時比平均辨識分數。這個想法來自 OCR / 語音辨識的多系統投票（ROVER、consensus voting）。"
                "E3 把投票推廣成連續的證據分數：每一軌限定字元集解碼的結果給 1 票；每一軌的 N-best 候選依 e^{Δlog p} 給 0 到 0.5 票；整頁 OCR 給 0.5 票。"
                "所以「完全一致」時最大證據是 4 + 0.5 = 4.5（程式中的 EV_FULL）。證據占比後來也是求解器 ε_f 與閘門的特徵。")
    text(s, 0.55, 1.4, 12.2, 0.4, "E2：多數決（4 條 TTA 軌道 + 整頁 OCR，共 5 票）", size=15, bold=True, color=NAVY)
    eq(s, r"\hat{v}_{E2}=\arg\max_{v}\ \left(\#\{r:c(\mathrm{raw}_r)=v\},\ \overline{\mathrm{score}}(v)\right)\quad(\mathrm{lexicographic})", 0.7, 1.9, fs=18)
    text(s, 0.55, 2.8, 12.2, 0.4, "E3：證據分數", size=15, bold=True, color=NAVY)
    eq(s, r"ev(v)=\sum_{r=1}^{4}\mathbf{1}[c(\mathrm{con}_r)=v]\ +\ \frac{1}{2}\sum_{r=1}^{4}\sum_{u\in\mathrm{Nbest}_r}e^{\Delta\log p(u)}\,\mathbf{1}[c(u)=v]\ +\ \frac{1}{2}\,\mathbf{1}[c(\mathrm{page})=v]", 0.7, 3.3, fs=18)
    eq(s, r"\hat{v}_{E3}=\arg\max_v\ ev(v),\qquad ev_{\max}=4+0.5=4.5", 0.7, 4.25, fs=18)
    text(s, 0.55, 5.05, 12.2, 1.8, bullets([
        "c(·)：正規化（去空白、千分位、NT$ / $；數值轉最簡十進位，例如 128.50 → 128.5；日期只留數字）",
        "raw_r：第 r 軌 PaddleOCR 原始文字；con_r：限定字元集解碼結果；page：整頁 OCR 指派到這個 ROI 的文字",
        "ev(v) / Σev（證據占比）後來用在求解器的 ε_f，以及選擇性閘門的特徵",
    ], size=12.5), space=4)

    s = S("原創架構圖：領域約束 MAP 求解器（E4）", "6", tag="原創", refs=(47, 48),
          notes="求解器把每個欄位的候選與證據轉成代價（負對數機率），再找一組讓總代價最小、同時盡量滿足約束的值。"
                "格式欄位（單號、日期、統編、料號）各自獨立處理；明細列與合計彼此耦合，用 beam search 搜尋。"
                "關鍵設計：一定保留「各取第一名但違反約束」的假設（代價 + λ），這樣廠商自己算錯時，系統會保留紙上印的數字並標記違反，"
                "而不是默默把它改成算出來的值。")
    picture(s, FIGS / "O4_solver.png", 0.55, 1.3, 12.2, 5.0)
    text(s, 0.55, 6.4, 12.2, 0.5, "輸出的旗標（derived、row_ok、doc_ok、fmt_ok、ambiguous）是 E5 呼叫政策與選擇性閘門的輸入。", size=12, color=SLATE)

    s = S("公式詳解：約束 MAP 目標函數與參數", "6", tag="原創", refs=(47, 48),
          notes="這是一個加權的約束滿足問題，用 MAP（最大後驗）的形式寫：最小化所有欄位的負對數機率，加上每條違反約束的懲罰 λ。"
                "觀察值的機率正比於證據；推導值（候選池裡沒有、由約束算出來的值）的機率是 ε_f。"
                "ε_f 依 OCR 一致度調整：四軌都讀到同一個值時 share 接近 1、ε_f ≈ 0.002、推導代價 ≈ 6.2，很貴；"
                "只有一軌讀得出來時 share 低、ε_f 接近 0.2、推導代價 ≈ 1.6，便宜。"
                "λ = 6 讓「違反一條約束」的代價和「推導一個值」相當，避免求解器靠把所有值都改成推導值來滿足約束。"
                "這兩個參數是看過壓力頁 100–108 的失敗後調整的，所以 109–139 頁另外回報。")
    eq(s, r"\hat{\mathbf{v}}=\arg\min_{\mathbf{v}}\ \sum_{k}-\log P_k(v_k)\ +\ \lambda\cdot\#\mathrm{violations}(\mathbf{v}),\qquad \lambda=6", 0.7, 1.4, fs=20)
    eq(s, r"P_k(v)=(1-\varepsilon_f)\,\frac{ev(v)}{\sum_u ev(u)}\ \ (\mathrm{observed}),\qquad P_k(v)=\varepsilon_f\ \ (\mathrm{derived})", 0.7, 2.2, fs=20)
    eq(s, r"\varepsilon_f=0.002+0.2\left(1-\frac{ev_{top}}{\max\left(\sum_u ev(u),\ 4.5\right)}\right)", 0.7, 3.0, fs=20)
    text(s, 0.55, 3.95, 6.2, 2.9, [
        {"t": "約束（台灣 PO）", "size": 14, "bold": True, "color": NAVY},
        {"t": "每列：|q·p − a| ≤ 0.5（金額四捨五入到整數）", "b": 0, "size": 12.5},
        {"t": "小計 S = Σ a；稅 T = round_half_up(0.05·S)；總計 G = S + T", "b": 0, "size": 12.5},
        {"t": "統一編號檢核碼（下一頁）；日期合法；單號 PO-dddd-ddddd", "b": 0, "size": 12.5},
        {"t": "料號 ∈ ERP 主檔（不在 → 編輯距離 ≤ 2 的最近料號，標為推導值）", "b": 0, "size": 12.5},
    ])
    text(s, 7.0, 3.95, 5.8, 2.9, [
        {"t": "參數的直觀意義", "size": 14, "bold": True, "color": NAVY},
        {"t": "全票一致：ε_f ≈ 0.002 → −log ε_f ≈ 6.2（推導很貴）", "b": 0, "size": 12.5},
        {"t": "只有一軌讀得出：ε_f ≈ 0.16 → −log ε_f ≈ 1.8（推導便宜）", "b": 0, "size": 12.5},
        {"t": "λ = 6：違反一條約束 ≈ 推導一個高信心值的代價", "b": 0, "size": 12.5},
        {"t": "搜尋：每列保留 5 個假設 + 「違反」假設；列之間 beam 寬 32", "b": 0, "size": 12.5},
    ])

    s = S("領域規則：統一編號檢核碼與營業稅 5%", "6", tag="引用", refs=(47, 48),
          notes="統一編號 8 碼，權重 1,2,1,2,1,2,4,1。每一位乘上權重後，把乘積的各位數相加（例如 7×2 = 14 → 1 + 4 = 5），"
                "全部加總後能被 5 整除就合法。財政部在 2021 年底公告把「可被 10 整除」放寬成「可被 5 整除」，以擴充號碼。"
                "第 7 位是 7 時，乘積 28 的位數和 10 可以算成 1 或 0（也就是總和 +1 也合法）。"
                "營業稅：加值型營業稅稅率 5%，本研究的 PO 以四捨五入到整數計算稅額。這兩條規則都是公開的法規 / 規格，不是原創。")
    eq(s, r"\sum_{i=1}^{8}\mathrm{digitsum}(d_i\,w_i)\equiv 0\ \ (\mathrm{mod}\ 5),\qquad w=(1,2,1,2,1,2,4,1)", 0.7, 1.45, fs=20)
    text(s, 0.55, 2.4, 7.3, 0.4, "若 d₇ = 7：總和 + 1 也算合法（28 → 2 + 8 = 10，可記為 1 或 0）", size=12.5, color=SLATE)
    table(s, [["位", "1", "2", "3", "4", "5", "6", "7", "8"],
              ["數字 dᵢ（po_131 統編 37552654）", "3", "7", "5", "5", "2", "6", "5", "4"],
              ["權重 wᵢ", "1", "2", "1", "2", "1", "2", "4", "1"],
              ["乘積", "3", "14", "5", "10", "2", "12", "20", "4"],
              ["位數和", "3", "5", "5", "1", "2", "3", "2", "4"]],
          0.55, 2.85, 7.3, col_w=[2.9] + [0.55] * 8, size=12, row_h=0.42)
    text(s, 0.55, 5.1, 7.3, 0.5, "總和 = 3+5+5+1+2+3+2+4 = {{25}}，25 mod 5 = 0 → 合法", size=14)
    text(s, 8.1, 2.85, 4.7, 0.4, "營業稅（5%）", size=15, bold=True, color=NAVY)
    eq(s, r"T=\mathrm{round\_half\_up}(0.05\,S),\qquad G=S+T", 8.2, 3.3, fs=17, max_w=4.6)
    text(s, 8.1, 3.95, 4.7, 2.9, bullets([
        "po_131：S = 2,290,477 → 0.05·S = 114,523.85 → T = 114,524；G = 2,405,001（與頁面一致）",
        "統編檢核能修「讀錯一位」的錯誤，也能否決看起來合理的錯誤候選",
        "稅與總計讓被章蓋住的合計欄可以由明細推導回來",
    ], size=12.5), space=5)

    s = S("求解器的失敗模式（壓力頁 100–108）與修正", "6", tag="原創",
          notes="第一版求解器在一般頁表現很好，但加入壓力頁後在 100–108 頁發現兩個失敗模式。"
                "(1) 每列只保留前 6 個假設，推導值假設很多時，「保留觀察值但違反約束」那個假設被擠出去，於是廠商算錯的金額被默默改成算出來的值——"
                "這違反了 GT 定義（紙上印什麼就是什麼），而且讓本該送人工的欄位被自動接受。"
                "(2) 推導值代價固定是 −log 0.05 ≈ 3.0，太便宜，造成連鎖推導：讀得很清楚的小計 / 總計也被改掉。"
                "修正後加了回歸測試；因為修正時看過 100–108，壓力頁的結果把 109–139 分開回報（E1b 89.81% → E4 98.62%，100–108 是 88.61% → 98.02%，看不出過度擬合）。"
                "算術解析度：51 × 756.09 = 38,560.59、51 × 756.10 = 38,561.1，四捨五入都是 38,561，所以由金額 ÷ 數量推出來的單價只是猜測，一定要驗證。")
    for i, (title, prob, fix) in enumerate([
            ("失敗模式 1：廠商算錯被默默改掉", "每列只留前 6 個假設，「保留觀察值但違反約束」被推導值假設擠掉 → 印錯的金額被改成算出來的值，而且不會送人工。",
             "一定保留「各取第一名、違反約束」的假設（代價 +λ）；違反的列交給閘門送人工。"),
            ("失敗模式 2：連鎖推導", "推導代價固定 −log 0.05 ≈ 3.0，太便宜 → 讀得很清楚的小計 / 總計也被改成推導值。",
             "ε_f 依 OCR 一致度調整（0.002–0.2）；加入「金額 ÷ 數量」推導單價。")]):
        x = 0.55 + i * 6.15
        rect(s, x, 1.4, 5.95, 2.95, fill=LIGHT, radius=0.05)
        text(s, x + 0.2, 1.5, 5.6, 2.8, [{"t": title, "size": 15, "bold": True, "color": SEAL},
                                         {"t": "問題：" + prob, "size": 12.5, "space": 8},
                                         {"t": "修正：" + fix, "size": 12.5, "color": NAVY}])
    text(s, 0.55, 4.55, 12.2, 0.4, "算術本身的解析度上限 → 推導出的單價一定要驗證", size=15, bold=True, color=NAVY)
    eq(s, r"51\times756.09=38{,}560.59\ \rightarrow\ 38{,}561\qquad 51\times756.10=38{,}561.10\ \rightarrow\ 38{,}561", 0.7, 5.05, fs=20)
    text(s, 0.55, 5.8, 12.2, 1.05, bullets([
        "兩個單價都滿足 |q·p − a| ≤ 0.5 → 由金額 ÷ 數量推回來的單價只是「其中一個可能」→ 交給決策模型的驗證題或人工。",
        "因為修正時看過 100–108 頁，結果把沒看過的 109–139 頁分開回報（E1b 89.81% → E4 98.62%）。",
    ], size=12.5), space=4)

    s = S("原創架構圖：E5 決策模型呼叫政策", "6", tag="原創", refs=(2,),
          notes="決策模型只在兩種情況被問：(a) 同一列有推導值——算術成立不代表這些值正確（例如數量少讀一位，求解器就推一個奇怪的單價讓算術成立）；"
                "(b) 格式欄位有歧義，而且第二名合法候選的證據至少是第一名的一半。"
                "不問的情況：違反約束的列（多半是廠商自己算錯，應該送人工，由閘門處理）、推導值本身（由後面的驗證題處理）。"
                "選擇題選出的值會被「釘住」（當成 4.5 票全票一致），然後整頁重新求解——決策模型負責看圖，求解器負責算術。"
                "重新求解後如果某欄還是推導值，就出一題是非題驗證；p_yes < 0.5 就改回最佳的觀察候選。"
                "這個政策是看過 mock 決策模型「問了哪些欄位」的分布後收斂的：第一版 259 次呼叫中 115 次是 E4 已經 100% 正確的格式欄位、45 次是廠商算錯的列，只會增加風險。")
    picture(s, FIGS / "O5_e5_policy.png", 0.55, 1.3, 12.2, 4.5)
    text(s, 0.55, 5.95, 12.2, 0.9, bullets([
        "第一版政策：259 次呼叫中 115 次是 E4 已 100% 正確的格式欄位、45 次是廠商算錯的列 → 只會增加風險 → 收斂成上圖。",
    ], size=12.5))

    s = S("公式詳解：循環排列去偏（選項位置偏誤）", "6", tag="原創＋引用", refs=(37, 38, 2),
          notes="LLM 做選擇題時常偏好某個位置（例如 A），和內容無關。Zheng et al. (ICLR 2024) 系統性地記錄了這個現象；"
                "Phase 1–4 的 Cell 10 有 89% 判給 A，而原 OCR 永遠在 A，所以無法分辨是真的判斷還是位置偏誤。"
                "做法：n 個選項做 n 種循環排列（A 位置輪流放每個選項），每種排列各讀一次，把機率對應回原選項後取平均。"
                "如果模型對位置 A 有固定偏好 b，平均後每個選項都恰好在 A 出現一次，偏好被平均掉。代價是 n 倍的前向傳播（3 個選項 = 3 次）。"
                "「原順序」（只讀第一種排列）保留為消融組 E5_nodebias。")
    eq(s, r"\pi_s(j)=(j+s)\ \mathrm{mod}\ n,\quad s=0,\dots,n-1", 0.7, 1.45, fs=20)
    eq(s, r"\bar{p}(o)=\frac{1}{n}\sum_{s=0}^{n-1}p_{\pi_s}(o),\qquad \hat{o}=\arg\max_o\ \bar{p}(o)", 0.7, 2.2, fs=20)
    text(s, 0.55, 3.35, 6.3, 3.5, bullets([
        "o：選項（候選值）；π_s：第 s 種循環排列；p_π(o)：在排列 π 下，o 所在標籤的機率",
        "每個選項恰好在每個位置出現一次 → 對位置的固定偏好被平均掉",
        "代價：n 倍前向傳播（3 個選項 = 3 次）",
        "消融：E5_nodebias 只讀第一種排列（E4 的選擇放在 A）",
    ], size=13), space=6)
    table(s, [["排列", "A", "B", "C"], ["s = 0（原順序）", "274", "2743", "2274"], ["s = 1", "2743", "2274", "274"], ["s = 2", "2274", "274", "2743"]],
          7.15, 1.45, 5.65, col_w=[1.85, 1.25, 1.3, 1.25], size=12.5, row_h=0.45)
    text(s, 7.15, 3.4, 5.65, 3.45, bullets([
        "例：po_047 第 4 列數量，選項 = {274（E4）, 2743, 2274}",
        "三次讀出對應回原選項後平均：p_avg = 0.05 / {{0.90}} / 0.05 → 選 2743（正確）",
        "Cell 10 的 89% 判給 A → 無法分辨是判斷還是偏誤；Phase 5 用這個設計把兩者分開",
    ], size=12.5), space=5)

    s = S("公式詳解：選擇性預測與 SGR 風險保證", "6", tag="原創＋引用", refs=(39, 40, 43, 44, 54),
          notes="把「人工介入」定義成選擇性預測問題：每個欄位有信心分數 κ，κ ≥ θ 自動接受，其餘送人工。"
                "覆蓋率 φ 是自動接受的比例，選擇性風險 R 是被接受的欄位中錯誤的比例。"
                "SGR（Geifman & El-Yaniv 2017）在校準集上找最大的接受數 m*，使 Clopper–Pearson 單側上界 ≤ α；"
                "因為二分搜尋做了 k 次檢定，用 Bonferroni 把 δ 分成 δ/k。這樣得到的門檻有「真實風險 ≤ α 的機率 ≥ 1 − δ」的保證（在校準集與測試集同分佈的前提下）。"
                "信心分數：E1/E1b 用 PaddleOCR 的辨識分數；E2–E5 用 logistic regression 把可用的特徵（投票占比、margin、約束旗標、決策模型信心）合成一個分數，只在校準集上擬合。"
                "最後一條是重要的限制：要以 95% 信心保證 α = 0.5%，即使 0 錯誤也需要約 1,060 個被接受的校準欄位；本研究校準集 1,680 欄位，但 E4 仍有少量錯誤，所以 α = 0.5% 時所有系統的覆蓋率都是 0。")
    rows = [(r"\phi(\theta)=\frac{1}{N}\sum_i\mathbf{1}[\kappa_i\geq\theta],\qquad R(\theta)=\frac{\sum_i\mathbf{1}[\kappa_i\geq\theta]\,\mathbf{1}[\hat{y}_i\neq y_i]}{\sum_i\mathbf{1}[\kappa_i\geq\theta]}", "覆蓋率 φ（自動接受比例）；選擇性風險 R（被接受欄位的錯誤率）"),
            (r"U(e,m,\delta)=F^{-1}_{\mathrm{Beta}}(1-\delta;\ e+1,\ m-e)", "Clopper–Pearson 單側上界：m 個接受中有 e 個錯"),
            (r"m^{*}=\max\{m:\ U(e_m,m,\delta/k)\leq\alpha\},\quad k=\lceil\log_2 N\rceil", "SGR：二分搜尋 + Bonferroni（δ/k）"),
            (r"\kappa=\sigma(w^{\top}z+b)", "logistic 信心分數；z = 投票占比、margin、旗標、決策模型信心…"),
            (r"m_{\min}\approx\frac{\ln(k/\delta)}{\alpha}", "0 錯誤時需要的最少接受數：α = 1% 約 530；α = 0.5% 約 1,060")]
    for i, (tex, desc) in enumerate(rows):
        y = 1.4 + i * 1.08
        eq(s, tex, 0.7, y, fs=16, max_w=7.4)
        text(s, 8.35, y + 0.05, 4.45, 0.9, desc, size=12.5, anchor="m")

    s = S("公式詳解：McNemar 精確檢定與以頁為單位的 bootstrap", "6", tag="引用", refs=(41, 42),
          notes="兩個系統在同一批欄位上比較，是配對資料，不能用兩個獨立比例的檢定。McNemar 只看「意見不同」的欄位："
                "b = 基準錯、新系統對（修好），c = 基準對、新系統錯（改壞）。虛無假設下兩者機率相等，所以 b 在 b + c 次中服從 Bin(b+c, ½)；"
                "精確 p 值是雙尾機率。例：E4 → E5（native）b = 14、c = 1，p = 2·(C(15,0) + C(15,1)) / 2¹⁵ = 32/32768 = 9.8 × 10⁻⁴。"
                "準確率差異的信賴區間用 bootstrap，但同一頁的欄位彼此相關（同一張圖的模糊、同一列的算術），所以以「頁」為單位重抽 2,000 次。")
    table(s, [["", "新系統對", "新系統錯"], ["基準對", "a", "c（改壞）"], ["基準錯", "b（修好）", "d"]],
          0.55, 1.45, 4.6, col_w=[1.4, 1.6, 1.6], size=13, row_h=0.5)
    eq(s, r"p=2\cdot\Pr\left[X\leq\min(b,c)\right],\qquad X\sim\mathrm{Bin}\left(b+c,\ \frac{1}{2}\right)", 5.5, 1.5, fs=20, max_w=7.3)
    eq(s, r"b=14,\ c=1:\quad p=2\cdot\frac{\binom{15}{0}+\binom{15}{1}}{2^{15}}=\frac{32}{32768}=9.8\times10^{-4}", 5.5, 2.4, fs=19, max_w=7.3)
    text(s, 0.55, 3.35, 12.2, 0.4, "以頁為單位的 bootstrap（2,000 次）", size=15, bold=True, color=NAVY)
    eq(s, r"\Delta\mathrm{Acc}^{*(r)}=\frac{\sum_{p\in P^{*(r)}}\sum_{i\in p}(\mathbf{1}[\hat{y}^{B}_i=y_i]-\mathbf{1}[\hat{y}^{A}_i=y_i])}{\sum_{p\in P^{*(r)}}|p|},\qquad \mathrm{CI}_{95\%}=\left[q_{2.5\%},\ q_{97.5\%}\right]", 0.7, 3.85, fs=18)
    text(s, 0.55, 4.85, 12.2, 2.0, bullets([
        "P*⁽ʳ⁾：第 r 次從 140 頁中「有放回」抽出的 140 頁；|p|：該頁欄位數；A = 基準、B = 新系統",
        "為什麼以頁為單位：同一頁的欄位共享模糊程度、章的位置與算術關係，不是獨立樣本",
        "判定「顯著優於」：McNemar p < 0.05，且 ΔAcc 的 95% CI 下限 > 0",
    ], size=12.5), space=5)

    s = S("原創架構圖：評估流程（校準 / 測試分割）", "6", tag="原創", refs=(39, 41, 42),
          notes="偶數頁（70 頁）是校準集，只用來擬合 logistic 信心分數與用 SGR 定門檻；奇數頁（70 頁）是測試集，所有人工介入的數字都只在測試集回報。"
                "準確率與配對檢定用全部 140 頁（不需要擬合任何東西）。另外回報沒參與調參的壓力頁 109–139，以及廠商算錯的 19 個欄位。")
    picture(s, FIGS / "O7_eval_protocol.png", 0.55, 1.3, 12.2, 4.3)
    text(s, 0.55, 5.8, 12.2, 1.05, bullets([
        "兩個集合都包含一般頁與壓力頁；門檻只在校準集決定，測試集的數字才是「部署時預期會看到的」。",
    ], size=12.5))

    s = S("實驗環境、執行時間與遇到的問題", "6", tag="原創", refs=(57,),
          notes="Phase 1–4 在 Colab T4；Phase 5 在本機。本機 Python 3.14 在 PyPI 上沒有 paddlepaddle wheel，所以用 uv 建立隔離的 Python 3.12 環境。"
                "RTX 5060 Ti 是 Blackwell（sm_120），需要 CUDA 12.8 以上的 PyTorch，最後用 cu130 版。網路不穩時改用單連線、自動續傳、下載後驗 sha256。"
                "E1–E4 的時間：單一程序實測整頁 OCR 約 35 秒 + ROI 軌道約 17 秒；批次多程序並行時（CPU 互相競爭）平均 58 + 36 秒。")
    table(s, [["項目", "Phase 1–4", "Phase 5 / 5b"],
              ["硬體", "Google Colab，Tesla T4 16 GB", "Core Ultra 5 125H（AVX2）、RAM 31.5 GB、RTX 5060 Ti 16 GB（sm_120）"],
              ["軟體", "PaddleOCR 3.x、transformers（Colab）", "Python 3.12、paddleocr 3.7.0 / paddlex 3.7.2、torch 2.14.1+cu130、transformers 5.23"],
              ["OCR 模型", "PP-OCRv6_medium det + rec、文字行方向分類", "PP-OCRv6_medium det + rec（Phase 5 不用方向分類）"],
              ["決策模型", "H2O-Lightning-4B fp16，PyTorch 參考核心（約 1.5 秒/次）", "bf16；GPU 0.23 秒/次、CPU 約 36 秒/次"],
              ["E1–E4 時間", "—", "單一程序：整頁 OCR 約 35 s + 軌道 17 s + 求解 5 ms／頁"]],
          0.55, 1.4, 12.2, col_w=[1.6, 4.4, 6.2], size=11.5, row_h=0.55)
    text(s, 0.55, 4.95, 12.2, 1.9, bullets([
        "Python 3.14 沒有 paddlepaddle wheel → uv 建立 3.12 環境；opencv-python-headless 與 paddlex 的 opencv-contrib 衝突 → 只留 contrib。",
        "Paddle 3.x 的 PIR + oneDNN 在 Colab 與 Windows 都報錯 → 關閉 MKLDNN；PaddleOCR CPU 每頁約用 8 個核心。",
        "網路不穩（HF 平行下載卡住）→ 單連線、自動續傳、sha256 驗證；RTX 50 系列需要 CUDA ≥ 12.8 的 torch → 改用 cu130 wheel。",
    ], size=12.5), space=5)


# =====================================================================================  7. Phase 5 結果 E1–E4
def part7():
    D.section("7", "Phase 5 結果（E1–E4）", "140 頁、3,340 欄位、本機 CPU 實跑",
              ["欄位準確率與整頁全對率", "配對檢定（相對 E1b）", "人工介入（選擇性預測）", "E4 剩下的 23 個錯誤；決策模型的損益平衡"])

    s = S("欄位準確率：E1–E4（全部自動輸出，不做閘門）", "7", tag="原創",
          notes="E1b（ROI 只辨識一次）比 E1（整頁 OCR 再指派）好，因為整頁偵測會把欄位合併或切開；E1b 是公平而且最強的純 OCR 基準。"
                "E2 多數決在蓋章欄位從 62.0% 提升到 78.3%。E3 整體略低於 E2（94.34% vs 95.03%），而且蓋章欄位掉到 72.0%："
                "限定字元集把章上的日期數字（例如 115.05.09）也保留為合法字元，在蓋章欄位反而製造錯誤候選；但手寫提升到 94.2%，"
                "而且 E3 擴大的候選池正是 E4 求解器需要的。E4 是最大的跳躍：99.31%，蓋章 95.2%，整頁全對 90.0%。"
                "廠商算錯的欄位：E4 有 18/19 保留印出的值（94.74%），E3 的 100% 是因為 E3 沒有約束，自然會保留觀察值。")
    table(s, [["系統", "全部", "乾淨", "蓋章", "手寫", "一般頁", "壓力頁", "廠商算錯", "整頁全對"],
              ["E1 整頁 OCR", "91.20", "97.65", "48.61", "88.34", "92.91", "86.75", "89.47", "17.1"],
              ["**E1b 純 OCR（ROI）**", "92.78", "97.54", "61.96", "89.69", "94.03", "89.55", "94.74", "20.7"],
              ["E2 多數決", "95.03", "97.68", "78.34", "92.38", "96.39", "91.49", "94.74", "35.7"],
              ["E3 + 限定字元集 / N-best", "94.34", "97.61", "72.04", "94.17", "96.39", "89.01", "100.00", "35.0"],
              ["**E4 + 約束求解器**", "**99.31**", "**99.89**", "**95.21**", "**99.55**", "**99.63**", "**98.49**", "94.74", "**90.0**"],
              ["欄位數", "3,340", "2,720", "397", "223", "2,412", "928", "19", "140 頁"]],
          0.55, 1.4, 12.2, col_w=[2.8, 1.1, 1.1, 1.1, 1.1, 1.15, 1.15, 1.2, 1.4], size=12, row_h=0.48, hl_rows=(5,))
    text(s, 0.55, 4.95, 12.2, 1.9, bullets([
        "E1b > E1：整頁偵測會合併或切開欄位 → E1b 才是公平且最強的純 OCR 基準。",
        "E3 在蓋章欄位低於 E2（72.0 vs 78.3）：限定字元集保留了章上的日期數字；但手寫提升到 94.2%，而且擴大的候選池是 E4 需要的。",
        "{{E4 是最大的跳躍}}：92.78% → 99.31%；蓋章 62.0% → 95.2%；整頁全對 20.7% → 90.0%。單位：%。",
    ], size=12.5), space=5)

    s = S("結果圖：各情境的欄位準確率（E1–E4）", "7", tag="原創",
          notes="Cell 7 產生的原圖（phase5_results/fig_accuracy_by_condition.png）。五個面板分別是全部、乾淨、蓋章、手寫、壓力頁。"
                "乾淨欄位所有系統都在 97.5% 以上，差異集中在蓋章欄位與壓力頁。")
    picture(s, RES / "fig_accuracy_by_condition.png", 0.55, 1.45, 12.2, 2.6)
    text(s, 0.55, 4.3, 12.2, 2.5, bullets([
        "乾淨欄位：所有系統都 ≥ 97.5% → 差異幾乎都來自困難情境。",
        "蓋章欄位是最大的戰場：E1 48.6% → E1b 62.0% → E2 78.3% → E4 95.2%。",
        "手寫欄位：E3 的限定字元集與 N-best 幫助最大（89.7% → 94.2%），E4 再到 99.6%。",
        "壓力頁（928 欄位）：E1b 89.5% → E4 98.5%；沒看過的 109–139 頁：89.81% → 98.62%。",
    ], size=13.5), space=6)

    s = S("配對檢定：每個元件相對純 PaddleOCR（E1b）", "7", tag="原創", refs=(41, 42),
          notes="McNemar 精確檢定看修好與改壞的欄位數；95% CI 是以頁為單位 bootstrap 2,000 次的準確率差異。"
                "E1 相對 E1b 是顯著較差（改壞 99 個）。E2、E3、E4 都顯著較好；E4 修好 227、改壞 9，p = 1.0 × 10⁻⁵⁵，CI 下限 +5.73 pp。"
                "E4 改壞的 9 個主要是推導值：求解器用算術推出一個值，但算術本身有解析度上限。")
    table(s, [["對照", "修好 b", "改壞 c", "McNemar p", "ΔAcc 95% CI（以頁 bootstrap）"],
              ["E1b → E1", "46", "99", "1.3 × 10⁻⁵", "[−2.30, −0.89] pp"],
              ["E1b → E2", "97", "22", "2.0 × 10⁻¹²", "[+1.60, +2.89] pp"],
              ["E1b → E3", "97", "45", "1.5 × 10⁻⁵", "[+0.77, +2.36] pp"],
              ["**E1b → E4**", "**227**", "**9**", "**1.0 × 10⁻⁵⁵**", "**[+5.73, +7.40] pp**"]],
          0.55, 1.4, 12.2, col_w=[2.6, 1.6, 1.6, 2.6, 3.8], size=13, row_h=0.55, hl_rows=(4,))
    text(s, 0.55, 4.45, 12.2, 2.4, bullets([
        "E1 顯著差於 E1b：版面已知時，不應該依賴整頁偵測。",
        "E2 → E3 → E4 的每一步都顯著優於純 OCR；E4 的增益最大（+5.73 到 +7.40 pp）。",
        "E4 仍然改壞 9 個欄位：都和推導值有關（算術成立 ≠ 值正確）→ 這是決策模型可以介入的地方。",
        "結論（Phase 5 前半）：在不用決策模型的情況下，多軌 OCR + 約束求解已經大幅超越純 PaddleOCR。",
    ], size=13), space=6)

    s = S("人工介入：選擇性預測（測試頁 70 頁 / 1,660 欄位）", "7", tag="原創", refs=(39, 40, 44),
          notes="每頁平均 23.71 個欄位。α = 1% 時，E1b 只能自動接受 57.5% 的欄位（每頁 10.07 個要人看），E4 可以接受 99.2%（每頁 0.20 個），減少 98%。"
                "實測風險都低於 α：E1b 0.10%、E4 0.30%。α = 0.5% 時所有系統覆蓋率都是 0：Clopper–Pearson 上界需要約 1,060 個 0 錯誤的被接受校準欄位，"
                "E4 的校準集仍有少量錯誤 → 需要更多校準頁（≥ 100 頁）。AURC 是風險–覆蓋率曲線下面積，越低越好：E1b 0.0062、E4 0.0001。"
                "圖：曲線越靠右下越好（同樣覆蓋率下錯誤率越低）。")
    table(s, [["系統", "α", "自動化率", "實測風險", "人工欄位/頁", "AURC"],
              ["E1", "1%", "75.2%", "0.48%", "5.87", "0.0083"], ["E1b", "1%", "57.5%", "0.10%", "10.07", "0.0062"],
              ["E2", "1%", "66.4%", "0.18%", "7.97", "0.0042"], ["E3", "1%", "58.4%", "0.21%", "9.86", "0.0041"],
              ["**E4**", "1%", "**99.2%**", "0.30%", "**0.20**", "**0.0001**"],
              ["E1b", "2%", "79.6%", "0.76%", "4.84", ""], ["E4", "2%", "99.7%", "0.60%", "0.07", ""],
              ["全部", "0.5%", "0%", "—", "23.71", ""]],
          0.55, 1.4, 6.3, col_w=[0.9, 0.7, 1.15, 1.15, 1.3, 1.1], size=11.5, row_h=0.42, hl_rows=(5,))
    picture(s, RES / "fig_risk_coverage.png", 7.05, 1.4, 5.75, 3.55)
    text(s, 0.55, 5.35, 12.2, 1.5, bullets([
        "α = 1%：人工介入每頁 10.07 → {{0.20}} 個欄位（−98%），實測風險 0.30% < 1%。",
        "α = 0.5%：所有系統覆蓋率都是 0 → 要以 95% 信心保證 0.5%，0 錯誤也需要約 1,060 個被接受的校準欄位 → 需要 ≥ 100 頁校準集。",
    ], size=12.5), space=4)

    s = S("E4 剩下的 23 個錯誤：為什麼需要「看圖」", "7", tag="原創",
          notes="E4 剩下 23 個錯誤：價格 12、數量 10、金額 1；其中 19 個被章蓋到、13 個是推導值。"
                "主要型態是同一列有兩個值都不確定：數量被章蓋掉最後一位（2743 → 274），求解器就推導出一個讓算術成立的單價（3704.05）。"
                "274 × 3704.05 = 1,014,909.7 ≈ 1,014,910，算術完全成立，所以約束無法分辨——必須看圖才知道數量其實是 2743、單價是 370。"
                "廠商算錯的欄位：18/19 正確（保留印出的值並標記違反約束）；1 個被改成推導值，但有標記為推導值 → 閘門會送人工。")
    table(s, [["分類", "數量"], ["單價", "12"], ["數量", "10"], ["金額", "1"], ["其中被章蓋到", "19"], ["其中是推導值", "13"]],
          0.55, 1.4, 4.0, col_w=[2.4, 1.6], size=13, row_h=0.48)
    text(s, 4.9, 1.4, 7.9, 0.45, "典型型態（po_047 第 4 列）", size=15, bold=True, color=NAVY)
    eq(s, r"\mathrm{E4:}\quad 274\ (\mathrm{qty,\ misread})\times 3704.05\ (\mathrm{price,\ derived})=1{,}014{,}909.7\approx1{,}014{,}910", 5.0, 1.95, fs=17, max_w=7.8)
    eq(s, r"\mathrm{truth:}\quad 2743\ (\mathrm{qty})\times 370\ (\mathrm{price})=1{,}014{,}910", 5.0, 2.8, fs=17, max_w=7.8)
    text(s, 4.9, 3.75, 7.9, 3.1, bullets([
        "數量被章蓋掉最後一位，求解器推出一個讓算術成立的單價 → {{兩組答案都滿足所有約束}}。",
        "算術無法分辨，只能看圖：圖上的數量是 2743 還是 274？",
        "這正是決策模型的工作：在候選中挑出圖上真正的值，再讓求解器重新算單價。",
        "廠商算錯的 19 個欄位：18 個保留印出的值並標記違反約束；1 個被改成推導值但有標記 → 閘門送人工。",
    ], size=13), space=6)

    s = S("決策模型的損益平衡（Cell 9 模擬）", "7", tag="原創",
          notes="在用真正的決策模型之前，先用「依 GT 作答、準確率為 a 的模擬決策模型」跑同樣的呼叫政策，看 E5 隨 a 怎麼變。"
                "結果：完美決策模型（a = 100%）也只能修好 14 個欄位，E5 上限是 99.73%（+0.42 pp）；"
                "a = 90% 時修好 13、改壞 18，淨負；a = 95% 時修好 11、改壞 7，開始淨正。所以真正的決策模型要在這些題目上達到約 95% 才值得用。"
                "每頁約 1.5 次前向傳播。這個預期在 Phase 5b 被直接檢驗。")
    picture(s, RES / "fig_decider_breakeven.png", 0.55, 1.4, 6.3, 3.7, align="l")
    table(s, [["模擬準確率 a", "E5 準確率", "修好 / 改壞", "整頁全對"],
              ["50%", "97.51%", "4 / 64", "80.7%"], ["70%", "98.26%", "5 / 40", "82.1%"], ["80%", "98.65%", "12 / 34", "85.0%"],
              ["90%", "99.16%", "13 / 18", "88.6%"], ["**95%**", "**99.43%**", "**11 / 7**", "91.4%"], ["99%", "99.58%", "14 / 5", "93.6%"],
              ["100%", "99.73%", "14 / 0", "94.3%"]],
          7.1, 1.4, 5.7, col_w=[1.5, 1.4, 1.4, 1.4], size=11.5, row_h=0.42, hl_rows=(5,))
    text(s, 0.55, 5.3, 12.2, 1.55, bullets([
        "E4 = 99.31%（虛線）。完美決策模型的上限只有 +0.42 pp（14 個欄位）。",
        "{{預期}}：真正的決策模型在這些題目上要 ≥ 約 95% 準確才有淨增益；每頁約 1.5 次前向傳播。",
    ], size=13), space=5)


# =====================================================================================  8. Phase 5b
def part8():
    D.section("8", "Phase 5b（E5）：第一次用真正的決策模型", "本機 RTX 5060 Ti、原生 one-way 讀法、140 頁",
              ["實作驗證：讀法是否正確", "E5 準確率與配對檢定", "修正的實例與機制", "人工介入、延遲與只用 CPU 部署"])

    s = S("實作驗證：讀法和模型卡一致", "8", tag="原創＋引用", refs=(2,),
          notes="在讓決策模型參與實驗之前，先確認讀法正確，否則結果沒有意義。"
                "不需要 GPU 的檢查：Qwen2Tokenizer 對模型卡附的 24 個 contract probe 全部一致；組出的 prompt 和 shim 逐字相同；' A'–' D' 在答案位置都是單一 token。"
                "GPU 上重現模型卡的範例：receipt「金額相符」0.894（卡上 0.894）、「6 行品項」0.824（0.798）、ticket payments 0.838（probe 0.838）。"
                "F10：選項 token 只占全詞彙表機率的 0.3–1.6%，一開始以為是 prompt 錯了；但模型卡自己的範例也一樣低，而且機率最高的 token 仍是標籤——"
                "這個模型只學「在標籤之間比大小」，整個詞彙表的分佈很平。所以 mass 不能當警訊，Cell 7 原本的 mass < 0.5 警告已移除。")
    table(s, [["檢查", "結果"],
              ["Qwen2Tokenizer contract probes", "24 / 24 一致"], ["組出的 prompt vs h2o_lightning_shim.py", "逐字相同"],
              ["標籤 token（答案位置）", "' A' 357、' B' 417、' C' 351、' D' 414，都是單一 token"],
              ["重現模型卡範例（GPU）", "receipt 0.894（卡 0.894）；items 0.824（0.798）；team 0.838（0.838）"],
              ["GPU vs CPU（同一批 24 次前向）", "機率差距 < 0.011"], ["8 題冒煙測試", "7 / 8 正確（錯的是 PO 單號字母 O 選成數字 0）"]],
          0.55, 1.4, 7.4, col_w=[3.1, 4.3], size=11.5, row_h=0.55)
    rect(s, 8.2, 1.4, 4.6, 5.45, fill=PALE_RED, radius=0.05)
    text(s, 8.4, 1.5, 4.25, 5.3, [
        {"t": "F10：mass 不是有效的警訊", "size": 15, "bold": True, "color": SEAL},
        {"t": "mass = 標籤 token 占「整個詞彙表」softmax 的機率總和", "size": 12.5, "space": 4},
        {"t": "實測只有 0.003–0.016，一開始以為 prompt 格式錯了", "b": 0, "size": 12.5},
        {"t": "但模型卡自己的範例也一樣低，而且機率最高的 token 仍是標籤", "b": 0, "size": 12.5},
        {"t": "原因：模型只被訓練成「在標籤之間比大小」，其他 token 的分佈很平", "b": 0, "size": 12.5},
        {"t": "→ 移除 Cell 7 的 mass < 0.5 警告；mass 只當相對參考", "b": 0, "size": 12.5, "color": SEAL},
    ])

    s = S("E5 準確率：決策模型再修好最後一段", "8", tag="原創",
          notes="E5 native 99.70%：乾淨欄位 100%、蓋章 97.98%、壓力頁 99.46%、廠商算錯 19/19、整頁全對 93.57%。"
                "letter（舊格式）在 E5 上幾乎打平（99.73%），一開始讓人以為 prompt 格式不重要；但 E5 只問了 94 題而且大多是簡單題，"
                "第 9 節的大樣本測試推翻了這個結論。E5 的上限（完美決策模型）是 99.73%，native 已經非常接近。"
                "手寫欄位 E5 99.10% 略低於 E4 99.55%：這就是唯一改壞的那個手寫金額（557527）。")
    table(s, [["系統", "全部", "乾淨", "蓋章", "手寫", "壓力頁", "廠商算錯", "整頁全對"],
              ["E1b 純 PaddleOCR", "92.78", "97.54", "61.96", "89.69", "89.55", "94.74", "20.71"],
              ["E4 無決策模型", "99.31", "99.89", "95.21", "99.55", "98.49", "94.74", "90.00"],
              ["**E5 native（原生格式）**", "**99.70**", "**100.00**", "**97.98**", "99.10", "**99.46**", "**100.00**", "**93.57**"],
              ["E5 letter（舊格式）", "99.73", "100.00", "97.98", "99.55", "99.46", "100.00", "94.29"],
              ["E5 上限（完美決策模型）", "99.73", "", "", "", "", "", "94.29"]],
          0.55, 1.4, 12.2, col_w=[3.2, 1.25, 1.25, 1.25, 1.25, 1.25, 1.25, 1.5], size=12.5, row_h=0.52, hl_rows=(3,))
    text(s, 0.55, 4.75, 12.2, 2.1, bullets([
        "native 99.70%，非常接近完美決策模型的上限 99.73%；選擇題 60 題答對 59 題（98.3%），{{高於模擬得到的 95% 損益平衡點}}。",
        "相對純 PaddleOCR：修好 231、改壞 0，McNemar p = 5.8 × 10⁻⁷⁰，ΔAcc 95% CI [+6.10, +7.84] pp。",
        "手寫 99.10% 略低於 E4：唯一改壞的欄位是手寫金額（見後面的實例）。",
    ], size=13), space=6)

    s = S("結果圖：各情境的欄位準確率（E1–E5）", "8", tag="原創",
          notes="Cell 7 在 Phase 5b 重新產生的圖（phase5_results/fig_accuracy_by_condition_E5.png）。E5 在乾淨欄位達到 100%，蓋章欄位 98.0%。")
    picture(s, RES / "fig_accuracy_by_condition_E5.png", 0.55, 1.45, 12.2, 2.6)
    text(s, 0.55, 4.3, 12.2, 2.5, bullets([
        "蓋章欄位：E4 95.2% → E5 98.0%；壓力頁：98.5% → 99.5%。",
        "乾淨欄位：E5 達到 100%（2,720 / 2,720）。",
        "決策模型的貢獻集中在「被章蓋到的數量 + 推導出的單價」這類欄位。",
    ], size=13.5), space=6)

    s = S("配對檢定：E4 → E5", "8", tag="原創", refs=(41, 42),
          notes="最乾淨的證據是沒參與調參的壓力頁 109–139：修好 7、改壞 0，p = 0.016，增益 +0.96 pp。"
                "全部頁 native 14 比 1，p = 9.8 × 10⁻⁴；letter 14 比 0。測試頁（奇數頁）8 比 0。"
                "CI 下限都 > 0，但只修好 14 個欄位，樣本小，幅度的估計並不精確。")
    table(s, [["範圍", "讀法", "修好 b", "改壞 c", "McNemar p", "ΔAcc 95% CI"],
              ["全部 140 頁（3,340 欄位）", "native", "14", "1", "9.8 × 10⁻⁴", "+0.39% [+0.12, +0.69]"],
              ["全部 140 頁", "letter", "14", "0", "1.2 × 10⁻⁴", "+0.42% [+0.15, +0.72]"],
              ["測試頁（奇數，70 頁）", "兩者", "8", "0", "7.8 × 10⁻³", "+0.48% [+0.12, +0.93]"],
              ["**沒參與調參的壓力頁 109–139**", "兩者", "**7**", "**0**", "**0.016**", "**+0.96%** [+0.14, +1.98]"]],
          0.55, 1.4, 12.2, col_w=[3.6, 1.1, 1.1, 1.1, 1.8, 3.5], size=12.5, row_h=0.55, hl_rows=(4,))
    eq(s, r"\mathrm{native,\ all\ pages:}\ b=14,\ c=1\ \Rightarrow\ p=2\cdot\frac{\binom{15}{0}+\binom{15}{1}}{2^{15}}=\frac{32}{32768}=9.8\times10^{-4}", 0.7, 4.45, fs=18)
    text(s, 0.55, 5.3, 12.2, 1.55, bullets([
        "E5 顯著優於「不用決策模型的最佳管線」E4，而且在沒看過的壓力頁上增益最大（+0.96 pp）。",
        "限制：只修好 14 個欄位，CI 下限 +0.12 pp 雖然 > 0，但幅度的估計不精確 → 第 9 節用 2,670 題補足檢定力。",
    ], size=12.5), space=5)

    s = S("E4 → E5 的 15 個變動明細（native）", "8", tag="原創",
          notes="FIX = 修好、BREAK = 改壞；st = 被章蓋到、hw = 手寫。三種修好的方式：選擇題直接修好（5 個）、驗證題否決錯誤的推導值（4 個）、"
                "同一列另一欄被釘住後重新求解（5 個，其中 1 個重新求解後又通過驗證）。"
                "唯一改壞：po_080 的手寫金額 557527，驗證題 p_yes = 0.37 < 0.5，被改成另一個候選 557927。")
    table(s, [["頁 / 欄位", "GT", "E4", "E5", "怎麼改的"],
              ["po_047 r3.qty", "2743", "274", "2743", "選擇題 p = 0.05 / 0.90 / 0.05"],
              ["po_047 r3.price（章）", "370", "3704.05", "370", "重新求解後驗證 p_yes = 0.90"],
              ["po_069 r2.qty", "4236", "423", "4236", "選擇題 p = 0.05 / 0.90 / 0.05"],
              ["po_069 r2.price（章）", "815", "8161.56", "815", "另一欄釘住後重新求解"],
              ["po_072 r2.price（章）", "133.77", "214.03", "133.77", "另一欄釘住後重新求解"],
              ["po_100 r0.amount（章）", "38487", "38491", "38487", "驗證 p_yes = 0.10 否決推導值"],
              ["po_105 r0.qty（章）", "51", "1", "51", "選擇題 p = 0.12 / 0.10 / 0.78"],
              ["po_122 r3.price（章）", "137", "135.88", "137", "驗證 p_yes = 0.11 否決"],
              ["po_128 r0.price", "477.84", "475.66", "477.84", "驗證 p_yes = 0.10 否決"],
              ["po_128 r2.qty（章）", "1107", "110", "1107", "選擇題 p = 0.06 / 0.89 / 0.05"],
              ["po_128 r2.price（章）", "917.46", "9232.98", "917.46", "另一欄釘住後重新求解"],
              ["po_131 r5.qty（章、手寫）", "151", "51", "151", "選擇題 p = 0.08 / 0.86 / 0.05"],
              ["po_131 r5.price（章）", "845", "2501.14", "845", "另一欄釘住後重新求解"],
              ["po_135 r2.price（章）", "779", "777.55", "779", "驗證 p_yes = 0.11 否決"],
              ["{{po_080 r0.amount（手寫）}}", "557527", "557527", "{{557927}}", "{{驗證 p_yes = 0.37 → 改壞}}"]],
          0.55, 1.35, 12.2, col_w=[3.0, 1.4, 1.4, 1.4, 5.0], size=10.5, row_h=0.355)

    s = S("修正與改壞的實例（決策模型看到的特寫）", "8", tag="原創",
          notes="這些是決策模型實際看到的影像（緊貼 ROI，上下左右各留 6 px，高度不足 64 px 時放大）。"
                "前四個是選擇題修好的數量欄位：數字的最後一位或第一位被章或格線干擾，OCR 少讀一位，但人眼（和決策模型）看得出完整的數字。"
                "左下是驗證題否決推導值；右下是唯一改壞的：手寫的 557527 中「5」寫得像「9」，模型對「557527」只給 0.37。")
    picture(s, FIGS / "S4_e5_fixes.png", 0.55, 1.3, 12.2, 5.6)

    s = S("修正的機制：決策模型看圖，求解器算算術", "8", tag="原創",
          notes="po_047 第 4 列：E4 的數量讀成 274（最後的 3 被章的邊緣干擾），求解器於是推導出單價 3704.05，讓 274 × 3704.05 ≈ 1,014,910 成立。"
                "E5 的呼叫政策發現這一列有推導值 → 對數量出選擇題，決策模型以 0.90 選 2743 → 釘住 2743 → 整頁重新求解，"
                "求解器發現觀察到的單價候選 370 正好滿足 2743 × 370 = 1,014,910，於是單價改回 370 → 重新求解後單價已不是推導值，驗證 p_yes = 0.90 通過。"
                "這正是決策模型和約束求解的分工：一個負責「圖上寫的是什麼」，一個負責「這些數字是否一致」。")
    picture(s, FIGS / "S5_mechanism_po047.png", 0.55, 1.3, 12.2, 1.7)
    steps = [("E4", "數量讀成 274\n（最後的 3 被章干擾）\n推導單價 3704.05\n274 × 3704.05 ≈ 1,014,910 ✓", LIGHT, INK),
             ("呼叫", "這一列有推導值\n→ 對數量出選擇題\n選項：274 / 2743 / 2274", LIGHT, INK),
             ("決策模型", "3 種排列平均\np_avg = 0.05 / 0.90 / 0.05\n→ 選 2743", PALE_RED, SEAL),
             ("重新求解", "釘住 2743\n觀察到的單價 370 滿足\n2743 × 370 = 1,014,910 ✓", LIGHT, INK),
             ("驗證", "單價 370 不再是推導值\n驗證 p_yes = 0.90\nE5：2743 / 370 ✓", PALE_RED, SEAL)]
    for i, (h, body, fill, col) in enumerate(steps):
        x = 0.55 + i * 2.48
        rect(s, x, 3.3, 2.28, 2.3, fill=fill, radius=0.06)
        text(s, x + 0.1, 3.38, 2.08, 0.45, h, size=15, bold=True, color=col, align="c")
        text(s, x + 0.1, 3.9, 2.08, 1.65, body, size=12, align="c")
        if i < 4:
            a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 2.29), Inches(4.3), Inches(0.18), Inches(0.3))
            a.fill.solid(); a.fill.fore_color.rgb = rgb("A0AEC0"); a.line.fill.background()
    text(s, 0.55, 5.85, 12.2, 1.0, "14 個修正中：選擇題直接修好 5 個、驗證題否決錯誤推導值 4 個、同列另一欄被釘住後重新求解 5 個。決策模型與約束求解是互補的：約束的盲點（算術分不出）正是看圖能解決的。",
         size=13, color=NAVY, bold=True)

    s = S("選擇題與驗證題的準確率", "8", tag="原創", refs=(37,),
          notes="選擇題 60 題答對 59 題；正確答案在選項中的比例也是 98.3%（只有 1 題 GT 不在選項中，決策模型也不可能答對）。"
                "原順序下 90% 選 A（E4 的值放在 A），但 E4 的值本來就大多是對的，所以這不一定是偏誤；E5 上去偏與不去偏完全相同（native）。"
                "驗證題 34 題，以「被驗證的值」是否正確計算：值正確時說 Yes 25/26，值錯誤時說 No 8/8——決策模型從未接受錯誤的推導值。"
                "在 E5 上，循環排列去偏幾乎沒有差別：模型答對時的信心大約固定在 0.90 / 0.05 / 0.05。")
    table(s, [["選擇題（60 題）", "native", "letter"], ["準確率（去偏）", "98.3%（59/60）", "—"], ["準確率（原順序）", "98.3%", "—"],
              ["正確答案在選項中", "98.3%", "98.3%"], ["原順序下選 A 的比例", "90%", "—"]],
          0.55, 1.4, 6.0, col_w=[2.6, 1.7, 1.7], size=12.5, row_h=0.5)
    table(s, [["驗證題（34 題）", "模型說 Yes", "模型說 No"], ["被驗證的值正確（26）", "25", "1"], ["被驗證的值錯誤（8）", "**0**", "**8**"]],
          6.8, 1.4, 6.0, col_w=[2.6, 1.7, 1.7], size=12.5, row_h=0.5)
    text(s, 6.8, 3.15, 6.0, 1.0, "letter：值正確時 Yes 26/26、值錯誤時 No 8/8。", size=12.5, color=SLATE)
    text(s, 0.55, 4.25, 12.2, 2.6, bullets([
        "選擇題 98.3% > 模擬的損益平衡點 95% → 預期中的淨正效益成立。",
        "驗證題對錯誤值說 No {{8/8}}：決策模型從未接受錯誤的推導值；唯一的失誤是把正確的手寫值判成 No（p_yes = 0.37）。",
        "在 E5 上去偏與不去偏結果相同：題目少（60 題）而且多是簡單題；模型答對時信心大約固定在 0.90 / 0.05 / 0.05。",
        "→ 題目太少、太簡單，無法比較 prompt 格式與去偏 → 第 9 節的 2,670 題大樣本測試。",
    ], size=13), space=6)

    s = S("人工介入：E5 讓每頁只剩 0.04 個欄位要看", "8", tag="原創", refs=(39, 40, 44),
          notes="E5 的閘門特徵多了決策模型是否參與、以及決策模型的信心。α = 1% 時自動化率 99.82%、實測風險 0.06%，每頁 0.04 個欄位要人看"
                "（70 頁測試集中總共 3 個欄位）。相對純 PaddleOCR 的 10.07 個，減少 99.6%。AURC 從 E4 的 8.2 × 10⁻⁵ 降到 2.9 × 10⁻⁶。"
                "圖：E5（橘線）幾乎貼著橫軸到最右邊。")
    table(s, [["系統", "α", "自動化率", "實測風險", "人工欄位/頁", "殘留錯誤/千欄"],
              ["E1b", "1%", "57.5%", "0.10%", "10.07", "0.60"], ["E4", "1%", "99.2%", "0.30%", "0.20", "3.01"],
              ["**E5**", "1%", "**99.8%**", "**0.06%**", "**0.04**", "**0.60**"],
              ["E1b", "2%", "79.6%", "0.76%", "4.84", "6.02"], ["E4", "2%", "99.7%", "0.60%", "0.07", "6.02"], ["E5", "2%", "99.9%", "0.12%", "0.03", "1.20"]],
          0.55, 1.4, 6.3, col_w=[0.9, 0.6, 1.15, 1.15, 1.25, 1.25], size=11.5, row_h=0.45, hl_rows=(3,))
    picture(s, RES / "fig_risk_coverage_E5.png", 7.05, 1.4, 5.75, 3.55)
    text(s, 0.55, 5.0, 12.2, 1.85, bullets([
        "α = 1%：人工介入每頁 10.07（純 OCR）→ 0.20（E4）→ {{0.04}}（E5），實測風險 0.06%。",
        "AURC：E1b 6.2 × 10⁻³ → E4 8.2 × 10⁻⁵ → E5 2.9 × 10⁻⁶。",
        "目前的閘門還沒用到大樣本測試發現的 p_top < 0.85 規則（第 9 節），這是下一版可以加強的地方。",
    ], size=12.5), space=4)

    s = S("延遲：GPU 與只用 CPU 部署", "8", tag="原創",
          notes="同一批 8 題、24 次前向傳播（每題 3 種排列），GPU 與 CPU 各跑一次，機率差距 < 0.011。"
                "GPU 每次 0.23 秒、每頁 1.52 次 → 每頁多 0.35 秒（E5 實跑平均 0.31 秒）。"
                "CPU（Core Ultra 5 125H，14 執行緒，bf16）每次約 36 秒：這顆 CPU 沒有 AVX-512 / AMX，bf16 運算是模擬的，所以這是保守值。"
                "只用 CPU 部署可行，但每頁要多約 55 秒；E4 本身在 CPU 上每頁約 52 秒。"
                "可行的 CPU 加速方向（未實測）：int8 量化、只對 3 個選項做 1 次讀出（不去偏）、或把決策模型改成批次處理。")
    table(s, [["裝置", "每次前向傳播", "每頁（× 1.52 次）", "記憶體"],
              ["RTX 5060 Ti（bf16）", "0.23 秒", "≈ 0.35 秒（實跑 0.31 秒）", "VRAM 峰值 8.6 GB"],
              ["Core Ultra 5 125H CPU（bf16，AVX2，14 執行緒）", "≈ 36 秒", "≈ 55 秒", "RAM ≈ 9 GB"],
              ["Colab T4（Phase 1–4，fp16，無加速核心）", "≈ 1.5 秒", "—", "—"]],
          0.55, 1.4, 12.2, col_w=[4.6, 2.2, 3.0, 2.4], size=12.5, row_h=0.55)
    bar_chart(s, 0.55, 3.75, 6.2, 3.1, ["整頁 OCR（E1）", "ROI 軌道 rec-only", "求解器", "決策模型（GPU）", "決策模型（CPU）"],
              [("每頁秒數", (35, 17, 0.005, 0.31, 55))], [NAVY], title="每頁時間（秒，單一程序）", fmt="0.0##", legend=False,
              horizontal=True, gap=40)
    text(s, 7.0, 3.85, 5.8, 3.0, bullets([
        "GPU 與 CPU 的機率一致（差距 < 0.011）→ 只用 CPU 部署在數值上可行。",
        "只用 CPU：E4 每頁約 52 秒 + 決策模型約 55 秒。",
        "這顆 CPU 沒有 AVX-512 / AMX，bf16 是模擬的 → 36 秒是保守值。",
        "E1 只貢獻 0.5 票；拿掉整頁 OCR 每頁可省約 35 秒（下一步的速度消融）。",
    ], size=12.5), space=5)


# =====================================================================================  9. 大樣本測試
def part9():
    D.section("9", "大樣本測試：決策模型到底會不會看圖", "2,670 題、兩種 prompt 格式、與 OCR 自己的第一名配對比較",
              ["測試設計", "準確率：native vs letter vs OCR 第一名", "配對檢定：格式與去偏的效果", "信心值能不能用來決定送人工"])

    s = S("原創架構圖：大樣本測試設計", "9", tag="原創",
          notes="E5 只問了 94 題，而且大多是簡單題，檢定力不足，也無法比較 prompt 格式。"
                "這個測試和 E5 的呼叫政策無關：所有非料號欄位中，只要 E3 的前三名候選有 ≥ 2 個、而且包含正確答案，就出一題選擇題。"
                "同一批題目上比較決策模型的選擇和 OCR 自己的第一名，量的是「給定正確答案在候選中，決策模型能不能挑得比 OCR 準」。"
                "native 與 letter 各跑 7,983 次前向傳播（2,670 題 × 3 種排列，部分題目只有 2 個選項）。")
    picture(s, FIGS / "O8_probe_design.png", 0.55, 1.35, 12.2, 3.5)
    text(s, 0.55, 5.05, 12.2, 1.8, bullets([
        "條件準確率：只收「正確答案在候選中」的題目；正確答案不在候選裡的情況，要靠驗證題與約束違反來攔。",
        "letter 跑到一半電腦進入睡眠約 10.5 小時，之後自動繼續；準確率不受影響，但記錄的每次推論秒數包含睡眠時間，不採用。",
    ], size=12.5), space=5)

    s = S("結果：決策模型比 OCR 自己挑得準", "9", tag="原創",
          notes="全部 2,670 題：native 99.14%、letter 98.20%、OCR 第一名 95.28%。最有意義的是 OCR 第一名答錯的 126 題：native 救回 84.9%，letter 72.2%。"
                "OCR 第一名答對的 2,544 題中，native 只改壞 0.16%。被章蓋到的題目：78.6% → 99.2%；手寫：93.0% → 96.5%，是相對的弱點。")
    bar_chart(s, 0.55, 1.35, 7.4, 4.3, ["全部\n(2,670)", "OCR 答錯\n(126)", "OCR 答對\n(2,544)", "被章蓋到\n(364)", "手寫\n(286)"],
              [("native（去偏）", (99.14, 84.92, 99.84, 99.18, 96.50)), ("letter（去偏）", (98.20, 72.22, 99.49, 98.35, 96.50)),
               ("OCR 第一名", (95.28, 0.0, 100.0, 78.57, 93.01))], [SEAL, "D69E2E", "A0AEC0"],
              title="準確率（%）", vmin=0, vmax=110, fmt="0.0", label_size=8.5, gap=50, overlap=-5)
    table(s, [["題目類型", "n", "native", "letter", "OCR"], ["全部", "2,670", "**99.14**", "98.20", "95.28"],
              ["OCR 答錯", "126", "**84.92**", "72.22", "0"], ["OCR 答對", "2,544", "99.84", "99.49", "100"],
              ["被章蓋到", "364", "**99.18**", "98.35", "78.57"], ["手寫", "286", "96.50", "96.50", "93.01"]],
          8.2, 1.4, 4.6, col_w=[1.25, 0.8, 0.85, 0.85, 0.85], size=11.5, row_h=0.45)
    text(s, 8.2, 4.3, 4.6, 2.55, bullets([
        "OCR 讀錯的難題：native 救回 {{84.9%}}。",
        "OCR 讀對的題目：只改壞 0.16%。",
        "紅章 78.6% → 99.2%；手寫只 93.0% → 96.5%（弱點）。",
    ], size=12.5), space=5)
    text(s, 0.55, 5.85, 7.4, 1.0, "單位：%。「OCR 答錯」組的 OCR 準確率依定義為 0。", size=11, color=SLATE)

    s = S("配對檢定：原生格式顯著較好，循環排列去偏有效", "9", tag="原創＋引用", refs=(41, 2, 37),
          notes="同一批題目上的 McNemar 檢定。native vs OCR 第一名：修好 107、改壞 4，p = 4.8 × 10⁻²⁷。"
                "native vs letter：29 比 4，p = 1.1 × 10⁻⁵；只看 OCR 答錯的題目是 18 比 2，p = 4.0 × 10⁻⁴——原生格式（F9）確實重要，"
                "只是 E5 只問了 94 題而且大多是簡單題，看不出差異。蓋章與手寫子集兩種格式沒有顯著差異。"
                "去偏 vs 不去偏（native）：14 比 1，p = 9.8 × 10⁻⁴ → 循環排列去偏在大樣本下有效。"
                "這推翻了 E5 之後「prompt 格式不重要」的初步結論，研究筆記已更正。")
    table(s, [["比較（同一批題目）", "n", "前者對、後者錯", "前者錯、後者對", "McNemar p"],
              ["**native vs OCR 第一名**", "2,670", "**107**", "4", "**4.8 × 10⁻²⁷**"],
              ["letter vs OCR 第一名", "2,670", "91", "13", "1.4 × 10⁻¹⁵"],
              ["**native vs letter**（全部）", "2,670", "**29**", "4", "**1.1 × 10⁻⁵**"],
              ["native vs letter（OCR 答錯）", "126", "18", "2", "4.0 × 10⁻⁴"],
              ["native vs letter（被章蓋到）", "364", "5", "2", "0.45"],
              ["native vs letter（手寫）", "286", "2", "2", "1.00"],
              ["**native 去偏 vs 不去偏**", "2,670", "**14**", "1", "**9.8 × 10⁻⁴**"]],
          0.55, 1.4, 12.2, col_w=[4.0, 1.3, 2.3, 2.3, 2.3], size=12.5, row_h=0.5)
    text(s, 0.55, 5.6, 12.2, 1.25, bullets([
        "{{更正}}：E5 上 native 與 letter 打平（94 題太少、太簡單），曾得出「prompt 格式不重要」→ 大樣本推翻：原生格式在難題上 18 比 2。",
        "循環排列去偏在大樣本下有效（14 比 1）；在 E5 上看不出來，是因為題數太少。",
    ], size=12.5), space=4)

    s = S("信心值可以決定哪些欄位送人工（AUROC 0.934）", "9", tag="原創", refs=(32,),
          notes="p_top 是去偏後最高的平均機率。AUROC 0.934：隨機抽一題答對、一題答錯，答對那題的 p_top 較高的機率是 93.4%（Phase 3 的 P(Yes) 只有 0.45）。"
                "分箱：p_top ≥ 0.85 的 2,590 題準確率 99.9%；p_top < 0.85 的 80 題只有 74%。"
                "實務規則：p_top < 0.85 就送人工——只多看 3% 的題目，就攔下大部分錯誤。目前 E5 的閘門還沒用到這個信心值，這是下一版可以加強的地方。"
                "注意：模型答對時的信心上限大約是 0.90（三選一時 0.90 / 0.05 / 0.05），所以 p_top 的絕對值不是校準過的機率，但排序很有資訊。")
    bar_chart(s, 0.55, 1.35, 6.6, 4.2, ["< 0.50\n(n=2)", "0.50–0.70\n(n=38)", "0.70–0.85\n(n=40)", "0.85–0.89\n(n=167)", "≥ 0.89\n(n=2,423)"],
              [("準確率", (50.0, 65.79, 82.5, 100.0, 99.92))], [NAVY], title="native：依信心 p_top 分箱的準確率（%）", vmin=0, vmax=110, fmt="0.0", legend=False)
    table(s, [["p_top 區間", "題數", "準確率", "平均 p_top"], ["< 0.50", "2", "50.0%", "0.492"], ["0.50–0.70", "38", "65.8%", "0.598"],
              ["0.70–0.85", "40", "82.5%", "0.780"], ["0.85–0.89", "167", "100%", "0.884"], ["≥ 0.89", "2,423", "99.92%", "0.900"]],
          7.4, 1.4, 5.4, col_w=[1.5, 1.2, 1.35, 1.35], size=12, row_h=0.45)
    text(s, 7.4, 4.3, 5.4, 2.55, bullets([
        "AUROC（p_top 預測答對與否）= {{0.934}}；Phase 3 的 P(Yes) 只有 0.452。",
        "p_top ≥ 0.85：2,590 題，準確率 99.9%。",
        "p_top < 0.85：80 題（3%），準確率只有 74% → 送人工。",
    ], size=12.5), space=5)
    text(s, 0.55, 5.75, 6.6, 1.1, "答對時的信心上限約 0.90（三選一時 0.90 / 0.05 / 0.05）→ p_top 的絕對值不是校準機率，但排序很有資訊。", size=11.5, color=SLATE)


# =====================================================================================  10. Phase 7–8
def part_p78():
    D.section("10", "Phase 7–8：互動網頁與第一張真實文件", "自動版面分析取代模板 ROI；三聯式統一發票的失敗分析與修正",
              ["網頁：任意文件沒有模板 → 自動版面分析", "第一張真實文件：GT 欄位 0 / 10 → 9 / 10",
               "意外發現：rec 結果會隨批次組成改變（更正 po_131）", "決策模型在真實文件上做了什麼"])

    s = S("原創架構圖：網頁的處理流程（自動版面分析 → E1–E5 → 閘門）", "10", tag="原創＋引用", refs=(14, 15, 2),
          notes="基準集的欄位位置（ROI）是版面模板給的；使用者上傳的任意文件沒有模板，所以網頁多了一段自動版面分析，把格線、儲存格與文字行轉成欄位 ROI 和角色。"
                "之後的 E1b–E5 和閘門照抄 Phase 5 的程式，只在標 [webapp] 的地方放寬（一般文字欄位、沒有 ERP 主檔）。"
                "紅色星號是 Phase 8 為了 3INVOICE 新增或修改的部分：數字小格合併、多行格拆行、單行格 rec-only、角色指派的 ②③④、雙讀法與異體字、"
                "閱讀順序排序、逐張辨識、數字後單位設成 CTC blank、文字欄位不經閘門自動接受。"
                "PaddleOCR（PP-OCRv6）與決策模型是引用的模型；其餘方塊是本研究的設計。")
    picture(s, FIGS / "O9_webapp_layout.png", 0.45, 1.15, 12.4, 5.55)
    text(s, 0.55, 6.68, 12.2, 0.35, "網頁：webapp/（FastAPI 本機伺服器）；版面分析：layout.py；E1–E5 與閘門：ocr_core.py（照抄 Phase 5，改動處標 [webapp]）；流程：runner.py。",
         size=10.5, color=SLATE)

    s = S("自動版面分析：每一步的規則與參數", "10", tag="原創", refs=(34, 35),
          notes="變數：W = 頁寬（px）、h / w = 儲存格高 / 寬、c_y = 儲存格 y 中心、ĝ = 相鄰水平格線間距的中位數。"
                "格線用 R 通道：紅章在 R 通道接近白色而消失，黑色格線仍是暗的；不直接抹紅色，因為章壓在格線上的那段也是紅的，抹掉會讓格線斷開。"
                "垂直開運算核長度依水平線間距決定（0.7 ĝ），避免把手寫的「1」當成垂直格線。"
                "數字小格（例如統編 8 格）若各自成為一格，E1 的那一行文字只會指派到其中一格；合併後把各格內部（內縮 4 px，不含格線）水平拼接再辨識。"
                "紅色比例 r 的兩個門檻：r > 0.75 視為章或紅字註記，不當欄位；r > 0.5 的行（例如章字 VERIFIED 壓在黑色金額上，r = 0.57）在判斷多行格時不算一行。"
                "這些門檻是看過 3INVOICE 與 Cell 11 後設定的，只在 6 份文件上驗證過。")
    table(s, [["步驟", "規則", "參數"],
              ["格線", "R 通道自適應二值化 → 水平開運算（核 k_h × 1）＋垂直開運算（核 1 × k_v）", "區塊 31、C = 15；k_h = max(40, W/25)；k_v = max(18, 0.7 ĝ)"],
              ["儲存格", "格線遮罩取反 → 4-連通區域；碰到頁緣的是背景", "w ≥ 24、h ≥ 16、面積 ≥ 0.6wh、≤ 20% 頁面"],
              ["數字小格", "依 x 串成鏈：|Δc_y| ≤ 0.2h、|Δh| ≤ 0.2h、間隙 ∈ [−2, max(8, 0.3h)]、|Δw| ≤ 0.3·max w、w ≤ 1.6h", "鏈長 ≥ 4 → 合併；各格內縮 4 px 後拼接辨識"],
              ["橫帶", "依 y 中心排序；與帶首距離 ≤ τ 屬同一帶", "τ = 0.5 × 文字行高中位數"],
              ["紅色比例", "r = |紅 ∩ 墨| / |墨|；墨：灰階 < 160；紅：HSV 的 H ∈ [0,12] ∪ [165,180]、S ≥ 45、V ≥ 40", "r > 0.75 → 略過；r > 0.5 → 多行判斷不計"],
              ["單行格文字", "rec-only 讀整格（內縮 3 px）；r > 0.3 且分數 < 0.9 → 再讀去章圖，取分數高者", "內部深色比例 < 0.3% = 空白格，不讀"],
              ["表頭 / 標籤", "rec-only 與 E1（寬度 ≥ 80% 落在格內的行）都試；異體字正規化後比對關鍵字", "表頭：同列 ≥ 2 格含欄名"],
              ["值的位置", "標籤格 → 同列右側（數值欄位優先取含數字的格）；「標籤：」→ 同一橫帶右側最近的格或行", "垂直重疊 ≥ 0.5 × 較矮者的高度"],
              ["閱讀順序", "欄位依（橫帶, x₀）排序", "—"]],
          0.55, 1.3, 12.2, col_w=[1.55, 6.65, 4.0], size=10.5, row_h=0.53, align=["l", "l", "l"])

    s = S("網頁畫面：上傳 → 欄位框 → 滑鼠雙向連動", "10", tag="原創",
          notes="截圖是 3INVOICE 修正後的結果，滑鼠停在右側的「統一編號」：左側文件上對應的 8 個小格（合併後的一個欄位）被紅框標出，旁邊顯示值 42364761。"
                "右側依表頭、明細表、合計、其他文字分組，每組內依閱讀順序排列；方法分頁 E1–E5 可以切換，比較分頁並排列出每個欄位在各方法的值。"
                "點欄位會打開詳情抽屜：4 條軌道的裁切圖、N-best、候選證據、E4 旗標、決策模型的機率、閘門分數。"
                "徽章：推導（值由約束算出）、列不平衡、合計不符、決策模型 %、建議人工確認。")
    picture(s, P8 / "webapp_hover_taxid.png", 0.55, 1.3, 8.2, 5.6, align="l")
    text(s, 8.95, 1.35, 3.85, 5.5, bullets([
        "上傳 jpg / png / pdf（最多 5 頁），或點範例；可選擇是否使用決策模型",
        "左：文件＋欄位框（顏色 = 表頭 / 明細 / 合計 / 其他文字；虛線 = 建議人工確認）",
        "右：E1、E1b、E2、E3、E4、E5 分頁與比較表；滑鼠移到任一側，另一側同步標出",
        "詳情：4 條軌道裁切圖、N-best、證據 ev(v)、E4 旗標、決策模型機率、閘門",
        "本機執行：PaddleOCR 在 CPU、決策模型在 GPU（約 9 GB）",
    ], size=12.5), space=7)

    s = S("第一張真實文件：三聯式統一發票填寫範例（3INVOICE）", "10", tag="原創", own="GT：使用者人工轉錄（2026-11-22）",
          notes="這是一張三聯式統一發票的填寫教學範例（紅色的 A–K 與紅框是教學註記）。和合成基準集最大的差異：手寫中文（買受人、品名、大寫金額）、"
                "手寫數字、統編寫在 8 個小格裡、紅色教學註記、蓋章區、空白列的作廢斜線、勾選框，以及大寫金額上的刪除線。"
                "評分範圍是 10 個有角色的欄位；勾選框（應稅 V）與大寫金額的刪除線語意，方法本身不支援，不納入評分，但在結果中說明。")
    picture(s, P8 / "3INVOICE.jpg", 0.55, 1.35, 6.9, 4.1, align="l")
    table(s, [["欄位", "GT（人工轉錄）"], ["A 買受人", "金鋐源管理顧問社"], ["B 統一編號", "42364761"], ["D 開立日期", "中華民國 107 年 6 月 18 日"],
              ["E 品名", "顧問服務費"], ["E 數量 / 單價 / 金額", "1 / 10,000 / 10,000"], ["F 銷售額合計", "10,000"],
              ["G 營業稅", "500"], ["H 總計", "10,500"],
              ["（不評分）課稅別", "應稅 ✓"], ["（不評分）中文大寫", "壹萬零仟伍佰元（其餘劃掉）"]],
          7.7, 1.35, 5.1, col_w=[2.0, 3.1], size=11, row_h=0.42)
    text(s, 0.55, 5.6, 6.9, 1.3, bullets([
        "難點：手寫中文、統編 8 小格、紅色教學註記、作廢斜線、勾選框、刪除線",
        "評分：10 個有角色的欄位（數量 / 單價 / 金額算 3 個）",
    ], size=12.5), space=4)

    s = S("修正前：GT 欄位 0 / 10 —— 問題在版面分析，不在 PaddleOCR", "10", tag="原創",
          notes="左圖是 E1（PaddleOCR 整頁偵測）的 53 個文字行，大部分文字都框到了；漏掉的只有單筆畫的「一」、手寫的「1」、小字「號 樓 室」等。"
                "問題出在把文字行變成欄位的那一步：表頭「名 / 數量 / 單價」被偵測成同一行，中心點只落在「數量」格，於是那格文字變成「名數量單價」，"
                "另外兩格變空，表頭只認到 1 欄（需要 ≥ 2）→ 明細表整個沒建起來；連帶多出一個值為「單價」的假「數量」欄位。"
                "營業稅：OCR 輸出的「税」（U+7A0E）和關鍵字的「稅」（U+7A05）不同字。銷售額合計：關鍵字表只比到「合計」→ 當成總計。")
    picture(s, P8 / "3INVOICE_E1_lines.png", 0.55, 1.35, 5.4, 3.3, align="l")
    text(s, 0.55, 4.6, 5.4, 0.6, "E1 偵測到 53 行；漏框：「一」、手寫「1」、「號 樓 室」", size=11.5, color=SLATE)
    table(s, [["現象", "原因"],
              ["明細表沒認出來", "E1 把三格表頭偵測成同一行，只指派到一格 → 表頭只認到 1 欄"],
              ["數量 1 沒框到", "手寫單筆畫 det 漏框；明細表不存在 → 沒有儲存格當 ROI"],
              ["統編只讀到「6」", "8 小格各自成格；「統一編號：」在格線外，冒號後沒有值"],
              ["營業稅沒標籤", "税（U+7A0E）≠ 稅（U+7A05）；右邊第一格是勾選框"],
              ["銷售額合計 → 總計", "關鍵字沒有「銷售額」，只比到「合計」"],
              ["順序亂", "先列格內、再列格外；格內只依 x 排序"],
              ["K 欄讀成「民的学大」", "多行格整格當成一行讀"],
              ["「C.地」消失", "紅字 > 50% 就整行丟棄"],
              ["買受人讀錯", "{{手寫中文的辨識能力；沒有約束可修正}}"]],
          6.2, 1.35, 6.6, col_w=[2.1, 4.5], size=10.5, row_h=0.5)

    s = S("修正：10 項改動，每一項對應一個失敗原因", "10", tag="原創",
          notes="原則是只改造成問題的程式。1–8 在 layout.py（版面分析），9–10 在 runner.py。"
                "第 1 項是核心：單行格的文字改成用 rec-only 讀整格，不再依賴 E1 文字行的中心點；但比對標籤時 E1 的讀法也保留，"
                "因為章壓在字上時 rec-only 可能讀壞（Cell 11 的「Order t:」），E1 反而讀得到「Order Qty:」。"
                "第 9 項：「1,500 PCS」的 PCS 在限定字元集解碼時被硬轉成 7（1,5007），三條去章軌道一致讀錯，閘門因此自動接受；"
                "做法和冒號前綴相同，把單位在 CTC 時間軸上的時間步設成 blank。"
                "第 10 項：閘門只在數字 / 代碼欄位上校準過，手寫買受人讀錯卻被判自動接受 → 有角色的文字欄位一律建議人工確認。")
    table(s, [["#", "改動", "解決的問題"],
              ["1", "單行格文字 = rec-only 讀整格；標籤 / 表頭比對時 rec-only 與 E1 都試", "表頭跨格合併、「金額」只偵測到「額」"],
              ["2", "多行格拆成各文字行（章字行不計）", "K 欄讀成「民的学大」、大寫金額順序錯"],
              ["3", "一排 ≥ 4 個數字小格合併，各格內部拼接辨識", "統編只讀到一格"],
              ["4", "「標籤：」沒有值 → 同一橫帶右側最近的格或行", "統編標籤沒有連到值"],
              ["5", "異體字正規化（税→稅…）；新增「買受人」「銷售額合計」；數值優先取含數字的格", "營業稅、銷售額合計、買受人"],
              ["6", "紅字過濾：墨水 > 75% 紅色才丟棄", "「C.地」消失"],
              ["7", "欄位依閱讀順序（橫帶 → x）排序", "順序亂"],
              ["8", "被章蓋住且讀得不確定的格 → 再讀去章圖", "章壓在標籤上（Cell 11）"],
              ["9", "數字後的英文單位（PCS、kg）→ CTC blank", "Cell 11 數量 1,5007"],
              ["10", "有角色的文字欄位一律建議人工確認（閘門沒有校準依據）", "讀錯的買受人被判自動接受"]],
          0.55, 1.35, 12.2, col_w=[0.5, 7.2, 4.5], size=11.5, row_h=0.5, align=["c", "l", "l"])

    s = S("修正前後的欄位框", "10", tag="原創",
          notes="左：修正前。表頭「單價」格被當成假的「數量」欄位，兩個「總計」（第一個其實是銷售額合計），營業稅、統編、明細表都沒有角色。"
                "右：修正後。買方、統一編號（8 格合併成一個框）、日期，第 1 列的品名 / 數量 / 單價 / 金額，小計 / 營業稅 / 總計都有正確的角色；"
                "空白列（含作廢斜線）因為沒有讀出任何數字而被丟掉；紅色教學註記（A–K、勿忘我、不要漏勾了）被略過。")
    picture(s, FIGS / "S6_inv3_before_after.png", 0.55, 1.3, 12.2, 4.1)
    text(s, 0.55, 5.55, 12.2, 1.35, bullets([
        "修正前：明細列 0；假的「數量」框在表頭「單價」格上；兩個「總計」；統編、營業稅沒有角色",
        "修正後：統編 8 格合併成一個框；明細 1 列（空白列丟棄）；小計 / 營業稅 / 總計各就各位；紅色教學註記略過",
    ], size=12.5), space=5)

    s = S("結果：GT 欄位 0 / 10 → 9 / 10（逐欄、逐方法）", "10", tag="原創", refs=(47, 48),
          notes="修正前：10 個 GT 欄位沒有一個找得到正確角色（唯一的「總計」框到的是銷售額合計），所以每個方法都是 0/10。"
                "修正後：E1 6、E1b 7、E2 / E3 / E4 / E5 各 9。E1 的錯誤：統編少讀最後的 1、日期讀成 6月/8日、數量沒偵測到、買受人。"
                "數量 1：E1 沒偵測到、E1b（只看原圖）也讀不到，E2 的多軌投票讀出 1，而且 1 × 10,000 = 10,000 和約束一致。"
                "統編 42364761 的檢核：權重 1,2,1,2,1,2,4,1，乘積的各位數字相加，總和 30 可被 5 整除。"
                "營業稅 500 = round(5% × 10,000)，總計 10,500 = 10,000 + 500，整頁約束全部成立。"
                "時間：每頁約 70 秒（E1 29 s、版面分析 10 s、4 軌 rec-only 25 s、E5 4 s），修正前約 115 秒。")
    table(s, [["欄位", "GT", "E1", "E1b", "E2", "E3", "E4", "E5", "閘門（E5）"],
              ["買受人", "金鋐源管理顧問社", "✗", "✗", "✗", "✗", "✗", "{{✗ 金鏡源管理顧問程}}", "人工"],
              ["統一編號", "42364761", "✗ 4236476", "✓", "✓", "✓", "✓", "✓", "自動"],
              ["日期", "中華民國107年6月18日", "✗ 6月/8日", "✓", "✓", "✓", "✓", "✓", "人工（文字）"],
              ["品名", "顧問服務費", "✓", "✓", "✓", "✓", "✓", "✓", "人工（文字）"],
              ["數量", "1", "✗ 漏框", "✗", "✓", "✓", "✓", "✓", "自動"],
              ["單價 / 金額", "10,000 / 10,000", "✓", "✓", "✓", "✓", "✓", "✓", "自動"],
              ["銷售額合計", "10,000", "✓", "✓", "✓", "✓", "✓", "✓", "自動"],
              ["營業稅 / 總計", "500 / 10,500", "✓", "總計 ✗", "✓", "✓", "✓", "✓", "自動"],
              ["**修正後**（10 欄）", "", "**6**", "**7**", "**9**", "**9**", "**9**", "**9**", ""],
              ["修正前（10 欄）", "", "0", "0", "0", "0", "0", "0", ""]],
          0.55, 1.3, 12.2, col_w=[1.75, 2.35, 1.2, 0.8, 0.8, 0.8, 0.8, 2.2, 1.5], size=11, row_h=0.4, hl_rows=(9,))
    eq(s, r"\Sigma = 4\cdot1 + 2\cdot2 + 3\cdot1 + s(6\cdot2) + 4\cdot1 + s(7\cdot2) + s(6\cdot4) + 1\cdot1"
          r" = 4+4+3+3+4+5+6+1 = 30,\quad 30\ \mathrm{mod}\ 5 = 0", 0.6, 5.95, fs=14, max_w=12.0)
    text(s, 0.55, 6.45, 12.2, 0.5, "統編 42364761 的檢核（權重 1,2,1,2,1,2,4,1；s(·) = 兩位數的各位數字和）。營業稅 500 = round(5% × 10,000)；總計 = 10,000 + 500 → 整頁約束成立。",
         size=11.5, color=SLATE)

    s = S("意外發現：rec 結果會隨「和誰同批」改變", "10", tag="原創＋引用", refs=(50, 14),
          notes="PaddleX 的 rec 預設 6 張一批：同批影像高度縮放到 48，寬度補白到同批最寬那張。同一張裁切圖單獨辨識時 CTC 有 40 個時間步，"
                "和寬圖同批時變成 75 個，機率也跟著改變（score 0.84 → 0.61；「51」的 Δlog p −2.17 → −0.70）。推測原因是 rec 的 SVTR 混合層看得到整個寬度（含補白）。"
                "影響：po_131 第 6 列是基準集刻意放的廠商算錯（151 × 845 ≠ 127,558），E4 要在「保留觀察值＋違反約束（λ = 6）」與「51 ＋ 推導單價 2501.14」之間選，"
                "N-best 的證據一變，選擇就翻轉。Phase 7 時網頁上的 E4 = 100% 只是批次雜訊的結果；基準集（模板 ROI）上這一列 E4 本來就錯，由 E5 修正。"
                "網頁改成逐張辨識：結果固定，而且比較快（168 張 72 秒 vs 81 秒）。Phase 5 的基準集是批次辨識的，數字照原樣有效，但含有這類雜訊。")
    table(s, [["po_131 第 6 列數量（GT 151）", "時間步 T", "score", "N-best（Δlog p）"],
              ["單獨辨識", "40", "0.842", "151 (0)、15 (−1.89)、51 (−2.17)"],
              ["和 6 張寬圖同批", "40", "0.842", "151 (0)、15 (−1.89)、51 (−2.17)"],
              ["{{和全部欄位同批}}", "{{75}}", "{{0.612}}", "{{151 (0)、15 (−0.006)、51 (−0.70)}}"]],
          0.55, 1.35, 12.2, col_w=[3.6, 1.6, 1.4, 5.6], size=12, row_h=0.5)
    table(s, [["", "批次 6（預設）", "逐張"], ["168 張裁切圖（po_131）", "81.0 秒", "**71.7 秒**"], ["結果是否隨批次改變", "會", "不會"]],
          0.55, 3.6, 6.0, col_w=[2.6, 1.7, 1.7], size=12, row_h=0.45)
    text(s, 6.85, 3.55, 5.95, 3.35, bullets([
        "{{更正}}：Phase 7 記錄的「網頁 po_131 E4 = 100%」是批次雜訊；逐張辨識後 E4 = 93.33%（與基準集相同），E5 = 100%",
        "網頁改成逐張辨識（runner.RecCache）：結果固定，也比較快",
        "Phase 5 基準集是批次辨識：數字照原樣有效，但含這類雜訊",
        "教訓：比較系統之前，先確認「同一張圖、同一個模型」的輸出可重現",
    ], size=12.5), space=6)
    text(s, 0.55, 5.1, 6.0, 1.7, "原因：同批影像高度縮放到 48、寬度補白到同批最寬那張 → 時間步 T 改變 → CTC 機率改變（推測是 SVTR 混合層看得到補白）。",
         size=12, color=SLATE)

    s = S("回歸測試：其他範例沒有變差", "10", tag="原創",
          notes="每次修改都把網頁的 6 個範例全部重跑。po_047 不變；po_131 的 E4 變化來自批次雜訊（見上一頁），E5 仍是 100%。"
                "Cell 11：被章蓋住的數量從 1,5007 修正為 1,500（第 9 項）。"
                "po_105：單價的表頭格被章完全蓋住，E1 和 rec-only（含去章圖）都讀不到，所以單價欄沒有被認成表頭欄位，單價只能當一般文字，E4 無法用 金額 ÷ 數量 推導；"
                "這不是這次修改造成的，修正前沒有留下 po_105 的紀錄，但舊版同樣依賴 E1 文字，而 E1 在那一格是空的。"
                "Cell 5 與 po_105 修正前沒有記錄數字，表中標為「未記錄」。")
    table(s, [["範例", "內容", "修正前", "修正後", "說明"],
              ["po_047", "一般頁，有 GT", "22/22，E4 100%", "22/22，E4 100%", "不變"],
              ["po_131", "壓力頁，有 GT", "30/30，E4 100%*，E5 100%", "30/30，E4 93.33%，E5 100%", "*批次雜訊；與基準集一致"],
              ["po_105", "壓力頁，有 GT", "未記錄", "26/26，E4 96.15%", "{{單價表頭被章完全蓋住（未解決）}}"],
              ["Cell 11", "紅章 PO（Phase 4）", "總計 ✓、數量 1,5007 ✗", "總計 ✓、數量 1,500 ✓", "單位 PCS → CTC blank"],
              ["Cell 5", "沒有格線的發票", "未記錄", "5 個角色欄位全對", "文字行模式"],
              ["**3INVOICE**", "真實發票範例", "**0/10**", "**9/10**", "手寫買受人仍錯"]],
          0.55, 1.35, 12.2, col_w=[1.4, 2.2, 3.0, 3.0, 2.6], size=11.5, row_h=0.55, hl_rows=(6,))
    text(s, 0.55, 5.4, 12.2, 1.4, bullets([
        "「GT 對到」= 自動找到的欄位框與基準集模板 ROI 的 IoU ≥ 0.5；準確率只算對到的欄位。",
        "Cell 11（Phase 4）、Cell 5（Phase 1）沒有 GT 檔，依產生單據的原始程式寫入的文字判斷（例：Order Qty: 1,500 PCS、Total Payable: $20,484.80）。",
    ], size=12), space=4)

    s = S("決策模型在真實文件上做了什麼", "10", tag="原創", refs=(2,),
          notes="3INVOICE：數字欄位全部被約束鎖住（1 × 10,000 = 10,000、Σ = 10,000、稅 = 5%、總計 = 10,500），所以決策模型沒有被問任何數字題；"
                "它被問了 6 題文字欄位（18 次前向傳播，GPU 約 4 秒）。決策模型只能在 OCR 給的候選中挑選：品名、免稅這種候選裡有正確答案的，它以約 0.9 確認；"
                "買受人的 3 個候選全錯，它仍以 0.87 挑了其中一個——這就是文字欄位一律送人工的原因。地址小字的 3 個候選也全錯，但它的信心只有 0.38，信心值仍有參考價值。"
                "po_131（網頁，逐張辨識）：E4 把第 6 列推成 51 × 2501.14，決策模型以 0.89 選回 151，釘住後重新求解，單價回到觀察值 845——和基準集上的修正機制相同。")
    table(s, [["文件 / 欄位", "選項（OCR 候選）", "機率（3 種排列平均）", "結果"],
              ["3INVOICE 買受人", "金源 / 金融源 / 金鏡源 …管理顧問程", "0.06 / 0.07 / 0.87", "{{3 個候選都錯 → 高信心挑錯}}"],
              ["3INVOICE 地址小字", "張居 / 鄉局 / 鄉張", "0.25 / 0.37 / 0.38", "候選都錯，信心低"],
              ["3INVOICE 品名", "顧問服務費 / 觀習服務費 / 顧習服務費", "0.88 / 0.05 / 0.07", "確認正確值"],
              ["3INVOICE 免稅", "免税 / 免说 / 免", "0.90 / 0.05 / 0.05", "確認"],
              ["3INVOICE 勾選 ✓", "V / 一 / v", "0.47 / 0.05 / 0.48", "打平（是符號，不是文字）"],
              ["3INVOICE 大寫金額", "3 個版本（差在刪除線）", "0.59 / 0.13 / 0.28", "選 E4 的值；刪除線語意不在選項中"],
              ["**po_131 第 6 列數量**", "51 / 151 / 15", "0.06 / **0.89** / 0.06", "**修好**：151 → 重新求解，單價回到 845"]],
          0.55, 1.35, 12.2, col_w=[2.6, 4.0, 2.4, 3.2], size=11.5, row_h=0.5, hl_rows=(7,))
    text(s, 0.55, 5.5, 12.2, 1.4, bullets([
        "數字欄位被約束鎖住 → 決策模型{{沒有被問任何數字題}}；它只處理「算術分不出、只能看圖」的情況",
        "它只能在 OCR 候選中挑選：候選裡沒有正確答案時（手寫買受人），它會高信心地挑錯 → 文字欄位必須送人工",
    ], size=12.5), space=5)

    s = S("Phase 7–8 小結：真實文件的瓶頸在哪裡", "10", tag="原創",
          notes="合成基準集上的瓶頸是辨識（被章蓋住、手寫數字），所以 E2–E5 的設計都在處理辨識；第一張真實文件顯示，真實文件的第一個瓶頸是版面——"
                "欄位沒有找對，後面的方法都用不上。版面修好之後，剩下的瓶頸是手寫中文自由文字：沒有約束、決策模型也只能在錯的候選中挑。"
                "這只是一張文件，結論需要 20–30 張真實文件驗證。")
    for i, (title, items, col) in enumerate([
            ("已解決", ["版面分析的 7 類錯誤（表頭跨格、小格、異體字、關鍵字、順序、多行格、紅字過濾）",
                        "單位後綴（1,5007 → 1,500）", "rec 的批次雜訊（逐張辨識）", "讀錯的文字欄位被判自動接受"], GREEN),
            ("仍未解決", ["手寫中文自由文字（買受人）", "det 漏框：單筆畫的「一」、小字「號 樓 室」",
                          "勾選框、刪除線（大寫金額）", "被章完全蓋住的表頭（po_105 的單價）"], SEAL),
            ("教訓", ["基準集的瓶頸是辨識；真實文件的第一個瓶頸是版面",
                      "決策模型只能挑候選，救不了「候選全錯」", "同一張圖、同一個模型，輸出也可能隨批次改變 → 先確認可重現",
                      "只有 1 張真實文件 → 需要 20–30 張"], NAVY)]):
        x = 0.55 + i * 4.12
        rect(s, x, 1.4, 3.92, 5.4, fill=LIGHT, radius=0.05)
        text(s, x + 0.2, 1.5, 3.6, 0.5, title, size=17, bold=True, color=col)
        text(s, x + 0.2, 2.1, 3.6, 4.6, bullets(items, size=15), space=14)


def _p17_claim():
    """Phase 17 的全資料集成對比較（phase17_results/eval_final.json）→ 結論用的句子（依結果產生，不手寫數字）。"""
    import json
    p = PROJ / "phase17_results" / "eval_final.json"
    if not p.exists():
        return "Phase 17 全資料集比較：結果檔不存在"
    ev = json.loads(p.read_text(encoding="utf-8"))
    n_docs = sum(v.get("n_docs", 0) for v in ev.values())
    ge, worse = [], []
    for ds, v in ev.items():
        ok = True
        for m in ("values", "slots"):
            if m in v and not (m == "slots" and ds in ("NTNU", "VAT")):
                pr = v[m]["pairs"]["E4->E5p"]
                ok &= pr["B_only"] >= pr["A_only"]
        (ge if ok else worse).append(ds)
    sup = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")

    def sci(p):                                       # 2.1e-19 → 2 × 10⁻¹⁹
        if p >= 0.001:
            return f"{p:.2g}"
        m, e = f"{p:.0e}".split("e")
        return f"{m} × 10{str(int(e)).translate(sup)}"

    def t(ds):
        pr = (ev.get(ds) or {}).get("values", {}).get("pairs", {}).get("E4->E5p")
        if not pr:
            return "—"
        return f"{pr['diff'] * 100:+.2f} pp（+{pr['B_only']} / −{pr['A_only']}，p = {sci(pr['p_mcnemar'])}）"
    head = (f"{len(ev)} 個資料集 {n_docs:,} 份上，知識層優先的 E5 都不比 E4K 差" if not worse else
            f"{len(ev)} 個資料集 {n_docs:,} 份：{len(ge)} 個不比 E4K 差（{'、'.join(worse)} 較差）")
    return head + f"；測試集 WildReceipt {t('WildReceipt')}、FATURA {t('FATURA')}"


# =====================================================================================  11. 總結
def part10():
    D.section("28", "總結", "取捨總表、預期與實際、結論、限制、下一步", ["方法取捨總表", "預期 vs 實際", "結論與限制", "下一步"])

    s = S("方法取捨總表（1 / 2）：Cell 1 → Phase 12", "28", tag="原創",
          notes="把整個實驗的決策串起來。每一個「放棄」都有對應的數據證據；每一個「保留」都在下一階段被重新驗證。"
                "Phase 7–8：真實文件（3INVOICE）推翻了「用 E1 文字行的中心點指派儲存格」與「rec 批次辨識」兩個做法。"
                "Phase 11：三個外部模型單獨都不夠（最好 82.4%），但 OCRia-1 當第二讀者、配合約束與整頁轉錄裁判，到 96.7%。"
                "Phase 12：回到零 VLM，用發票制度與登記資料「選擇 / 推導」，到 95.6%；決策模型在真實單據上沒有再加分。"
                "Phase 14 之後的取捨在下一頁。")
    table(s, [["階段", "保留 / 採用", "放棄", "依據"],
              ["Cell 1–4", "讀取–查核–修正、防呆回退、只處理存疑區塊", "—", "Drex 架構"],
              ["Cell 5 → 6", "改用有 GT 的 FUNSD", "合成發票（太簡單）", "兩系統完全相同"],
              ["Cell 7 → 8", "先檢查校準再相信門檻", "以 Numeric EM 單一指標選 τ", "NED 每個 τ 都下降"],
              ["Cell 8 → 9", "多軌純 OCR + 分歧觸發仲裁", "P(Yes) 門檻、生成式 VLM 修正器", "AUROC 0.45；零 VLM 要求"],
              ["Cell 10 → 11", "紅章濾除軌（HSV + 暗墨保護）", "—", "台灣 PO 的紅章痛點"],
              ["Cell 11 → 12", "CTC 第二名候選的想法", "—", "形近字是常見錯誤"],
              ["診斷 → Phase 5", "ROI rec-only、類別 hook、約束求解、SGR、去偏", "加寬圖重讀、instance hook、FUNSD", "F1–F9"],
              ["E4 → E5", "只問約束鎖不住的欄位", "問所有格式欄位與違反約束的列", "第一版 259 次呼叫多數無益"],
              ["E5 → 大樣本", "原生 one-way 格式、循環排列去偏", "「prompt 格式不重要」的結論", "29 比 4、14 比 1"],
              ["Phase 7 → 8", "rec-only 讀整格＋E1 雙讀法、小格合併、逐張辨識、文字欄位送人工", "E1 中心點指派儲存格、rec 批次 6", "3INVOICE 0/10 → 9/10；批次雜訊"],
              ["Phase 10", "CTC 機率簡併繁、紅字改歸「章 / 紅字」組、一頁多張單據切開、閘門硬規則", "紅字一律丟掉、只找第一個表頭", "PDF 9 張主要欄位都抓到"],
              ["Phase 11", "OCRia-1 當第二讀者（E6）、整頁轉錄當裁判、規則修正（大寫、勾選、收銀機）", "外部模型單獨使用（最好 82.4%）", "E6 96.7%；聯集上限 89.6%"],
              ["Phase 12", "零 VLM 領域知識層（統編登記、算術、日期文法、已知買受人…）", "「一定要 VLM 才到 95%」的假設", "E4 ＋ 知識層 95.6%、退步 0"]],
          0.55, 1.3, 12.2, col_w=[1.6, 5.0, 3.0, 2.6], size=10.5, row_h=0.34)

    s = S("方法取捨總表（2 / 2）：Phase 14 → Phase 33", "28", tag="原創",
          notes="Phase 14–21 的取捨。Phase 18：NPU 能跑，但偵測模型編譯不了、FP16 又改變 CTC 的排序，比 OpenVINO CPU 又慢又不準 → 沒有 NVIDIA 時預設 OpenVINO CPU。"
                "Phase 19：固定欄位的錯主要是讀到了但放錯 → 規則 ＋ 幾何的 key → value 配對、配對的信心仲裁、店名行排序器；"
                "低門檻補框沒有效、算術「還原」規則在 FATURA 測試集 10 錯 0 對 → 都拿掉；LayoutXLM 是非商業授權 → 不用。"
                "Phase 20：台灣單據加詞庫、交通票證規則與單位退避；地址排序器只補空的；key 分類器補詞庫的長尾；明細以金額為錨點（P3 接法）；"
                "LiLT 取代梯度提升樹選店名行（梯度提升樹留作備援）；更多訓練資料的梯度提升樹 v2 沒有比較好；營養標示論文的行聚類取代「同一列」判斷時每個 α 都變差，"
                "只在車票的閱讀順序保留。"
                "Phase 21：key 讀錯用辨識模型自己的 CTC 機率（字形相似度分不出讀錯的字）；放大只在字高 < 14 px；勾選框只接選項型 key；"
                "兩版凍結後在沒看過的台灣單據（Commons 40 張）各跑一次。")
    table(s, [["階段", "保留 / 採用", "放棄", "依據"],
              ["Phase 14", "GPU 版 PaddleOCR、VLM 另一程序 ＋ 編譯、E6 只讀整頁、核銷固定欄位、電子發票 QR", "CPU PaddleOCR、逐欄裁切重讀、E5（GPU 模式）", "零 VLM 1.2–4.5 s / 頁；E6 13–39 s、98.4%"],
              ["Phase 15", "欄位角色排序器（國外）、版型記憶、第二辨識模型、環狀章展開 ＋ 街道表", "生成式方法（OCR-free、PILOT、STNet）", "國外 72.3% → 81.7%；版型 97.4%；章上地址 0 → 78%"],
              ["Phase 16–17", "決策模型獨立程序（GPU 模式也有 E5）、知識層優先的決策、手寫日期只補新框、版型記憶的金額 / 地址只補空的",
               "決策模型排在知識層之前、覆蓋式版型轉移、店章名稱查登記（沒有收益）", "6 資料集成對比較；師大 97.8%"],
              ["Phase 18", "可攜執行環境、純 cmd、區網、OpenVINO CPU（沒有 NVIDIA 時）、模型輪流使用、決策模型延遲載入",
               "NPU / 內顯當預設（偵測編譯不了、FP16 改變 CTC 排序）", "OpenVINO 97.80%、13.8 s；NPU 93.96%"],
              ["Phase 19", "通用 key → value 配對（規則 ＋ 幾何）、配對的信心仲裁、店名行排序器、算術補小數點",
               "低門檻補框、算術「還原」規則、LayoutXLM（非商業授權）", "FATURA 測試 83.6% → 97.3%；還原 10 錯 0 對"],
              ["Phase 20", "台灣詞庫 ＋ 交通票證 ＋ 單位退避、地址排序器（只補空的）、key 分類器、明細錨點（P3）、LiLT 店名行（樹當備援）",
               "梯度提升樹 v2（更多資料）、論文的行聚類取代「同一列」判斷", "台灣配對 22.9% → 75.0%；LiLT +71 / −17；行聚類 −92 / +12"],
              B21.tradeoff_row(), B22.tradeoff_row(), B23.tradeoff_row(), B30R.tradeoff_row(), B32.tradeoff_row(), B33.tradeoff_row()],
          0.55, 1.3, 12.2, col_w=[1.6, 5.0, 3.0, 2.6], size=8.5, row_h=0.42)

    s = S("預期 vs 實際", "28", tag="原創",
          notes="逐條對照事前寫下的假設。大多數成立；沒有成立的地方（E3 在蓋章欄位、prompt 格式、網頁 po_131 的 E4）都找到了原因。"
                "Phase 7–8：自動版面分析在合成 PO 上可以完全對回模板，但第一張真實文件修正前是 0/10。"
                "Phase 11–12：VLM 文件解析模型單獨使用不如預期；融合超過了單純投票的上限；而零 VLM 的知識層推翻了「一定要 VLM 才能到 95%」的假設。")
    table(s, [["假設（事前）", "實際結果", "成立？"],
              ["P(Yes) 能分辨 OCR 對錯（Phase 2–3）", "AUROC 0.452；最高信心區間只有 25.8% 正確", "✗"],
              ["分歧觸發能降低過度修正（Cell 10）", "1.17–4.81% → 0.52%", "✓"],
              ["E1b ≥ E1（ROI 是公平基準）", "92.78% vs 91.20%（E1 顯著較差）", "✓"],
              ["E2 多數決在蓋章欄位提升", "62.0% → 78.3%", "✓"],
              ["E3 限定字元集進一步提升", "整體 95.03% → 94.34%，蓋章 78.3% → 72.0%；手寫 92.4% → 94.2%", "部分"],
              ["E4 約束求解大幅提升", "92.78% → 99.31%（227 比 9，p = 10⁻⁵⁵）", "✓"],
              ["決策模型需要 ≥ 95% 才有淨增益", "選擇題 98.3%；E5 修好 14、改壞 1", "✓"],
              ["prompt 格式影響不大（E5 之後的初步結論）", "大樣本：native vs letter 29 比 4（p = 1.1 × 10⁻⁵）", "✗（已更正）"],
              ["人工介入大幅下降", "α = 1%：10.07 → 0.20 → 0.04 欄/頁", "✓"],
              ["自動版面分析可以用在真實文件（Phase 7 只驗證過合成 PO）", "3INVOICE 修正前 0/10；修正 10 項後 9/10（手寫買受人仍錯）", "部分"],
              ["網頁上 po_131 E4 = 100%（Phase 7 的紀錄）", "批次雜訊；逐張辨識後 93.33%（與基準集相同），E5 100%", "✗（已更正）"],
              ["VLM 文件解析模型可以直接取代我們的管線（Phase 11）", "OCRia-1 82.4%、Nemotron 56.0%、nano 23.1%（我們 Phase 10 70.3%）", "✗"],
              ["融合能超過兩個讀者的聯集（E4 規則版 ∪ OCRia-1 整頁 = 96.2%）", "E6 96.7%：裁切重讀與補漏提供整頁轉錄沒有的資訊", "✓"],
              ["不用 VLM 到不了 95%（Phase 11 之後的看法）", "E4 ＋ 知識層 95.6%（零 VLM、零 LLM）", "✗（已推翻）"]],
          0.55, 1.3, 12.2, col_w=[4.4, 6.2, 1.6], size=10, row_h=0.36)

    s = S("預期 vs 實際（Phase 14–19）", "28", tag="原創",
          notes="Phase 14–19 的假設與結果。Phase 17 的三條：(1) Phase 12 的「有了知識層之後決策模型沒有幫助」只在師大成立，而且是因為順序：知識層優先後，"
                "決策模型在國外收據上顯著加分（WildReceipt 測試集 p = 2 × 10⁻¹⁹），在師大持平；(2) 版型記憶在合成的 FATURA 上很好，真實收據上位置會變；"
                "(3) Phase 14 的整頁低門檻偵測失敗了，但「只補新框 ＋ 日期文法」可以救回手寫日期。"
                "Phase 18 的兩條：NPU 沒有加速 OCR（偵測編譯不了、FP16 改變 CTC 排序，少對 7 欄）；模型輪流使用的峰值只少 0.55 GB，"
                "因為峰值由最大的單一模型決定，效果在工作之間（10.9 → 0.97 GB）。Phase 19 的兩條：漏框不是瓶頸（錯的固定欄位 82–100% 是讀到但放錯 / 空白，"
                "補框也只補回少數）；不用訓練的規則 ＋ 幾何配對在沒看過的資料上與開發集差不多，FATURA 測試集的固定欄位 83.6% → 97.3%。")
    table(s, [["假設（事前）", "實際結果", "成立？"],
              ["E6 的增益來自逐欄裁切重讀（Phase 14 之前）", "離線模擬：裁切重讀貢獻 0，增益來自整頁轉錄的補抓", "✗（已更正）"],
              ["E6 可以在 45 秒內（Phase 14 目標）", "每頁 12.9–38.7 s（GPU PaddleOCR ＋ 編譯解碼 ＋ 只讀整頁），98.4%", "✓"],
              ["學到的分類器比規則好（P09 的結論，Phase 15）", "國外 4 資料集 72.3% → 81.7%；SROIE 店名退步（規則本來就準）", "✓（部分）"],
              ["SVTRv2 比 PP-OCRv6 好（Phase 15）", "難例 0 / 8（PP-OCRv6 2 / 8）；同系列 RepSVTR 當額外候選有用", "✗"],
              ["環狀章要靠 VLM 才讀得到（Phase 12 的看法）", "極座標展開（零 VLM）：合成章上地址 0% → 78%；n06 地址加街道表讀對", "✗（已推翻）"],
              ["有了知識層之後決策模型沒有幫助（Phase 12）", "Phase 11 版（決策在知識層之前）師大少 1 欄；知識層優先：師大持平、WildReceipt 測試集 +0.77 pp（p = 2 × 10⁻¹⁹）",
               "✗（順序決定）"],
              ["版型記憶能用在真實單據（Phase 15，FATURA 97.4%）", "SROIE 同一家店：覆蓋式 65.3% → 52.1%（金額隨品項移動、地址跨行）→ 金額 / 地址只補空的", "✗（已修正）"],
              ["低門檻偵測能救回漏掉的手寫（Phase 14：整頁換門檻 95.6% → 86.8%）", "只補新框 ＋ 日期文法 ＋ 期別：n02 / n03 / n07 補回，182 欄 97.8%、退步 0", "✓（只補不換）"],
              ["店章名稱可以查營業登記名稱補救（p.174 #3）", "n06 的店不在登記資料；n01 差 2 字、候選裡沒有 → 沒有收益（誤改 0）", "✗"],
              ["NPU 能加速 PaddleOCR（Phase 18 的要求）", "偵測在 NPU 編譯不了、rec 的 FP16 改變 CTC 排序：93.96%（−7 欄）、22.9 s / 份；OpenVINO CPU 97.80%、13.8 s",
               "✗"],
              ["模型輪流使用能降低峰值記憶體（Phase 18）", "峰值 11.05 → 10.50 GB（由最大的模型決定）；效果在工作之間：10.9 → 0.97 GB", "部分"],
              ["減少漏框能提升欄位正確率（Phase 19 的要求）", "錯的固定欄位 82–100% 是讀到但放錯 / 空白；低門檻補框：收據只補回少數、增值税发票全是假框 → 不啟用",
               "✗"],
              ["不用訓練的 key → value 配對能用在沒看過的格式（Phase 19）", "保留驗證 WildReceipt train 78.4%、CORD dev 75.9%（開發集 80.2% / 70.9%）；"
               "FATURA 測試集固定欄位 83.6% → 97.3%", "✓"]],
          0.55, 1.3, 12.2, col_w=[4.4, 6.2, 1.6], size=10, row_h=0.4)

    s = S("預期 vs 實際（Phase 20）", "28", tag="原創",
          notes="Phase 20 的假設與結果。Phase 19 的下一步裡，key 分類器與明細錨點如預期有效，而且在沒看過的資料（CORD dev、WildReceipt test）上也成立；"
                "地址排序器選對行，但字串的組合不如規則準，所以只補空的；更多訓練資料沒有讓梯度提升樹變好，換成 LiLT 才有顯著進步，但固定欄位只多 0.2–0.7 pp。"
                "Phase 19 的配對直接用在台灣車票與乘車證明只有 22.9%，要補詞庫、交通票證規則與單位退避。營養標示論文的行聚類在我們的「同一列」判斷每個 α 都變差，"
                "因為我們的配對本來就不靠 OCR 的輸出順序，只有車票靠閱讀順序推欄位的地方有用。"
                "最後一列是部署包實測時才發現的：部署包的 runtime 沒有像 dev 環境那樣換掉 paddle 的舊 DLL，網頁程序先載入 paddle，"
                "之後 import torch 失敗，LiLT 沒有報錯而是靜默退回梯度提升樹；改成載入 PaddleOCR 前先 import torch，部署 runtime 的結果就與 dev 完全相同。"
                "教訓：可選元件的退回要留下紀錄，部署包要用它自己的 runtime 驗證。")
    table(s, [["假設（事前）", "實際結果", "成立？"],
              ["key 分類器能補詞庫的長尾（Phase 19 下一步 #4）", "配對 CORD 76.5 → 80.6%；保留的 CORD dev 75.9 → 79.1%（沒用來訓練）", "✓"],
              ["以金額為錨點能抽出沒有格線的明細（#7）", "CORD 品名 8.8 → 74.1%；錨點規則沒看過的 WildReceipt test 51.5 → 62.1%（接法 P3）", "✓"],
              ["地址行排序器能補最弱的欄位（#2）", "選對行（相似 93–100%），但完全相同不如規則 → 只補空的：SROIE 地址 +15、WildReceipt +75", "部分"],
              ["更多訓練資料能讓店名排序器變好（#3）", "302 → 1,480 份：SROIE −2.1、WildReceipt +2.8、FATURA −0.2 pp（平均打平）→ 維持 v1", "✗"],
              ["LiLT（只吃文字 ＋ 框）比手工特徵的樹好（#5）", "店名行 86.2 → 88.1%（+71 / −17，p = 5 × 10⁻⁹）；固定欄位只多 0.2–0.7 pp；FATURA 的進步只來自 2 個版型", "✓（幅度小）"],
              ["Phase 19 的配對能直接用在台灣車票 / 乘車證明", "Phase 19 的程式 22.9%；加詞庫、交通票證規則、單位退避 → 75.0%（開發集）", "✗（要補規則）"],
              ["營養標示論文的行聚類能改善「同一列」的判斷", "每個 α 都變差（α = 0.4：−92 / +12）；只在車票的閱讀順序有用（直接排序 −5 / +0）", "✗（部分保留）"],
              ["新電腦的 dev 環境能直接重現舊結果", "DLL 衝突（paddle 附的 libiomp5md.dll）、快取的絕對路徑 → 修正後完全重現", "✓（修正後）"],
              ["部署包裡的 LiLT 與開發環境一樣運作", "部署 runtime 先載入 paddle → import torch 失敗 → LiLT 靜默退回梯度提升樹；"
               "改成先 import torch → 與 dev 完全相同", "✗（修正後 ✓）"]],
          0.55, 1.3, 12.2, col_w=[4.2, 6.4, 1.6], size=10.5, row_h=0.52)

    B21.expect_p21(D, S)
    B22.expect_p22(D, S)
    B23.expect_p23(D, S)
    B30R.expect_p30r(D, S)
    B32.expect_p32(D, S)
    B33.expect_p33(D, S)

    s = S("結論（1 / 3）", "28", tag="原創",
          notes="回答研究問題。第一點是直接答案；第二點說明增益從哪裡來；第三點是決策模型的定位；第四點是方法論上的教訓；"
                "第五點是真實文件帶來的新認識。第六到十點在下一頁，第十一到十三點（Phase 21）在再下一頁。")
    text(s, 0.55, 1.3, 12.2, 5.6, [
        {"t": "1. 研究問題的答案是肯定的（合成基準集）", "size": 15, "bold": True, "color": SEAL, "space": 2},
        {"t": "零 VLM 的 PaddleOCR + 決策模型（E5）：92.78% → 99.70%（231 比 0）；比不用決策模型的 E4 多修 14、改壞 1（p = 9.8 × 10⁻⁴）；α = 1% 時人工介入 10.07 → 0.04 欄 / 頁。", "size": 12.5, "space": 9},
        {"t": "2. 增益主要來自「把便宜而可靠的資訊用到極限」", "size": 15, "bold": True, "color": NAVY, "space": 2},
        {"t": "緊貼 ROI 的多軌 OCR、限定字元集 CTC 候選、領域約束求解、選擇性閘門 → E4 99.31%。真實單據也一樣：知識層（發票制度、登記資料）把零 VLM 推到 95.6%（Phase 15 96.2%、Phase 17 97.8%）。", "size": 12.5, "space": 9},
        {"t": "3. 決策模型：只在候選中挑選的視覺仲裁者 —— 要排在知識層之後", "size": 15, "bold": True, "color": NAVY, "space": 2},
        {"t": "合成基準集修最後 0.4 pp；師大 +2.8 pp（沒有知識層時）。Phase 17：" + _p17_claim() + "。候選全錯時救不回來。", "size": 12.5, "space": 9},
        {"t": "4. 方法論教訓", "size": 15, "bold": True, "color": NAVY, "space": 2},
        {"t": "先驗證「量測本身」（hook、裁切、prompt 格式、rec 批次、評分腳本的數字邊界）再比較系統；每個百分比都要寫明資料集與欄位範圍。", "size": 12.5, "space": 9},
        {"t": "5. 真實文件的瓶頸：先是版面，再是手寫中文", "size": 15, "bold": True, "color": NAVY, "space": 2},
        {"t": "3INVOICE 0/10 → 9/10、核銷 PDF 9 張主要欄位都抓到；剩下的錯集中在手寫中文與環狀印章（Phase 15 用極座標展開讀環狀章）。", "size": 12.5},
    ], line=1.05)

    s = S("結論（2 / 3）", "28", tag="原創",
          notes="第六、七點是 Phase 11–17：VLM 的價值與代價，以及零 VLM 也能到 95% 以上的條件；"
                "第八點是 Phase 15：學到的欄位角色（只選不生成）、版型記憶、公開資料當詞典（街道表）、環狀章展開。"
                "第九點是 Phase 18–19：沒有 NVIDIA GPU 時，換推論引擎（OpenVINO CPU）不改變準確率；NPU 的 FP16 會改變 CTC 候選的排序，所以不用。"
                "國外與大陸單據的固定欄位，錯誤主要是讀到了但放錯欄位，用不需要訓練的規則 ＋ 幾何配對與店名行排序器（都是零 VLM）就大幅改善，"
                "FATURA 測試集 83.6% → 97.3%、增值税发票 18.1% → 97.7%；師大的固定欄位不變。"
                "第十點是 Phase 20：沒看過的台灣格式主要缺詞庫與「沒有 key 的值」；LiLT 選店名行顯著較好但幅度小；"
                "營養標示論文的行聚類解決的是 OCR 的輸出順序，我們的配對不靠輸出順序，所以只在車票的站名先後保留。")
    text(s, 0.55, 1.3, 12.2, 5.6, [
        {"t": "6. VLM（OCRia-1）的價值與代價（Phase 11）", "size": 15, "bold": True, "color": NAVY, "space": 2},
        {"t": "單獨 82.4%，當第二讀者的 E6 96.7%（加知識層 98.4%），手寫 95%；代價是 10 GB VRAM、每頁 +10–35 s（Phase 14 前 +40–190 s）、會自己補字。", "size": 12, "space": 7},
        {"t": "7. 不用 VLM / LLM 也能 ≥ 95%（Phase 12–17，開發集）", "size": 15, "bold": True, "color": SEAL, "space": 2},
        {"t": "E4 ＋ 領域知識層 95.6% → 96.2% → 97.8%（手寫日期只補新框）：只在 OCR 候選中選、或由登記資料 / 算術 / 文法推導，不生成新字；剩下 4 個錯：手寫 2、印章 2。", "size": 12, "space": 7},
        {"t": "8. 學到的角色、記住的版型、公開資料當詞典（Phase 15）", "size": 15, "bold": True, "color": NAVY, "space": 2},
        {"t": "欄位角色排序器（ExTTNet 的特徵 ＋ Mifsud et al. 的「分類器 ＋ 規則」）國外 72.3% → 81.7%、版型記憶（Sampaio & Maxcici 的版型分群）FATURA 97.4%、"
              "第二辨識模型（SVTRv2 系列）、環狀章展開 ＋ 街道表（本專案；章上地址 0% → 78%）；核銷固定欄位零 VLM 85.6%、E6 87.5%。", "size": 12, "space": 7},
        {"t": "9. 部署與跨格式的 key → value（Phase 18–19，零 VLM）", "size": 15, "bold": True, "color": NAVY, "space": 2},
        {"t": "沒有 NVIDIA 時 OpenVINO CPU 與 Paddle 同為 97.8%、每份 13.8 s（NPU 的 FP16 改變 CTC 排序 → 93.96%，不用）；固定欄位的錯主要是「讀到但放錯」→ "
              "規則 ＋ 幾何的 key → value 配對 ＋ 店名行排序器：FATURA 測試 83.6% → 97.3%、增值税发票 18.1% → 97.7%，師大不變。", "size": 12, "space": 7},
        {"t": "10. 台灣單據與文獻方法的取捨（Phase 20，零 VLM）", "size": 15, "bold": True, "color": SEAL, "space": 2},
        {"t": "沒看過的台灣格式（車票、乘車證明）主要缺詞庫與「沒有 key 的值」→ 詞庫 ＋ 交通票證 ＋ 單位退避：配對 22.9% → 75.0%（開發集）；"
              "LiLT 選店名行顯著較好（+71 / −17）但固定欄位只多 0.2–0.7 pp；營養標示論文的行聚類解決 OCR 的輸出順序，我們的配對不靠輸出順序 → 只在車票的站名先後保留。", "size": 12},
    ], line=1.05)

    B21.conclusions_p21(D, S)
    B22.conclusions_p22(D, S)
    B23.conclusions_p23(D, S)
    B30R.conclusions_p30r(D, S)
    B32.conclusions_p32(D, S)
    B33.conclusions_p33(D, S)

    s = S("限制", "28", tag="原創",
          notes="最大的限制是資料：合成資料雖然可控，但和真實 PO 有差距；真實文件目前只有 1 張。第二是 ROI：基準集由模板提供，"
                "網頁的自動版面分析只在 6 份文件上驗證，門檻是看過這些文件後設定的。"
                "第三是統計上的：E5 只修好 14 個欄位，幅度估計不精確；Phase 5 的 rec 是批次辨識，結果含補白雜訊。"
                "第四是方法上的：求解器參數與 E5 呼叫政策都在同一份基準集上設計，雖然決策模型本身沒有調參、而且另外回報了沒看過的頁面，但仍需要獨立資料驗證。"
                "Phase 15 另外的限制：版型記憶（FATURA）與環狀章的受控測試都是合成資料；國外排序器用弱標籤（候選的值與標註相同就算正例）；"
                "K9 在 n06 的選擇靠 CTC 機率 6.8 倍的差距（門檻 5 倍），裁切方式不同機率就會變。"
                "Phase 18–19 另外的限制：部署包的 GPU 模式沒有從 cmd 版實測（外接 GPU 沒有接上）；區網只在本機用區網 IP 測，不能證明其他電腦連得到；"
                "配對規則是看著增值税发票、WildReceipt、CORD 的錯誤調的，乾淨的測試只有 FATURA（合成），而算術「還原」規則是看了 FATURA 測試集的結果才拿掉的。"
                "Phase 20 另外的限制：台灣 15 張與師大一樣是開發集，GT 由子代理看圖轉錄；明細的接法 P3 是看了 CORD 的結果才改的（用沒看過的 WildReceipt test 確認）；"
                "LiLT 在 FATURA 的 26 個進步只來自 2 個版型，版型層級的信賴區間含 0。")
    for i, (title, items) in enumerate([
            ("資料", ["合成資料：MNIST 數字 ≠ 台灣手寫（沒有國字大寫金額、沒有劃線更正）", "FUNSD 的結論受行級 / 詞級標籤雜訊影響",
                      "真實文件：3INVOICE、核銷 PDF（沒有逐字 GT）、師大 10 張（182 個確定欄位）", "{{師大 10 張是開發集}}：規則與知識層是看著它們設計的",
                      "版型記憶（FATURA）與環狀章的受控測試是合成資料（Phase 15）",
                      "Phase 19：乾淨的測試只有 FATURA（合成）；配對規則看著增值税发票、WildReceipt、CORD 調",
                      "Phase 20：{{台灣 15 張也是開發集}}；GT 由子代理看圖轉錄"]),
            ("設計", ["基準集的欄位 ROI 由模板提供（oracle）→ 只量辨識", "自動版面分析的門檻是看過這些文件後設定的",
                      "知識層依賴：營業登記只涵蓋營業中的營業人；已知買受人要依單位設定", "E6 依賴 OCRia-1（授權：大組織商用需另外授權）",
                      "國外排序器用弱標籤訓練（值與標註相同 = 正例）；SROIE 店名退步",
                      "Phase 17：E5p 規則看過 SROIE（開發集）後修正一次；乾淨的測試集只有 WildReceipt、FATURA；手寫日期補框只在師大 3 張上驗證",
                      "Phase 18–20：部署包的 GPU 模式沒有從 cmd 版實測；算術「還原」規則看了 FATURA 測試集才拿掉；明細接法 P3 看過 CORD 才改"]),
            ("統計與量測", ["E5 只修好 14 個欄位：CI 下限 +0.12 pp > 0，但幅度不精確", "α = 0.5% 無法保證：需要 ≥ 100 頁校準集",
                            "師大 182 欄位：1 個欄位 ≈ 0.55 pp；零 VLM 97.8% vs E6 98.4% 差 1 個欄位",
                            "信心度：國外資料集已用 isotonic 校準（ECE 0.137 → 0.022）；師大單據還沒有；自動接受的保證跨版型 / 店家不成立（α = 5% 實際 6.8%）",
                            "K9 在 n06 靠 CTC 機率 6.8 倍的差距（門檻 5 倍）：餘裕不大",
                            "LiLT 在 FATURA 的 26 個進步只來自 2 個版型（版型層級的 CI 含 0）"])]):
        x = 0.55 + i * 4.12
        rect(s, x, 1.4, 3.92, 5.4, fill=LIGHT, radius=0.05)
        text(s, x + 0.2, 1.5, 3.6, 0.5, title, size=17, bold=True, color=NAVY)
        text(s, x + 0.2, 2.1, 3.6, 4.6, bullets(items, size=11 if len(items) > 6 else (12 if len(items) > 5 else 12.5)),
             space=4 if len(items) > 6 else (6 if len(items) > 5 else 8))

    B21.limits_p21(D, S)
    B22.limits_p22(D, S)
    B23.limits_p23(D, S)
    B30R.limits_p30r(D, S)
    B32.limits_p32(D, S)
    B33.limits_p33(D, S)

    B33.next_steps(D, S)


# =====================================================================================  附錄
def appendix():
    D.section("附", "附錄", "參考文獻（含使用頁）與符號表", ["參考文獻：每一筆標出在哪幾頁使用", "符號與縮寫表"])
    ks = sorted(REFS)
    per = 15
    for c in range(0, len(ks), per):
        chunk = ks[c:c + per]
        s = S(f"參考文獻（{c // per + 1} / {(len(ks) + per - 1) // per}）", "附",
              notes="每一筆後面列出使用頁（簡報頁碼）。標記「原創」的頁面是本研究自己的設計；引用他人方法的頁面都在頁尾列出出處。")
        paras = []
        for k in chunk:
            pages = sorted(set(D.ref_use.get(k, [])))
            pg = "、".join(str(p) for p in pages) if pages else "—"
            paras.append({"t": f"**[{k}]** {REFS[k][1]}　（使用頁：{pg}）", "size": 10.5, "space": 3})
        text(s, 0.55, 1.3, 12.2, 5.6, paras, line=1.05)

    s = S("符號與縮寫表", "附",
          notes="簡報中出現的主要符號。")
    table(s, [["符號", "意義", "符號", "意義"],
              ["E1 / E1b", "整頁 OCR / ROI 只辨識一次（純 OCR 基準）", "STP", "整頁所有欄位都正確的比例"],
              ["E2 / E3", "多數決 / 限定字元集 + N-best", "ev(v)", "候選 v 的證據分數（最大 4.5）"],
              ["E4 / E5", "+ 約束求解 / + 決策模型", "ε_f、λ", "推導值機率、違反約束的代價（λ = 6）"],
              ["P ∈ ℝ^{T×V}", "CTC 機率矩陣（T 時間步、V 字典）", "m_j", "第 j 個字元的 margin（第一名 − 第二名）"],
              ["𝒜", "欄位允許字元集合", "ℓ_L、T", "標籤 L 的 logit、溫度（圖片題 1.0）"],
              ["p_avg(o)、p_top", "循環排列平均機率、最高平均機率", "mass", "標籤 token 占全詞彙表的機率"],
              ["φ、R(θ)", "覆蓋率、選擇性風險", "α、δ", "允許風險、信賴水準 1 − δ"],
              ["U(e, m, δ)", "Clopper–Pearson 單側上界", "AURC", "風險–覆蓋率曲線下面積"],
              ["b、c", "修好、改壞（McNemar）", "ECE / MCE", "期望 / 最大校準誤差"],
              ["S_t、α_t、β_t", "Gated DeltaNet 記憶、衰減、寫入強度", "F1–F10", "診斷出的缺陷編號"]],
          0.55, 1.35, 12.2, col_w=[1.8, 4.3, 1.6, 4.5], size=11.5, row_h=0.5)

    s = S("符號與縮寫表（Phase 10–12）", "附", notes="Phase 10–12 新增的符號。")
    table(s, [["符號", "意義", "符號", "意義"],
              ["E6", "雙讀者融合（讀者 A = PaddleOCR 管線，B / C = OCRia-1）", "E4K / E6K", "E4 / E6 ＋ 領域知識層（Phase 12）"],
              ["p_A、p_B", "讀者 A（PaddleOCR）/ 讀者 B（OCRia-1）的信心度", "U", "OCRia-1 整頁轉錄的段落 units"],
              ["exact", "GT 值完整出現（多重集合）", "cover", "字元準確率 ≥ 0.5 的比例（不漏抓）"],
              ["char", "1 − 最小近似子字串編輯距離 / GT 長度", "P / H / S / M", "印刷 / 手寫 / 印章 / 勾選"],
              ["K1–K8", "知識層規則：固定字詞、日期、算術、登記、買受人、大寫、統編標籤、複寫聯", "kb_conf", "知識層規則的經驗信心度"],
              ["𝓡", "財政部營業（稅籍）登記資料", "ds(x)", "x 的各位數字和（統編檢核）"],
              ["LCS / ED", "最長共同子序列 / 編輯距離", "u / n", "GT 中「不確定」/「說明文字」欄位"],
              ["SFT / RLVR", "監督式微調 / 可驗證獎勵的強化學習", "GRPO", "群組相對策略最佳化"],
              ["MTP", "多 token 預測頭", "NaViT", "動態長寬比的 ViT 前處理"]],
          0.55, 1.35, 12.2, col_w=[1.6, 4.6, 1.6, 4.4], size=11, row_h=0.52)

    s = S("符號與縮寫表（Phase 13–15）", "附", notes="Phase 13–15 新增的符號（核銷固定欄位、學到的欄位角色、版型記憶、環狀章展開、K9 街道表）。")
    table(s, [["符號", "意義", "符號", "意義"],
              ["slot", "核銷固定欄位（文件類型、日期、統編、金額…）", "a ＋ b = c", "小計 ＋ 稅 = 總計（台灣 b = round(5% · a)）"],
              ["φ(x)、f_s", "排序器：候選 x 的特徵（≠ 環狀章的 φ）、欄位 s 的分類器", "r_s、θ_s", "規則對欄位 s 的選擇（stacking 特徵）、接受門檻"],
              ["v、τ", "版型簽名（佔用格 ＋ 標籤字詞，L2 正規化）、相似度門檻 0.70", "ARI", "調整蘭德指數（分群與真實版型的一致度）"],
              ["(c_x, c_y)、A、B、θ", "環狀章橢圓的中心、半軸（A 接近水平）、旋轉", "ρ、φ", "環狀章：相對半徑（外框 = 1）、參數角（270° 在正上方）"],
              ["ρ_in、ρ_out", "文字帶的內、外緣（徑向覆蓋率找內圈線 / 外框線）", "c(ρ)", "半徑 ρ 繞一圈的墨跡覆蓋率"],
              ["φ_L、φ_R", "上弧 / 下弧文字之間左右的切點（最靠近水平軸的空隙）", "K9", "知識層：街道表（營業登記地址整理）"],
              ["S_c、d_H", "縣市 c 的街道集合、Hamming 距離（只差一個字 = 1）", "p_t(x)", "CTC 在第 t 個時間步讀成字 x 的機率"],
              ["precision", "輸出的值有多少是對的（P06）", "R2", "第二辨識模型（ch_RepSVTR_rec）的讀值軌"]],
          0.55, 1.35, 12.2, col_w=[1.9, 4.4, 1.5, 4.4], size=11, row_h=0.56)


def fill_toc():
    s = D._toc_slide
    rows = [["#", "章節", "頁"]] + [[str(no), title, str(pg)] for no, title, pg in D.sections]
    table(s, rows, 0.55, 1.3, 7.4, col_w=[0.6, 6.0, 0.8], size=8.5, row_h=min(0.27, 5.6 / len(rows)), align=["c", "l", "c"])
    rect(s, 8.3, 1.35, 4.5, 5.5, fill=LIGHT, radius=0.05)
    text(s, 8.5, 1.45, 4.15, 5.3, [
        {"t": "閱讀說明", "size": 15, "bold": True, "color": NAVY},
        {"t": "右上角標籤：{{原創}} = 本研究的設計；引用 = 他人的方法或模型；原創＋引用 = 兩者都有", "b": 0, "size": 12.5},
        {"t": "頁尾「出處」列出該頁引用的文獻編號，完整書目在附錄，並標出每筆文獻的使用頁", "b": 0, "size": 12.5},
        {"t": "架構圖仿 Transformer 論文 Fig. 1：Input 在下或左，Output 在上或右；紅色方塊 = 本研究原創的元件", "b": 0, "size": 12.5},
        {"t": "每頁的詳細說明寫在講者備註（Notes）", "b": 0, "size": 12.5},
    ])


def main():
    import json
    rec_p = PROJ / "phase12_results" / "rec_slide.json"           # 換辨識模型實驗的投影片內容（exp_rec_models.py → rec_slide.py）
    rec = json.loads(rec_p.read_text(encoding="utf-8")) if rec_p.exists() else None
    shot = PROJ / "phase12_results" / "webapp_kb.png"
    part0(); part0b(); part1(); part2(); part3(); part4(); part5(); part6(); part7(); part8(); part9(); part_p78()
    P1012.part_p10(D, S); P1012.part_p11(D, S); P1012.part_p12(D, S, rec=rec); P1012.part_ds(D, S)
    P1012.part_deliv(D, S, shot=shot if shot.exists() else None)
    B14.part_p14(D, S)
    B15.part_p15(D, S)
    B17.part_p17(D, S)
    B1819.part_p18(D, S); B1819.part_p19(D, S)
    B20.part_p20(D, S)
    B21.part_p21(D, S)
    B22.part_p22(D, S)
    B23.part_p23(D, S)
    B30R.part_p30r(D, S)
    B32.part_p32(D, S)
    B33.part_p33(D, S)
    part10(); appendix()
    fill_toc()
    D.prs.save(OUTFILE)
    print("saved", OUTFILE, "slides:", D.n)


if __name__ == "__main__":
    main()
