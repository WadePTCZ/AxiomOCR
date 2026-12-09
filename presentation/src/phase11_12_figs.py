"""Phase 11–12 架構圖（仿 Transformer Fig. 1 的方塊圖；matplotlib，座標單位 = 英吋）。python phase11_12_figs.py
R9  OCRia-1（引用）              R10 OCRia-nano-1（引用）       R11 Nemotron 3.5 Parse（引用）
O10 E6 雙讀者融合（原創）         O11 領域知識層 K1–K8（原創）"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from diag_lib import Fig, INK  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "figs"
W, H = 12.4, 5.6


def r9_ocria1():
    f = Fig(W, H)
    f.text(0.3, 5.38, "OCRia-1（LlamaIndex, 2026）：Qwen3.5-4B 微調的文件轉錄 VLM", fs=12.5, ha="left", weight="bold")
    # 模型本體（下 → 上）
    x, w = 0.35, 4.75
    inp = f.box(x, 0.12, w, 0.5, "輸入：整頁影像\n（訓練時長邊 1,024 px；推論時影像處理器縮到 ≤ 4.1 MP）", "io", fs=9)
    vit = f.box(x, 0.82, w, 0.6, "Qwen3.5 視覺編碼器：Conv3d patch 2×16×16 → 1024 維\n24 × ViT block（2D RoPE）→ 2×2 patch merger（每 32×32 px 一個 token）",
                "conv", fs=8.8)
    tok = f.box(x, 1.62, w, 0.4, "視覺 token ＋ system prompt（prompt.txt，沒有 user 文字）", "io", fs=9)
    g = f.group(x - 0.05, 2.22, w + 0.1, 1.68, "Qwen3.5-4B 語言模型（32 層）", "plain", fs=9.5, label_xy=(x + 0.05, 3.75))
    f.box(x + 0.15, 2.37, 1.95, 0.55, "Gated DeltaNet\n（線性注意力）× 3", "attn", fs=9)
    f.box(x + 2.25, 2.37, 1.6, 0.55, "Gated Attention\n× 1（GQA 16Q/4KV）", "attn", fs=8.6)
    f.box(x + 0.15, 3.05, 3.7, 0.42, "每層接 SwiGLU FFN（2560 → 9216 → 2560）＋ RMSNorm", "ffn", fs=8.8)
    f.nx(x + 4.3, 2.92, "8×", fs=14)
    head = f.box(x, 4.08, w, 0.4, "LM head → greedy 解碼（enable_thinking = False）", "head", fs=9)
    out = f.box(x, 4.62, w, 0.36, "輸出 Markdown：表格 HTML、[x] 勾選、~~刪除線~~、[seal: …]、[signature: …]", "io", fs=8.3)
    for a, b in ((inp, vit), (vit, tok), (tok, g)):
        f.arrow(a.top, b.bottom)
    f.arrow((x + w / 2, 3.9), head.bottom); f.arrow(head.top, out.bottom)
    # 訓練（中欄，上 → 下）
    x2, w2 = 5.45, 3.6
    f.text(x2 + w2 / 2, 4.92, "訓練與推論加速（技術報告 arXiv:2611.00092）", fs=9.5, weight="bold")
    b0 = f.box(x2, 4.3, w2, 0.42, "底座：Qwen/Qwen3.5-4B", "io", fs=9)
    b1 = f.box(x2, 3.05, w2, 1.05, "SFT：100,979 頁（真實 82,943 ＋ 合成 18,036；\n約 0.37 B 目標 token）2 epochs、AdamW、峰值 lr 1×10⁻⁵\n"
               "（cosine、warm-up 3%）、global batch 64、context 20,480、\n無 sequence packing；4 節點 × 8 B200", "ffn", fs=8.3)
    b2 = f.box(x2, 1.6, w2, 1.25, "RLVR（GRPO，verl）：每頁 12 個 rollout、\n溫度 0.8 / top-p 0.9、batch 64 頁、lr 1×10⁻⁶、\nKL 係數 0.04、信任區間 0.2 / 0.28（不對稱）\n"
               "獎勵 34 項（表格格子、圖表數值、格式；\n其中 12 項是懲罰），依 rollout 變異數加權", "head", fs=8.3)
    b3 = f.box(x2, 0.12, w2, 1.28, "推論：投機解碼（speculative decoding）\nDFlash2 block-diffusion 草稿模型（6 層、0.69 B）\n＋ 混合精度量化 ＋ 自訂 kernel\n"
               "→ 1 張 B200 單一請求約 4,700 token/s\n（8 個並行約 1,900 token/s/請求）", "conv", fs=8.3)
    for a, b in ((b0, b1), (b1, b2), (b2, b3)):
        f.arrow(a.bottom, b.top)
    # 本研究的用法（右欄）
    x3, w3 = 9.35, 2.8
    f.box(x3, 0.12, w3, 4.86, "", "orig")
    f.text(x3 + w3 / 2, 4.72, "本研究的用法（E6）", fs=10.5, weight="bold", color="#B91C1C")
    lines = ["讀者 B：逐欄位裁切重讀\n（批次 4、高度 < 96 px 先放大）", "裁判 C：整頁轉錄\n（≤ 4.1 MP、最多 4,096 token）",
             "bf16、transformers 5.23\nWindows：GDN 用 PyTorch\n參考實作，約 10 token/s", "VRAM 約 10.5 GB；16 GB 卡\n放不下決策模型 → 輪流載入",
             "信心度 p_B = 內容 token\n機率的幾何平均", "授權：修改版 OpenRAIL-M"]
    for i, t in enumerate(lines):
        f.text(x3 + 0.15, 4.35 - i * 0.7, t, fs=8.6, ha="left", va="top")
    f.save(OUT / "R9_ocria1.png")


def r10_ocria_nano():
    f = Fig(W, H)
    f.text(0.3, 5.38, "OCRia-nano-1（LlamaIndex, 2026）：8.1 M 參數的 CPU 文件解析管線（LiteParse 的 OCR 後端）", fs=12.5, ha="left", weight="bold")
    y, h = 3.05, 1.35
    xs = [0.3, 2.05, 3.85, 5.55, 7.3, 9.45]
    ws = [1.5, 1.6, 1.5, 1.55, 1.95, 2.65]
    texts = [("輸入\nPDF / 影像", "io"), ("LiteParse\nPDF 文字層 ＋ 幾何；\n沒有文字的區域\n才做 OCR", "proc"),
             ("行偵測器\nDBNet 系、0.08 M\n單一機率圖\n→ 旋轉四邊形", "conv"), ("文字系統路由\n0.04 M：拉丁 / CJK\n/ RTL / world\n＋ 是否上下顛倒", "head"),
             ("CTC 辨識器 × 4\n純卷積、0.71–1.27 M\n（CJK 1.27 M）\n圖內 greedy 解碼", "conv"),
             ("LayoutNet（4.3 M）\n文字單元 Transformer\n＋ 成對關係頭：同表 / 列 /\n欄 / 格 / 區塊 → 分群", "attn")]
    boxes = [f.box(x, y, w, h, t, k, fs=8.8) for x, w, (t, k) in zip(xs, ws, texts)]
    for a, b in zip(boxes, boxes[1:]):
        f.arrow(a.right, b.left)
    o = f.box(9.45, 4.65, 2.65, 0.5, "輸出：Markdown / JSON（含框、OCR 信心）", "io", fs=8.8)
    f.arrow(boxes[-1].top, o.bottom)
    f.text(6.6, 2.75, "六個 OCR 模型合計 3.86 M 參數；LayoutNet 4.3 M → 全部 8.1 M；ONNX Runtime（CPU）", fs=9, color="#4A5568")
    t1 = f.box(0.3, 0.25, 5.6, 2.15, "", "plain")
    f.text(0.45, 2.22, "訓練資料（技術報告表 2）", fs=10, ha="left", weight="bold")
    for i, s in enumerate(["OCR 監督：兩個獨立讀者一致才收（PP-OCRv6 與第二讀者，CER ≤ 0.15）",
                           "PDF 文字層 35.2 k 頁、掃描 10.1 k 頁、合成 47 種語言 30.0 k 頁",
                           "手寫只有 2.2 k 頁、而且只有拉丁字（Wikimedia；框來自 PP-OCRv6、文字來自 OCRia-1）",
                           "表格 / 版面：OCRia-1 當老師（18.3 k + 7.0 k + 23.7 k 頁，13 類版面）"]):
        f.text(0.5, 1.9 - i * 0.44, "• " + s, fs=8.8, ha="left")
    t2 = f.box(6.2, 0.25, 2.85, 2.15, "", "plain")
    f.text(6.35, 2.22, "公開成績", fs=10, ha="left", weight="bold")
    for i, s in enumerate(["16 vCPU：27.8 頁 / 秒", "ParseBench-2：59.2\n（Indra 55.1、Marker 52.5）", "自述：手寫與資料少的\n文字系統最弱"]):
        f.text(6.35, 1.9 - i * 0.55, s, fs=8.8, ha="left", va="top")
    t3 = f.box(9.3, 0.25, 2.8, 2.15, "", "orig")
    f.text(9.45, 2.22, "本研究", fs=10, ha="left", weight="bold", color="#B91C1C")
    for i, s in enumerate(["師大 10 張：23.1%\n（手寫 0%、印章 12%）", "每張 1.1–2.0 秒（CPU）", "借鏡：「多讀者一致才採信」\n→ E6 雙讀者融合"]):
        f.text(9.45, 1.9 - i * 0.55, s, fs=8.8, ha="left", va="top")
    f.save(OUT / "R10_ocria_nano.png")


def r11_nemotron():
    f = Fig(W, H)
    f.text(0.3, 5.38, "Nemotron 3.5 Parse（NVIDIA, 2026-10）：0.63 B 編碼器－解碼器，輸出文字 ＋ 類別 ＋ 框", fs=12.5, ha="left", weight="bold")
    x, w = 0.35, 5.0
    inp = f.box(x, 0.2, w, 0.5, "輸入：整頁影像（RGB；建議最大 1664 × 2048；\nNaViT 動態長寬比前處理）", "io", fs=9)
    enc = f.box(x, 0.95, w, 0.55, "視覺編碼器 C-RADIOv4-SO400M（vit_so400m_patch16_224）", "conv", fs=9)
    ad = f.box(x, 1.75, w, 0.5, "Adapter：1D 卷積 ＋ 正規化 → 壓縮視覺 token 序列", "norm", fs=9)
    g = f.group(x - 0.05, 2.45, w + 0.1, 1.25, "mBART 解碼器：因果視覺前綴（沒有 cross-attention；d_model 1024）", "plain", fs=9,
                label_xy=(x + 0.05, 3.55))
    f.box(x + 0.15, 2.6, 2.6, 0.75, "Self-attention（GQA 16 Q / 8 KV）\n[視覺前綴 ; 文字] 因果遮罩", "attn", fs=8.6)
    f.box(x + 2.9, 2.6, 1.3, 0.75, "FFN\n1024→4096", "ffn", fs=9)
    f.nx(x + 4.6, 2.97, "10×", fs=13)
    head = f.box(x, 3.9, w, 0.5, "輸出 token：文字 ＋ 語意類別 ＋ 正規化框（x ÷ 寬、y ÷ 高）\n（可選 1 步 MTP 頭；另有 89.3 M 的 DFlash2 草稿模型）", "head", fs=8.6)
    out = f.box(x, 4.6, w, 0.45, "Markdown / HTML 表格 / JSON（階層）/ LaTeX / CSV", "io", fs=9)
    for a, b in ((inp, enc), (enc, ad), (ad, g)):
        f.arrow(a.top, b.bottom)
    f.arrow((x + w / 2, 3.7), head.bottom); f.arrow(head.top, out.bottom)
    x2, w2 = 5.75, 3.35
    p = f.box(x2, 3.05, w2, 2.0, "", "plain")
    f.text(x2 + 0.12, 4.88, "Prompt（控制 token）", fs=10, ha="left", weight="bold")
    for i, s in enumerate(["預設：</s><s><predict_bbox><predict_classes>", "　　　<output_markdown><predict_text_in_pic>",
                           "只版面：…<output_no_text><predict_no_text_in_pic>", "只文字：…<no_bbox><no_classes><output_plain>"]):
        f.text(x2 + 0.15, 4.5 - i * 0.36, s, fs=8.2, ha="left", family=["Consolas", "Microsoft JhengHei"])
    m = f.box(x2, 0.2, w2, 2.6, "", "plain")
    f.text(x2 + 0.12, 2.62, "解析模式（ParseBench 整體分數）", fs=10, ha="left", weight="bold")
    for i, s in enumerate(["single：整頁解析一次　　　　72.74", "double：再把表格 / 圖表裁切\n　　　　重新解析　　　　　　74.92",
                           "triple：另送偵測請求，聯集\n　　　　區域再解析　　　　　75.20", "MOSCAR 繁中 CER 0.54%（合成印刷字）",
                           "模型卡：不保證手寫 / 退化掃描"]):
        f.text(x2 + 0.15, 2.3 - i * 0.43, s, fs=8.6, ha="left", va="top")
    x3, w3 = 9.4, 2.75
    f.box(x3, 0.2, w3, 4.85, "", "orig")
    f.text(x3 + w3 / 2, 4.8, "本研究的部署", fs=10.5, weight="bold", color="#B91C1C")
    for i, s in enumerate(["參數 630,800,496（含 MTP 頭）", "授權 OpenMDW 1.1（可商用）", "transformers（trust_remote_code）\nbf16、VRAM 1.45 GB",
                           "每張 2.5–10 s（single）\n5–16 s（double）", "師大 10 張：single 48.4%\ndouble 56.0%（印章 42%）", "借鏡：裁切重讀\n→ E6 逐欄位重讀"]):
        f.text(x3 + 0.15, 4.4 - i * 0.68, s, fs=8.7, ha="left", va="top")
    f.save(OUT / "R11_nemotron.png")


def o10_e6():
    f = Fig(W, H)
    f.text(0.3, 5.38, "原創：E6 雙讀者融合（讀者 A = PaddleOCR 管線，讀者 B / 裁判 C = OCRia-1）", fs=12.5, ha="left", weight="bold")
    inp = f.box(0.25, 2.2, 1.15, 1.1, "輸入\n一頁影像", "io", fs=9.5)
    # 讀者 A
    ga = f.group(1.65, 3.75, 6.15, 1.4, "讀者 A：PaddleOCR 管線（CPU；有框、有約束）", "orig", fs=9.5, label_xy=(1.75, 5.0))
    a_boxes = [f.box(1.8 + i * 1.5, 3.9, 1.38, 0.85, t, k, fs=8.4) for i, (t, k) in enumerate(
        [("E1 整頁 OCR\n＋ 版面分析", "conv"), ("E1b–E3\n4 軌 ＋ N-best", "conv"), ("E4 約束求解\n＋ 知識層 K", "orig"), ("（可選）E5\n決策模型", "head")])]
    for a, b in zip(a_boxes, a_boxes[1:]):
        f.arrow(a.right, b.left)
    # 裁判 C
    c = f.box(1.8, 2.45, 2.5, 0.75, "裁判 C：OCRia-1 整頁轉錄\n→ 段落 units U（先讀）", "head", fs=8.8)
    # 讀者 B
    dm = f.diamond(5.15, 2.82, 1.5, 0.95, "v_A 一字不差\n在 U 裡、p_A ≥ 0.9？", "plain", fs=7.8)
    b = f.box(1.8, 1.05, 3.6, 0.8, "讀者 B：OCRia-1 逐欄位裁切重讀\n（框外加 15% 字高、批次 4）→ v_B、p_B", "head", fs=8.8)
    f.arrow(inp.right, a_boxes[0].left); f.arrow(inp.right, c.left); f.arrow(inp.right, b.left)
    f.arrow(c.right, dm.left)
    f.arrow((5.15, 2.345), (5.15, 1.85), color="#4A5568")
    f.text(5.32, 2.1, "否", fs=8, color="#4A5568")
    f.arrow((5.9, 2.82), (8.05, 2.82), color="#2F855A")
    f.text(6.97, 2.98, "是：免重讀、直接採用 A", fs=7.8, color="#2F855A")
    f.text(6.97, 2.66, "（約 1/3 的欄位）", fs=7.8, color="#2F855A")
    dec = f.box(8.05, 2.0, 2.4, 3.15, "", "orig")
    f.text(9.25, 4.95, "逐欄位決定（依序）", fs=9.5, weight="bold", color="#B91C1C")
    for i, s in enumerate(["① 一致（含 B 讀反、簡繁 / 日文字形）", "② A 有約束支持（算術 / 推導 /\n　 合計 / 日期修正 / 知識層）→ A",
                           "③ 只差數字混淆字（5↔S、0↔O）\n　 → 數字那邊", "④ A ⊂ B、B 多 ≤ 2 字 → B", "⑤ 數值 / 代碼 / 統編：保留 A，\n　 除非 B 格式合格而 A 不合格",
                           "⑥ 文字：U 支持度差 ≥ 0.15 →\n　 支持者；否則信心高者"]):
        f.text(8.15, 4.68 - i * 0.45, s, fs=7.6, ha="left", va="top")
    f.arrow(a_boxes[-1].right, (8.05, 4.32))
    f.arrow(b.right, (8.05, 2.25))
    gap = f.box(8.05, 0.25, 2.4, 1.45, "補漏（gap units）：U 中\n找不到 / 只缺字 / 次數較多 /\n長段落缺一段 → 「VLM 補抓」\n（先去掉版面認得的標籤字）", "orig", fs=8.1)
    f.arrow((9.25, 2.0), (9.25, 1.7))
    f.text(9.95, 1.85, "最終值 ↔ U", fs=7.8, color="#4A5568")
    out = f.box(10.75, 1.6, 1.45, 2.4, "輸出\nE6 欄位\n＋ 右上角\n信心度 %", "io", fs=9.5)
    f.arrow(dec.right, (10.75, 3.2)); f.arrow(gap.right, (10.75, 1.9))
    f.box(1.8, 0.12, 5.9, 0.68, "信心度：一致 1 − (1 − p_A)(1 − p_B)；採 A：p_A(1 − p_B) / [p_A(1 − p_B) + p_B(1 − p_A)]；補抓 0.9·p_B\n"
          "p_A = 閘門校準機率（數值）或 rec 分數 × E1 一致性（文字）；p_B = 內容 token 機率幾何平均", "plain", fs=7.9)
    f.save(OUT / "O10_e6_fusion.png")


def o11_knowledge():
    f = Fig(W, H)
    f.text(0.3, 5.38, "原創：領域知識層 K1–K8（Phase 12；零 VLM、零 LLM）——只「選」既有候選或由約束 / 查表「推導」，不生成新字",
           fs=12, ha="left", weight="bold")
    rules = [("K7", "「統一編號」標籤後的數字：( l | O → 1 1 1 0"), ("K4", "統編（檢查碼 ＋ 登記 ＋ 佐證）→ 賣方名稱 / 地址"),
             ("K5", "已知買受人：涵蓋 ≥ 50%、精確 ≥ 75% → 校正"), ("K1", "固定字詞：統一發票(X聯式)、第二聯 = 扣抵聯"),
             ("K2", "日期文法：挑完整合理的日期；00 年 → 100 年"), ("K3", "算術：a + round(0.05a) = c、Σ 明細、單價 × 數量"),
             ("K6", "大寫 = 頁面總計（沒有大寫欄就推導一欄）"), ("K8", "複寫聯一致：另一聯的完整字軌號碼")]
    x0, y0 = 3.25, 4.65
    prev, rb = None, {}
    for i, (k, t) in enumerate(rules):
        y = y0 - i * 0.56
        b = f.box(x0, y, 5.0, 0.44, f"{k}　{t}", "orig", fs=8.6, ha="left")
        rb[k] = b
        if prev:
            f.arrow(prev.bottom, b.top, head=7)
        prev = b
    mid = lambda k: rb[k].y + rb[k].h / 2
    inp = f.box(0.25, 4.62, 2.6, 0.58, "輸入：E4 / E5 組好的欄位 ＋ 每欄候選\n（E1 整頁 OCR、4 軌原始讀值、N-best）", "io", fs=8)
    f.arrow(inp.right, (x0, mid("K7")))
    reg = f.box(0.25, 4.02, 2.6, 0.5, "財政部全國營業（稅籍）登記資料\n1,716,468 筆 → SQLite（唯讀）", "proc", fs=7.9)
    f.arrow(reg.right, (x0, mid("K4")), color="#2C7A7B", ls="--")
    kp = f.box(0.25, 3.5, 2.6, 0.45, "已知買受人 known_parties.json\n03735202 → 國立臺灣師範大學", "proc", fs=7.9)
    f.arrow(kp.right, (x0, mid("K5")), color="#2C7A7B", ls="--")
    law = f.box(0.25, 1.3, 2.6, 2.05, "統一發票使用辦法（標題、聯別）\n民國日期文法（年 ≤ 今年、\n≥ 100 年是三位數）\n營業稅 5%（營業稅法 §10）\n收銀機明細格式「($單價)*數量」",
                "proc", fs=7.9)
    for k in ("K1", "K2", "K3", "K6"):
        f.arrow((2.85, mid(k)), (x0, mid(k)), color="#2C7A7B", ls="--")
    out = f.box(8.75, 3.3, 3.4, 1.7, "輸出：修正 / 推導後的欄位\n• 旗標 kb（規則名稱）、原讀值、說明\n• kb_conf（規則的經驗信心度）\n• 推導欄位歸在「領域知識推導」組\n• E6 不覆蓋（視為有約束支持）",
              "io", fs=8.4, ha="left")
    f.arrow((x0 + 5.0, 0.87), (8.75, 3.5))
    res = f.box(8.75, 0.25, 3.4, 2.75, "", "plain")
    f.text(8.9, 2.8, "師大 10 張（182 個確定欄位）", fs=9.5, ha="left", weight="bold")
    for i, s in enumerate(["E4 規則版　　　80.2%", "E4 ＋ 知識層　{{95.6%}}（零 VLM / LLM）", "E6　　　　　　96.7%", "E6 ＋ 知識層　98.4%",
                           "逐欄退步 0；每頁 3–33 ms（CPU）", "消融：K3 −7、K4 −6、K2 −5、\nK1 −4、K5 −4、K6 −3、K7 −1、K8 −1"]):
        s2 = s.replace("{{", "").replace("}}", "")
        f.text(8.95, 2.45 - i * 0.36, s2, fs=8.6, ha="left", va="top", color="#B91C1C" if "{{" in s else INK,
               weight="bold" if "{{" in s else "normal")
    f.save(OUT / "O11_knowledge.png")


if __name__ == "__main__":
    for fn in (r9_ocria1, r10_ocria_nano, r11_nemotron, o10_e6, o11_knowledge):
        fn(); print("ok", fn.__name__)
