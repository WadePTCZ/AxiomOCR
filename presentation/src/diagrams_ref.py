"""Reference (non-original) architecture diagrams. Every figure states its source in the slide footer."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from diag_lib import Fig, KIND, INK

OUT = Path(__file__).resolve().parents[1] / "figs"
OUT.mkdir(exist_ok=True)
MONO = ["Consolas", "Microsoft JhengHei", "DejaVu Sans"]


# ---------------------------------------------------------------- R1  Nace.AI NDI + Drex
def drex():
    f = Fig(14.2, 5.2)
    inp = f.box(0.2, 1.75, 1.75, 1.7, "Input\n文件檔案\n30 種格式：PDF、\n掃描件、手機翻拍、\nOffice、試算表", "io", fs=9.5)
    g1 = f.group(2.2, 0.75, 2.6, 3.9, "① Read 讀取", "conv", fs=11)
    ndi = f.box(2.35, 2.95, 2.3, 1.0, "NDI 解析引擎\nNace Document\nIntelligence", "conv", fs=9.5)
    md = f.box(2.35, 1.0, 2.3, 1.3, "版面感知 Markdown\n表格保留為表格\n每個區塊保留\n頁面位置", "io", fs=9)
    f.path([inp.right, (2.15, 2.6), (2.15, 3.45), (2.35, 3.45)]); f.arrow(ndi.bottom, md.top)
    g2 = f.group(5.1, 0.35, 3.65, 4.3, "② Check 查核：Drex 決策模型", "attn", fs=11)
    im = f.box(5.25, 0.55, 1.6, 0.6, "頁面影像", "io", fs=9.5)
    rb = f.box(7.0, 0.55, 1.6, 0.6, "讀取結果（各區塊）", "io", fs=9.5)
    dm = f.box(5.25, 1.5, 3.35, 1.45, "Drex decision model\n型別化問題：choice / noul / score\n單次前向傳播 → 每個選項的校準機率\n約 50 ms／題，約 US$2／百萬題", "attn", fs=9.5)
    q = f.box(5.25, 3.2, 3.35, 0.65, "例：「這行 OCR 與影像相符嗎？」\n「表格形狀正確嗎？」「勾選框有勾嗎？」", "plain", fs=8.5)
    p = f.box(5.25, 4.0, 3.35, 0.4, "輸出：每個區塊的機率 p", "head", fs=9.5)
    f.arrow(im.top, (6.05, 1.5)); f.arrow(rb.top, (7.8, 1.5))
    f.path([md.right, (4.92, 1.65), (4.92, 0.44), (7.8, 0.44), rb.bottom])
    f.path([inp.bottom, (1.075, 0.2), (5.02, 0.2), (5.02, 0.85), im.left], color="#718096")
    f.arrow(dm.top, q.bottom); f.arrow(q.top, p.bottom)
    d1 = f.diamond(9.45, 2.55, 1.15, 1.1, "存疑？\n（p 低）", "warn", fs=9.5)
    f.path([p.right, (8.95, 4.2), (8.95, 2.55), (d1.x, 2.55)])
    keep = f.box(8.83, 4.55, 1.25, 0.5, "否：保留讀取結果", "plain", fs=8.5)
    f.arrow((9.45, 3.1), keep.bottom)
    g3 = f.group(10.3, 0.35, 2.4, 4.3, "③ Correct 修正", "head", fs=11)
    ag = f.box(10.45, 3.0, 2.1, 1.0, "Agentic 修正管線\n只重寫存疑部分", "head", fs=9.5)
    d2 = f.diamond(11.5, 1.75, 1.95, 1.05, "修正結果為空\n或明顯變短？", "warn", fs=9)
    fb = f.box(10.45, 0.5, 2.1, 0.55, "是：保留原讀取（防呆回退）", "plain", fs=8.3)
    f.path([(d1.x + d1.w, 2.55), (10.2, 2.55), (10.2, 3.5), (10.45, 3.5)]); f.text(10.0, 2.75, "是", fs=9)
    f.arrow(ag.bottom, (11.5, 2.275)); f.arrow((11.5, 1.225), fb.top)
    out = f.box(12.95, 1.75, 1.1, 1.7, "Output\n修正後的\nMarkdown", "io", fs=9.5)
    f.path([(12.475, 1.75), (12.8, 1.75), (12.8, 2.3), (12.95, 2.3)]); f.text(12.72, 1.55, "否", fs=9)
    f.path([keep.right, (12.85, 4.8), (12.85, 3.2), (12.95, 3.2)])
    f.path([fb.right, (12.88, 0.78), (12.88, 1.95), (12.95, 1.95)])
    f.save(OUT / "R1_drex.png")


# ---------------------------------------------------------------- R2  PP-OCRv6 detection (medium)
def ppocr_det():
    f = Fig(11.6, 7.4)
    inp = f.box(0.45, 0.2, 3.1, 0.7, "Input：整頁影像 3 × H × W\n（短邊 ≥ 64；訓練 640 × 640）", "io", fs=9.5)
    f.group(0.25, 1.15, 3.5, 4.95, "LCNetV4 主幹（det, medium）", "conv", fs=10, label_xy=(0.35, 5.95))
    st = f.box(0.45, 1.3, 3.1, 0.55, "Stem（多分支：Conv ∥ MaxPool）· 128 ch", "conv", fs=9)
    ys = [2.1, 3.0, 3.9, 4.8]
    specs = [("Stage 1：2 × block · 128 ch", "stride 4 → C2"), ("Stage 2：3 × block · 256 ch", "stride 8 → C3"),
             ("Stage 3：5 × block · 512 ch", "stride 16 → C4"), ("Stage 4：3 × block · 896 ch", "stride 32 → C5")]
    stages = [f.box(0.45, y, 3.1, 0.65, f"{a}\n{b}", "conv", fs=9) for y, (a, b) in zip(ys, specs)]
    f.arrow(inp.top, st.bottom); f.arrow(st.top, stages[0].bottom)
    for a, b in zip(stages, stages[1:]):
        f.arrow(a.top, b.bottom)
    f.group(4.2, 1.95, 2.9, 4.15, "RepLKFPN 頸部", "attn", fs=10, label_xy=(4.3, 5.95))
    ps = []
    for k, (y, s) in enumerate(zip(ys, stages)):
        lvl = 2 + k
        b = f.box(4.4, y, 2.5, 0.65, f"P{lvl}：融合 + DilatedReparam\n7×7 DW → 1×1 PW → SE", "attn", fs=8.5)
        f.arrow(s.right, b.left); ps.append(b)
    for hi, lo in zip(ps[::-1], ps[::-1][1:]):
        f.arrow(hi.at("bottom", 0.8), lo.at("top", 0.8), color="#C05621")
    f.text(6.55, 5.6, "由上而下\n上採樣 ×2 相加", fs=8, color="#C05621")
    fu = f.box(7.55, 2.1, 3.3, 0.65, "多尺度特徵 → 1/4 解析度融合特徵 F", "io", fs=9)
    f.path([ps[0].right, (7.3, 2.425), (7.55, 2.425)])
    for b in ps[1:]:
        f.line([b.right, (7.3, b.center[1])], color="#2D3748")
    f.line([(7.3, ps[0].center[1]), (7.3, ps[-1].center[1])])
    hd = f.box(7.55, 3.0, 3.3, 0.6, "DB Head：Conv → BN → ReLU → 轉置卷積 ×2", "head", fs=9)
    pm = f.box(7.55, 3.85, 1.55, 0.6, "Shrink map P\n（文字機率）", "head", fs=8.8)
    tm = f.box(9.3, 3.85, 1.55, 0.6, "Threshold map T\n（自適應門檻）", "head", fs=8.8)
    bm = f.box(9.3, 4.7, 1.55, 0.75, "近似二值圖（訓練）\n$\\hat{B} = 1/(1+e^{-k(P-T)})$\nk = 50", "head", fs=8.1, dashed=True)
    pp = f.box(7.55, 5.55, 3.3, 0.75, "推論後處理：P > 0.3 → 輪廓 → 框分數 > 0.6\n→ Unclip 擴張 D = A·r / L（r = 1.5）", "head", fs=8.8)
    out = f.box(7.55, 6.55, 3.3, 0.6, "Output：文字框多邊形（dt_polys）", "io", fs=9.5)
    f.arrow(fu.top, hd.bottom); f.arrow(hd.at("top", 0.25), pm.bottom); f.arrow(hd.at("top", 0.75), tm.bottom)
    f.arrow(tm.top, bm.bottom); f.path([pm.top, (8.33, 5.55)]); f.arrow(pp.top, out.bottom)
    aux = f.box(4.4, 6.35, 2.5, 0.8, "輔助 DB 頭 @ P2–P4\n深度監督（僅訓練）\nλ = 0.4 / 0.3 / 0.2", "head", fs=8.5, dashed=True)
    f.arrow((5.65, 6.1), aux.bottom, ls="--")
    f.text(0.3, 6.65, "損失（訓練）：\nL = L_shrink(Dice + Focal) + L_binary + L_thresh(L1)", fs=8.5, ha="left", color="#4A5568")
    f.save(OUT / "R2_ppocrv6_det.png")


# ---------------------------------------------------------------- R3  LCNetV4 block (MetaFormer-style + re-param)
def lcnetv4_block():
    f = Fig(6.6, 7.0)
    cx = 2.9
    x_in = f.box(2.2, 0.2, 1.4, 0.45, "輸入 x", "io", fs=10)
    b1 = f.box(0.35, 1.05, 1.6, 0.6, "DW 3×3 + BN", "conv", fs=9.5)
    b2 = f.box(2.1, 1.05, 1.6, 0.6, "DW 1×1 + BN", "conv", fs=9.5)
    b3 = f.box(3.85, 1.05, 1.6, 0.6, "BN（恆等分支）", "norm", fs=9.5)
    for b in (b1, b2, b3):
        f.path([x_in.top, (x_in.top[0], 0.85), (b.bottom[0], 0.85), b.bottom])
    s1 = f.plus(cx, 2.0)
    for b in (b1, b2, b3):
        f.path([b.top, (b.top[0], 1.82), (cx, 1.82), (cx, 1.89)])
    bn = f.box(2.2, 2.3, 1.4, 0.4, "BN", "norm", fs=9.5)
    se = f.box(2.2, 2.9, 1.4, 0.45, "SE（可選）", "attn", fs=9.5)
    r1 = f.plus(cx, 3.65)
    f.arrow((cx, 2.11), bn.bottom); f.arrow(bn.top, se.bottom); f.arrow(se.top, (cx, 3.54))
    f.path([(x_in.x, 0.425), (0.15, 0.425), (0.15, 3.65), (cx - 0.11, 3.65)], color="#718096")
    e = f.box(2.0, 4.0, 1.8, 0.45, "Conv 1×1（擴張 ×2）", "ffn", fs=9.5)
    g = f.box(2.0, 4.65, 1.8, 0.4, "GELU", "ffn", fs=9.5)
    c = f.box(2.0, 5.25, 1.8, 0.5, "Conv 1×1（壓縮）\nBN 零初始化", "ffn", fs=9)
    r2 = f.plus(cx, 6.1)
    out = f.box(2.2, 6.45, 1.4, 0.42, "輸出 y", "io", fs=10)
    f.arrow((cx, 3.76), e.bottom); f.arrow(e.top, g.bottom); f.arrow(g.top, c.bottom); f.arrow(c.top, (cx, 5.99))
    f.arrow((cx, 6.21), out.bottom)
    f.path([(cx, 3.85), (5.8, 3.85), (5.8, 6.1), (cx + 0.11, 6.1)], color="#718096")
    f.text(3.05, 3.88, "x̂", fs=10, ha="left")
    f.group(0.25, 0.95, 5.3, 2.5, None, "attn", alpha=0.12)
    f.text(5.5, 3.25, "Token mixer\nx̂ = SE(DW(x)) + x", fs=9, ha="right", color="#C05621", weight="bold")
    f.group(1.85, 3.92, 3.7, 1.95, None, "ffn", alpha=0.12)
    f.text(5.45, 4.55, "Channel mixer\ny = W₂·σ(W₁x̂) + x̂", fs=9, ha="right", color="#2F855A", weight="bold")
    f.text(0.25, 6.75, "推論時三個分支合併成\n單一 DW 3×3（結構重參數化）", fs=8.5, ha="left", color="#4A5568")
    f.save(OUT / "R3_lcnetv4_block.png")


# ---------------------------------------------------------------- R4  PP-OCRv6 recognition (medium)
def ppocr_rec():
    f = Fig(11.4, 7.9)
    inp = f.box(0.45, 0.2, 3.3, 0.75, "Input：欄位 ROI 裁切（緊貼）\n縮放為 3 × 48 × W", "io", fs=9.5)
    f.group(0.25, 1.15, 3.7, 4.7, "LCNetV4 主幹\n（rec, medium）", "conv", fs=10, label_xy=(0.35, 5.45))
    boxes = [f.box(0.45, 1.3, 3.3, 0.5, "Stem（多分支）· 128 ch", "conv", fs=9),
             f.box(0.45, 2.0, 3.3, 0.5, "Stage 1：1 × LCNetV4 block · 128 ch", "conv", fs=9),
             f.box(0.45, 2.7, 3.3, 0.5, "Stage 2：3 × block · 256 ch", "conv", fs=9),
             f.box(0.45, 3.4, 3.3, 0.7, "Stage 3：7 × block · 512 ch\nstride (2, 1)：高度減半、寬度保留", "conv", fs=9),
             f.box(0.45, 4.3, 3.3, 0.7, "Stage 4：3 × block · 768 ch\nstride (2, 1)", "conv", fs=9)]
    pool = f.box(0.45, 6.05, 3.3, 0.6, "沿高度平均池化 → [B, 768, 1, W′]\n每一行（column）= 一個時間步", "io", fs=9)
    f.arrow(inp.top, boxes[0].bottom)
    for a, b in zip(boxes, boxes[1:]):
        f.arrow(a.top, b.bottom)
    f.arrow(boxes[-1].top, pool.bottom)
    # neck + head column
    f.path([pool.top, (2.1, 6.9), (4.2, 6.9), (4.2, 0.45), (4.55, 0.45)])
    f.group(4.4, 0.1, 3.75, 4.15, None, "attn")
    f.text(8.35, 1.2, "EncoderWith\nLightSVTR\n（D = 192）", fs=10, ha="left", color="#C05621", weight="bold")
    c1 = f.box(4.55, 0.2, 3.4, 0.45, "Conv 1×1：768 → 192", "conv", fs=9)
    dw = f.box(4.55, 0.85, 3.4, 0.45, "DWConv 1×7（沿寬度的局部混合）", "conv", fs=9)
    f.group(4.75, 1.48, 3.0, 2.25, None, "attn", alpha=0.25)
    f.nx(7.95, 2.6, "2×", fs=12)
    tb = [f.box(4.95, 1.6, 2.6, 0.4, "Multi-Head Self-Attention", "attn", fs=9),
          f.box(4.95, 2.12, 2.6, 0.38, "Add & LayerNorm", "norm", fs=9),
          f.box(4.95, 2.62, 2.6, 0.4, "Feed Forward（MLP ratio 4）", "ffn", fs=9),
          f.box(4.95, 3.14, 2.6, 0.38, "Add & LayerNorm", "norm", fs=9)]
    f.arrow(c1.top, dw.bottom); f.arrow(dw.top, tb[0].bottom)
    for a, b in zip(tb, tb[1:]):
        f.arrow(a.top, b.bottom)
    r = f.plus(6.25, 3.92)
    f.arrow(tb[-1].top, (6.25, 3.81))
    f.path([(4.3, 0.45), (4.3, 3.92), (6.14, 3.92)], color="#718096")
    f.text(6.42, 3.95, "＋ Conv 1×1 shortcut（來自輸入）", fs=7.8, ha="left", color="#718096")
    seq = f.box(4.55, 4.55, 3.4, 0.45, "序列特徵 T × 192", "io", fs=9)
    ctc = f.box(4.55, 5.25, 3.4, 0.5, "CTC Head：Linear 192 → V，Softmax", "head", fs=9)
    pm = f.box(4.55, 6.0, 3.4, 0.6, "$P \\in \\mathbb{R}^{T\\times V}$：每個時間步的字元分佈\n（V = 字典 + blank，index 0 = blank）", "io", fs=8.8)
    dec = f.box(4.55, 6.85, 3.4, 0.45, "CTC 貪婪解碼：argmax → 合併重複 → 刪 blank", "head", fs=8.6)
    out = f.box(4.55, 7.45, 3.4, 0.38, "Output：文字 rec_text + 分數 rec_score", "io", fs=8.8)
    f.arrow((6.25, 4.03), seq.bottom); f.arrow(seq.top, ctc.bottom); f.arrow(ctc.top, pm.bottom)
    f.arrow(pm.top, dec.bottom); f.arrow(dec.top, out.bottom)
    nr = f.box(8.55, 4.4, 2.6, 0.85, "NRTR 注意力解碼頭（512）\n只在訓練時使用\n（GTC 式引導 CTC）", "head", fs=8.8, dashed=True)
    f.arrow(seq.right, (8.55, 4.775), ls="--")
    hk = f.box(8.55, 5.85, 2.6, 0.9, "本研究（Phase 5）：\n類別層級 hook 擷取 P\n→ 限定字元集 / N-best", "orig", fs=8.8)
    f.arrow(pm.right, (8.55, 6.3), color="#B91C1C")
    f.legend(8.55, 7.55, [("conv", "卷積"), ("attn", "注意力")], dx=1.2)
    f.legend(8.55, 7.2, [("head", "輸出頭"), ("orig", "本研究")], dx=1.2)
    f.save(OUT / "R4_ppocrv6_rec.png")


# ---------------------------------------------------------------- M1  CTC decoding, restricted charset, N-best (illustration)
def ctc_figure():
    import matplotlib.pyplot as plt
    f = Fig(13.0, 4.6)
    chars = ["blank", "0", "1", "2", "3", "4", "7", "O"]
    path = [0, 3, 3, 0, 6, 0, 5, 5, 0, 4, 0, 0]
    T = len(path)
    rng = np.random.default_rng(3)
    P = rng.uniform(0.0, 0.06, (len(chars), T))
    for t, k in enumerate(path):
        P[k, t] = 0.8
    P[2, 6] = 0.34; P[5, 6] = 0.52      # 4 vs 1 ambiguous at t=6
    P[7, 4] = 0.30                      # 'O' noise at t=4
    P[3, 8] = 0.28                      # 2 competes with blank at t=8 (insertion candidate)
    P = P / P.sum(0, keepdims=True)
    ax = f.fig.add_axes([0.05, 0.14, 0.29, 0.72])
    ax.imshow(P, cmap="Blues", aspect="auto", vmin=0, vmax=0.85)
    ax.set_yticks(range(len(chars))); ax.set_yticklabels(chars, fontsize=9)
    ax.set_xticks(range(T)); ax.set_xticklabels([str(t) for t in range(T)], fontsize=8)
    ax.set_xlabel("時間步 t（影像寬度方向）", fontsize=9); ax.set_title("$P \\in \\mathbb{R}^{T\\times V}$（示意）", fontsize=10)
    for t in range(T):
        k = int(P[:, t].argmax())
        ax.add_patch(plt.Rectangle((t - 0.5, k - 0.5), 1, 1, fill=False, ec="#B91C1C", lw=1.6))
    f.text(5.0, 3.95, "① 最佳路徑（逐步 argmax）", fs=10.5, ha="left", weight="bold")
    seq = "".join("–" if chars[k] == "blank" else chars[k] for k in [int(P[:, t].argmax()) for t in range(T)])
    f.text(5.0, 3.5, "  ".join(seq), fs=12, ha="left", family=MONO)
    f.text(5.0, 3.0, "② 合併連續重複 →  – 2 – 7 – 4 – 3 – –", fs=10.5, ha="left")
    f.text(5.0, 2.55, "③ 刪除 blank      →  2743", fs=10.5, ha="left")
    f.text(5.0, 1.95, "限定字元集（本研究）：數量欄只允許 {0–9, ,}\n→ 把字母 O 等不合法字元的機率歸零，再重新正規化", fs=9.5, ha="left", color="#B91C1C")
    f.text(5.0, 1.0, r"$\tilde{p}_t(k) = \frac{p_t(k)\,\mathbf{1}[k \in \mathcal{A}\cup\{\varnothing\}]}{\sum_{k'} p_t(k')\,\mathbf{1}[k' \in \mathcal{A}\cup\{\varnothing\}]}$"
           "\n" r"$\mathcal{A}$ = 該欄位允許字元，$\varnothing$ = blank", fs=10.5, ha="left")
    f.text(9.35, 3.95, "④ N-best 候選（本研究）", fs=10.5, ha="left", weight="bold")
    f.text(9.35, 3.3, r"margin  $m_j = p^{(1)}_{t_j} - p^{(2)}_{t_j}$" "\n（t = 6：‘4’ 0.52 vs ‘1’ 0.34 → m = 0.18，最不確定）", fs=9.3, ha="left")
    f.text(9.35, 2.3, r"替換：2743 → 2713，$\Delta\log p = \log 0.34 - \log 0.52$" "\n刪除：第二名是 blank 時\n插入：只在 argmax = blank 的時間步（t = 8：2）\n→ 274 2 3 → 27423", fs=9.3, ha="left")
    f.text(9.35, 0.75, "第一版錯誤：把「重複字元被合併」的時間步也當插入點\n→ 15 變 155，E3 從 96.9% 掉到 71.9%（已修正）", fs=9, ha="left", color="#B91C1C")
    f.save(OUT / "M1_ctc_decoding.png")


# ---------------------------------------------------------------- R5  H2O-Lightning-4B / Qwen3.5-4B overview
def h2o_overview():
    f = Fig(13.4, 7.2)
    # vision chain (bottom-left, horizontal)
    im = f.box(0.2, 0.25, 1.55, 1.0, "Input ①：影像\n欄位 ROI 特寫\n≤ 1,638,400 px", "io", fs=9)
    pe = f.box(2.0, 0.25, 1.85, 1.0, "Patch Embedding\nConv3d 2×16×16\n3 → 1024\n＋學習式位置嵌入", "conv", fs=8.6)
    vit = f.box(4.1, 0.25, 2.05, 1.0, "ViT Encoder × 24\nLayerNorm → MHSA（16 頭，\n2D RoPE）→ LayerNorm\n→ MLP 4096（GELU）", "attn", fs=8.4)
    mg = f.box(6.4, 0.25, 1.95, 1.0, "Patch Merger\n2×2 token 串接 4096\n→ MLP → 2560 維\n（每 32×32 px 一個 token）", "ffn", fs=8.4)
    for a, b in ((im, pe), (pe, vit), (vit, mg)):
        f.arrow(a.right, b.left)
    f.group(1.9, 0.1, 6.6, 1.35, None, "attn", alpha=0.10)
    f.text(5.2, 1.6, "視覺編碼器（Qwen3.5 原樣，微調時未改動）", fs=9, color="#C05621", weight="bold")
    # text chain (bottom-right, vertical)
    tx = f.box(10.95, 0.25, 2.25, 0.95, "Input ②：文字 prompt\nsystem + record + question\n+ options + 預填 'Answer:'", "io", fs=8.6)
    tk = f.box(10.95, 1.4, 2.25, 0.5, "Qwen2Tokenizer（BPE）", "head", fs=9)
    em = f.box(10.95, 2.1, 2.25, 0.6, "Token Embedding\n248,320 × 2560", "head", fs=9)
    f.arrow(tx.top, tk.bottom); f.arrow(tk.top, em.bottom)
    # merge
    sq = f.box(4.2, 2.0, 6.3, 0.75, "序列：<|vision_start|> 視覺 token <|vision_end|> 文字 token\n位置：interleaved M-RoPE（t, h, w），只旋轉每頭 64 / 256 維", "io", fs=8.8)
    f.path([mg.top, (7.375, 2.0)]); f.path([em.left, (10.5, 2.4)])
    # decoder stack
    f.group(4.0, 3.05, 6.7, 2.95, None, "plain", alpha=0.0)
    f.nx(3.75, 4.5, "8×", fs=14)
    f.text(4.1, 5.82, "混合解碼器（共 32 層，hidden 2560）", fs=9.5, ha="left", weight="bold")
    f.group(4.2, 3.2, 3.05, 2.45, None, "attn", alpha=0.18)
    f.nx(4.42, 4.4, "3×", fs=11)
    gl = [f.box(4.7, 3.32, 2.4, 0.38, "RMSNorm", "norm", fs=8.8),
          f.box(4.7, 3.82, 2.4, 0.5, "Gated DeltaNet\n（線性注意力）", "attn", fs=8.8),
          f.box(4.7, 4.44, 2.4, 0.38, "Add ＋ RMSNorm", "norm", fs=8.8),
          f.box(4.7, 4.94, 2.4, 0.5, "SwiGLU FFN\n2560 → 9216 → 2560", "ffn", fs=8.6)]
    f.group(7.55, 3.2, 3.0, 2.45, None, "attn", alpha=0.30)
    f.nx(7.77, 4.4, "1×", fs=11)
    al = [f.box(8.0, 3.32, 2.4, 0.38, "RMSNorm", "norm", fs=8.8),
          f.box(8.0, 3.82, 2.4, 0.5, "Gated Attention\n（全注意力，GQA 16/4）", "attn", fs=8.6),
          f.box(8.0, 4.44, 2.4, 0.38, "Add ＋ RMSNorm", "norm", fs=8.8),
          f.box(8.0, 4.94, 2.4, 0.5, "SwiGLU FFN\n2560 → 9216 → 2560", "ffn", fs=8.6)]
    for col in (gl, al):
        for a, b in zip(col, col[1:]):
            f.arrow(a.top, b.bottom)
    f.arrow((gl[0].bottom[0], 2.75), gl[0].bottom)
    f.path([gl[-1].top, (5.9, 5.55), (7.4, 5.55), (7.4, 3.1), (9.2, 3.1), al[0].bottom])
    # readout column
    rd = [f.box(10.95, 3.05, 2.25, 0.42, "Final RMSNorm", "norm", fs=8.8),
          f.box(10.95, 3.62, 2.25, 0.55, "LM Head（與 Embedding 共用）\n讀出層用 fp32", "head", fs=8.5),
          f.box(10.95, 4.32, 2.25, 0.55, "'Answer:' 後一個位置\n" r"的 logits $\ell$", "head", fs=8.6),
          f.box(10.95, 5.02, 2.25, 0.55, "只取標籤 token\n' A' ' B' ' C' ' D'", "head", fs=8.6),
          f.box(10.95, 5.72, 2.25, 0.5, r"$p(L) = \mathrm{softmax}(\ell_L / T)$" "\nT = 1.0（圖片題）", "head", fs=8.6),
          f.box(10.95, 6.4, 2.25, 0.6, "Output：每個選項的機率\n（choice / noul / score）", "io", fs=8.6)]
    for a, b in zip(rd, rd[1:]):
        f.arrow(a.top, b.bottom)
    f.path([al[-1].top, (9.2, 5.85), (10.75, 5.85), (10.75, 3.26), (10.95, 3.26)])
    # notes (upper-left)
    f.box(0.2, 2.0, 3.3, 1.6, "one-way（本研究）：所有層因果遮罩，\n答案位置只看得到前文。\ntwo-way（模型卡建議）：全注意力層\n改雙向，需要 h2o 改過的 vLLM（Linux）\n→ 本研究量到的是下限。", "plain", fs=8.3, ha="left")
    f.box(0.2, 3.85, 3.3, 0.85, "MTP 模組（1 層，多 token 預測）\n訓練用；單次讀出不使用", "plain", fs=8.5, dashed=True)
    f.box(0.2, 4.95, 3.3, 1.05, "權重：Qwen3.5-4B 三階段微調\n2,223,151 筆訓練樣本（22.3% 含圖）\nbf16 權重 9.3 GB", "plain", fs=8.5, ha="left")
    f.legend(0.25, 6.6, [("attn", "注意力 / 混合"), ("ffn", "FFN / MLP"), ("norm", "正規化")], dx=1.45, fs=8.3)
    f.legend(0.25, 6.25, [("head", "讀出 / 輸出頭"), ("io", "資料"), ("conv", "卷積")], dx=1.45, fs=8.3)
    f.save(OUT / "R5_h2o_overview.png")


# ---------------------------------------------------------------- R6  Gated DeltaNet + Gated Attention layers
def gdn_ga():
    f = Fig(13.4, 7.0)
    # ---- Gated DeltaNet (left)
    f.group(0.15, 0.1, 7.0, 6.8, "Gated DeltaNet 層（24 層，線性注意力）", "attn", fs=10.5, alpha=0.10, label_xy=(0.3, 6.7))
    x = f.box(2.6, 0.25, 1.6, 0.4, "輸入 x（2560）", "io", fs=9)
    pr = [f.box(0.4, 0.95, 2.1, 0.55, "in_proj_qkv\n2560 → 8192", "head", fs=8.5),
          f.box(2.65, 0.95, 1.5, 0.55, "in_proj_z\n2560 → 4096", "head", fs=8.5),
          f.box(4.3, 0.95, 1.2, 0.55, "in_proj_b\n→ 32", "head", fs=8.5),
          f.box(5.65, 0.95, 1.3, 0.55, "in_proj_a\n→ 32", "head", fs=8.5)]
    for b in pr:
        f.path([x.top, (3.4, 0.8), (b.bottom[0], 0.8), b.bottom])
    cv = f.box(0.4, 1.75, 2.1, 0.55, "Causal Conv1d（k = 4）\n+ SiLU", "conv", fs=8.6)
    sp = f.box(0.4, 2.5, 2.1, 0.65, "切分 q、k：16 頭 × 128\nv：32 頭 × 128\n（q、k 每頭供 2 個 v 頭）", "io", fs=8.1)
    l2 = f.box(0.4, 3.35, 2.1, 0.45, "L2Norm(q)、L2Norm(k)", "norm", fs=8.6)
    be = f.box(4.3, 1.75, 1.2, 0.65, "β = σ(b)\n寫入強度", "norm", fs=8.6)
    ga = f.box(5.65, 1.75, 1.3, 0.85, r"$g = -e^{A_{\log}}\cdot$" "\n" r"$\mathrm{softplus}(a + b_{dt})$" "\n" r"$\alpha = e^{g}$（衰減）", "norm", fs=8.0)
    f.arrow(pr[0].top, cv.bottom); f.arrow(cv.top, sp.bottom); f.arrow(sp.top, l2.bottom)
    f.arrow(pr[2].top, be.bottom); f.arrow(pr[3].top, ga.bottom)
    dr = f.box(0.4, 4.1, 6.55, 0.95, r"Gated Delta Rule（逐頭，狀態 $S_t \in \mathbb{R}^{128\times128}$）" "\n"
               r"$S_t = \alpha_t\, S_{t-1}\,(I - \beta_t\, k_t k_t^{\top}) + \beta_t\, v_t k_t^{\top}$        $o_t = S_t\, q_t$",
               "attn", fs=9.5)
    f.arrow(l2.top, (1.45, 4.1)); f.path([be.top, (4.9, 4.1)]); f.path([ga.top, (6.3, 4.1)])
    gn = f.box(0.4, 5.3, 4.0, 0.5, "RMSNorm(o) ⊙ SiLU(z)（門控正規化）", "norm", fs=8.8)
    f.arrow((1.45, 5.05), (1.45, 5.3))
    f.path([pr[1].top, (3.4, 1.62), (3.9, 1.62), (3.9, 5.3)], color="#6B46C1")
    f.text(3.95, 2.9, "z", fs=10, ha="left", color="#6B46C1")
    op = f.box(0.4, 6.0, 4.0, 0.42, "out_proj 4096 → 2560", "head", fs=8.8)
    f.arrow(gn.top, op.bottom)
    f.text(4.65, 5.75, "記憶體固定為 O(d²)／頭\n不隨序列長度成長", fs=8.3, ha="left", color="#4A5568")
    # ---- Gated Attention (right)
    f.group(7.4, 0.1, 5.85, 6.8, "Gated Attention 層（8 層，全注意力）", "attn", fs=10.5, alpha=0.22, label_xy=(7.55, 6.7))
    x2 = f.box(9.6, 0.25, 1.6, 0.4, "輸入 x（2560）", "io", fs=9)
    q = f.box(7.6, 0.95, 2.3, 0.6, "q_proj 2560 → 8192\n= query ‖ gate（16 × 256 各一）", "head", fs=7.9)
    k = f.box(10.05, 0.95, 1.4, 0.6, "k_proj\n→ 4 × 256", "head", fs=8.4)
    v = f.box(11.6, 0.95, 1.45, 0.6, "v_proj\n→ 4 × 256", "head", fs=8.4)
    for b in (q, k, v):
        f.path([x2.top, (10.4, 0.8), (b.bottom[0], 0.8), b.bottom])
    qn = f.box(7.6, 1.8, 3.85, 0.45, "RMSNorm(q)、RMSNorm(k)（逐頭，QK-Norm）", "norm", fs=8.6)
    ro = f.box(7.6, 2.45, 3.85, 0.6, "Partial RoPE：每頭 256 維只旋轉 64 維\ninterleaved M-RoPE（t, h, w = 11, 11, 10 對）", "norm", fs=8.3)
    sd = f.box(7.6, 3.3, 5.45, 0.8, "GQA 縮放點積注意力（16 Q 頭共用 4 KV 頭）\n"
               r"$\mathrm{Attn} = \mathrm{softmax}(QK^{\top}/\sqrt{256} + M)\,V$，M = 因果遮罩（one-way）", "attn", fs=8.8)
    f.arrow(q.top, (8.75, 1.8)); f.arrow(k.top, (10.75, 1.8)); f.arrow(qn.top, ro.bottom)
    f.arrow(ro.top, (9.5, 3.3)); f.path([v.top, (12.3, 3.3)])
    gt = f.box(7.6, 4.4, 3.85, 0.5, "⊙ σ(gate)（逐頭 sigmoid 輸出閘）", "norm", fs=8.8)
    f.arrow((9.5, 4.1), gt.bottom)
    f.path([q.left, (7.5, 1.25), (7.5, 4.65), (7.6, 4.65)], color="#6B46C1")
    o = f.box(7.6, 5.15, 3.85, 0.45, "o_proj 4096 → 2560", "head", fs=8.8)
    f.arrow(gt.top, o.bottom)
    f.text(11.6, 5.05, "閘門：加入非線性、\n抑制 attention sink", fs=8.3, ha="left", color="#4A5568")
    f.text(7.6, 6.05, "KV cache 隨長度成長；每 4 層才 1 層，\n負責全域精確檢索。", fs=8.3, ha="left", color="#4A5568")
    f.save(OUT / "R6_gdn_gated_attention.png")


# ---------------------------------------------------------------- R7  decoder layer wrapper, SwiGLU, ViT block
def layer_wrappers():
    f = Fig(12.6, 6.4)
    # decoder layer
    f.group(0.15, 0.1, 4.0, 6.15, "解碼器層（32 層共用的外框）", "plain", fs=10, alpha=0.0, label_xy=(0.3, 6.05))
    xi = f.box(1.35, 0.25, 1.6, 0.4, "h_in", "io", fs=9.5)
    n1 = f.box(1.15, 0.9, 2.0, 0.42, "RMSNorm", "norm", fs=9)
    mx = f.box(1.15, 1.5, 2.0, 0.65, "Token Mixer\nGated DeltaNet 或\nGated Attention", "attn", fs=8.2)
    a1 = f.plus(2.15, 2.45)
    n2 = f.box(1.15, 2.75, 2.0, 0.42, "RMSNorm", "norm", fs=9)
    ff = f.box(1.15, 3.35, 2.0, 0.45, "SwiGLU FFN", "ffn", fs=9)
    a2 = f.plus(2.15, 4.05)
    xo = f.box(1.35, 4.35, 1.6, 0.4, "h_out", "io", fs=9.5)
    f.arrow(xi.top, n1.bottom); f.arrow(n1.top, mx.bottom); f.arrow(mx.top, (2.15, 2.34)); f.arrow((2.15, 2.56), n2.bottom)
    f.arrow(n2.top, ff.bottom); f.arrow(ff.top, (2.15, 3.94)); f.arrow((2.15, 4.16), xo.bottom)
    f.path([(2.15, 0.77), (0.45, 0.77), (0.45, 2.45), (2.04, 2.45)], color="#718096")
    f.path([(2.15, 2.65), (3.75, 2.65), (3.75, 4.05), (2.26, 4.05)], color="#718096")
    for i, ln in enumerate([r"$h = x + \mathrm{Mixer}(\mathrm{RMSNorm}(x))$", r"$y = h + \mathrm{FFN}(\mathrm{RMSNorm}(h))$",
                            r"$\mathrm{RMSNorm}(x) = x\,/\,\sqrt{\mathrm{mean}(x^2) + \epsilon}\cdot(1 + w)$"]):
        f.text(0.3, 5.72 - i * 0.3, ln, fs=8.8, ha="left", va="center", color="#4A5568")
    # SwiGLU
    f.group(4.45, 0.1, 3.7, 6.15, "SwiGLU FFN", "ffn", fs=10, alpha=0.10, label_xy=(4.6, 6.05))
    x = f.box(5.55, 0.25, 1.5, 0.4, "x（2560）", "io", fs=9.5)
    gp = f.box(4.65, 1.0, 1.55, 0.6, "gate_proj\n2560 → 9216", "head", fs=8.6)
    up = f.box(6.4, 1.0, 1.55, 0.6, "up_proj\n2560 → 9216", "head", fs=8.6)
    si = f.box(4.65, 1.9, 1.55, 0.4, "SiLU", "ffn", fs=9)
    mu = f.plus(6.3, 2.75, sym="×")
    dp = f.box(5.4, 3.2, 1.8, 0.6, "down_proj\n9216 → 2560", "head", fs=8.6)
    yo = f.box(5.55, 4.15, 1.5, 0.4, "輸出", "io", fs=9.5)
    f.path([x.top, (6.3, 0.82), (5.425, 0.82), gp.bottom]); f.path([(6.3, 0.82), (7.175, 0.82), up.bottom])
    f.arrow(gp.top, si.bottom); f.path([si.top, (5.425, 2.75), (6.19, 2.75)]); f.path([up.top, (7.175, 2.75), (6.41, 2.75)])
    f.arrow((6.3, 2.86), dp.bottom); f.arrow(dp.top, yo.bottom)
    f.text(4.6, 5.3, r"$\mathrm{FFN}(x) = W_{down}\,(\mathrm{SiLU}(W_{gate}\,x) \odot W_{up}\,x)$" "\n" r"$\mathrm{SiLU}(u) = u\cdot\sigma(u)$", fs=9, ha="left", color="#4A5568")
    # ViT block
    f.group(8.45, 0.1, 4.0, 6.15, "ViT block（視覺編碼器，× 24）", "attn", fs=10, alpha=0.10, label_xy=(8.6, 6.05))
    vi = f.box(9.65, 0.25, 1.6, 0.4, "z（1024）", "io", fs=9.5)
    v1 = f.box(9.45, 1.0, 2.0, 0.4, "LayerNorm", "norm", fs=9)
    v2 = f.box(9.45, 1.65, 2.0, 0.6, "MHSA（16 頭）\n2D RoPE（h, w）", "attn", fs=8.6)
    vp = f.plus(10.45, 2.6)
    v3 = f.box(9.45, 2.95, 2.0, 0.4, "LayerNorm", "norm", fs=9)
    v4 = f.box(9.45, 3.6, 2.0, 0.6, "MLP 1024 → 4096 → 1024\nGELU（tanh 近似）", "ffn", fs=8.1)
    vq = f.plus(10.45, 4.55)
    vo = f.box(9.65, 4.95, 1.6, 0.4, "z′", "io", fs=9.5)
    f.arrow(vi.top, v1.bottom); f.arrow(v1.top, v2.bottom); f.arrow(v2.top, (10.45, 2.49)); f.arrow((10.45, 2.71), v3.bottom)
    f.arrow(v3.top, v4.bottom); f.arrow(v4.top, (10.45, 4.44)); f.arrow((10.45, 4.66), vo.bottom)
    f.path([(10.45, 0.8), (8.7, 0.8), (8.7, 2.6), (10.34, 2.6)], color="#718096")
    f.path([(10.45, 2.8), (12.1, 2.8), (12.1, 4.55), (10.56, 4.55)], color="#718096")
    f.text(8.6, 5.65, "輸入前：Conv3d patch（2×16×16）+ 學習式位置\n嵌入（48×48 網格，依影像大小 bilinear 插值）", fs=8.2, ha="left", color="#4A5568")
    f.save(OUT / "R7_layer_wrappers.png")


# ---------------------------------------------------------------- R8  native one-way prompt & readout
def native_prompt():
    f = Fig(13.4, 5.6)
    lines = [
        ("<|im_start|>system", "#6B46C1"),
        ("You are a decision engine. You read a record and answer one question about it by", INK),
        ("choosing exactly one option. Reply with a single letter.<|im_end|>", INK),
        ("<|im_start|>user", "#6B46C1"),
        ("<|vision_start|><|image_pad|> × N<|vision_end|>    ← 緊貼 ROI 的特寫（[image 1]）", "#C05621"),
        ('record: {"image":"[image 1]","document":"purchase order","field":"quantity 數量",', INK),
        ('        "note":"The image is a crop of this one field. Red stamps and table lines are', INK),
        ('        not part of the value. Thousands separators and currency symbols do not matter."}', INK),
        ("question: Which option is exactly the value written in [image 1]?", INK),
        ("options:", INK), ("A) 274: 274", INK), ("B) 2743: 2743", INK), ("C) 2274: 2274<|im_end|>", INK),
        ("<|im_start|>assistant", "#6B46C1"), ("<think>", "#718096"), ("", INK), ("</think>", "#718096"), ("", INK),
        ("Answer: ▮", "#B91C1C"),
    ]
    f.box(0.2, 0.15, 8.4, 5.3, "", "plain")
    for i, (s, c) in enumerate(lines):
        f.text(0.35, 5.25 - i * 0.272, s, fs=8.6, ha="left", va="center", family=MONO, color=c)
    f.text(8.85, 5.2, "原生 one-way 讀法（模型卡 serve_config.json + shim）", fs=10.5, ha="left", weight="bold")
    steps = ["① 一次前向傳播，取 ▮ 位置的隱藏向量 x（fp32）",
             "② 只對標籤 token 算 logit：ℓ_L = w_Lᵀ·x\n   ' A' = 357、' B' = 417、' C' = 351、' D' = 414",
             "③ p(L) = exp(ℓ_L / T) / Σ_L′ exp(ℓ_L′ / T)，T = 1.0",
             "④ noul（是非題）：A) true「the statement holds」\n   B) false「it does not」→ p_yes = p(A)",
             "⑤ 循環排列：A/B/C 三種順序各讀一次，對應回原選項\n   後取平均：p_avg(o) = (1/n)·Σ_π p_π(o)"]
    y = 4.65
    for s in steps:
        n = s.count("\n") + 1
        f.text(8.85, y, s, fs=9.2, ha="left", va="top")
        y -= 0.42 * n + 0.18
    f.text(8.85, 0.55, "對照（letter，Phase 1–4 自訂格式）：無 system prompt、\n'Answer with the option letter only.'、讀 'A' 與 ' A' 兩種 token", fs=8.6, ha="left", color="#4A5568")
    f.save(OUT / "R8_native_prompt.png")


if __name__ == "__main__":
    for fn in (drex, ppocr_det, lcnetv4_block, ppocr_rec, ctc_figure, h2o_overview, gdn_ga, layer_wrappers, native_prompt):
        fn(); print("ok", fn.__name__)
