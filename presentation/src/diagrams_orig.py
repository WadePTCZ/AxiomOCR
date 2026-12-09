"""Original architecture diagrams of this study (Phase 1–5)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from diag_lib import Fig

OUT = Path(__file__).resolve().parents[1] / "figs"
OUT.mkdir(exist_ok=True)
RED = "#B91C1C"


def flag(f, x, y, s, fs=8.3, ha="left"):
    f.text(x, y, s, fs=fs, ha=ha, color=RED, weight="bold")


# ---------------------------------------------------------------- O1  Phase 1–2 (Cells 1–8)
def phase12():
    f = Fig(15.0, 6.2)
    inp = f.box(0.2, 2.3, 1.5, 1.6, "Input\n文件影像\n合成發票 /\nFUNSD 表單", "io", fs=9.5)
    f.group(1.95, 1.55, 2.3, 3.4, "Stage 1（CPU）", "conv", fs=10)
    po = f.box(2.05, 3.0, 2.1, 1.45, "PaddleOCR 3.x\nPP-OCRv6_medium\ndet + rec\n+ 文字行方向分類", "conv", fs=9)
    ob = f.box(2.05, 1.7, 2.1, 1.0, "OCRBlock 清單\n(bbox, text, conf)", "io", fs=9)
    f.path([inp.right, (1.85, 3.1), (1.85, 3.72), (2.05, 3.72)]); f.arrow(po.bottom, ob.top)
    f.group(4.5, 0.95, 2.5, 4.55, "四層漏斗路由（Cell 2）", "orig", fs=10)
    t1 = f.box(4.6, 4.05, 2.3, 0.95, "Tier 1 快速放行\nconf ≥ 0.96，不含數字或\n勾選框，不是短碎框", "plain", fs=8.3)
    t2 = f.box(4.6, 3.05, 2.3, 0.9, "Tier 2 規則強制送審\n含數字、$、%、□、[x]、\nYes/No、是/否", "orig", fs=8.3)
    t3 = f.box(4.6, 2.05, 2.3, 0.9, "Tier 3 灰區\n0.50 ≤ conf < 0.96，\n或 ≤ 2 字、寬高比 < 0.4", "orig", fs=8.3)
    t4 = f.box(4.6, 1.05, 2.3, 0.9, "Tier 4 嚴重模糊\nconf < 0.50", "orig", fs=8.3)
    f.path([ob.right, (4.35, 2.2), (4.35, 3.0), (4.6, 3.0)])
    dv = f.box(7.3, 2.25, 2.2, 2.05, "雙視角裁切（Cell 3）\nImage 1：左右外擴 1.5h、\n上下外擴 0.5h；短邊 < 40 px\n時放大到 48 px 並銳化\nImage 2：整頁縮圖加紅框\n兩張合計 ≤ 1.4 MP", "proc", fs=8.2)
    for t in (t2, t3, t4):
        f.path([t.right, (7.1, t.center[1]), (7.1, 3.27), (7.3, 3.27)])
    flag(f, 7.3, 4.5, "✗ F2：之後的重讀也用這張加寬圖")
    yn = f.box(9.85, 3.3, 2.3, 1.35, "Stage 2（GPU）是非題查核\nH2O-Lightning-4B\n自訂 prompt：「Image 1 是否\n完全等於 '…'？」→ P(Yes)", "attn", fs=8.4)
    flag(f, 9.85, 4.85, "✗ F3 / F9：問題定義不清、\n非原生格式；AUROC 0.45")
    f.path([dv.right, (9.65, 3.27), (9.65, 3.97), (9.85, 3.97)])
    d = f.diamond(12.95, 3.97, 1.3, 1.15, "P(Yes)\n≥ τ？", "warn", fs=9.5)
    f.arrow(yn.right, (12.3, 3.97))
    out = f.box(13.95, 1.0, 0.95, 4.2, "Output\n每個區塊的\nfinal_text\n＋\n動作標記", "io", fs=9)
    f.arrow((13.6, 3.97), (13.95, 3.97)); f.text(13.75, 4.15, "是", fs=9)
    f.path([t1.right, (7.1, t1.center[1]), (7.1, 5.75), (14.42, 5.75), (14.42, 5.2)]); f.text(10.6, 5.92, "Tier 1：直接輸出 PaddleOCR 結果", fs=8.5, color="#4A5568")
    f.group(7.2, 0.05, 6.55, 1.6, "Stage 3 修正（Cell 4）", "head", fs=9.5, label_xy=(7.3, 1.48))
    ro = f.box(7.3, 0.15, 2.2, 1.1, "增強重讀\n2.5× bicubic + CLAHE\n→ PaddleOCR det + rec\n→ 候選 B", "proc", fs=8.2)
    ch = f.box(9.75, 0.15, 2.0, 1.1, "選擇題 A / B / C\nA = 原 OCR、B = 重讀、\nC = 雜訊 / 空白", "attn", fs=8.2)
    gd = f.box(12.0, 0.15, 1.65, 1.1, "防呆回退\n|B| < 0.5|A| 且\n|A| > 8 → 保留 A", "orig", fs=8.2)
    f.arrow(ro.right, ch.left); f.arrow(ch.right, gd.left); f.path([gd.right, (13.8, 0.7), (13.8, 1.3), (13.95, 1.3)])
    f.path([(12.95, 3.395), (12.95, 1.95), (8.4, 1.95), (8.4, 1.25)]); f.text(13.1, 2.4, "否", fs=9)
    f.path([(8.0, 2.25), (8.0, 1.25)]); f.text(7.75, 1.8, "Tier 4", fs=8.5, color="#4A5568")
    flag(f, 9.75, 1.42, "✗ F6：原 OCR 永遠放在 A")
    f.text(0.2, 1.3, "Stage 3：重讀結果 B 與 A 相同時直接確認\n（CONFIRMED），不出選擇題", fs=8.3, ha="left", color="#4A5568")
    f.text(0.2, 0.45, "SHIM_NOUL_FLOOR = 0 是 shim 伺服器的設定；\nnotebook 直接讀 logits，所以這個設定沒有作用", fs=8.3, ha="left", color="#4A5568")
    f.save(OUT / "O1_phase12_pipeline.png")


# ---------------------------------------------------------------- O2  Phase 4 (Cells 9–12)
def phase4():
    f = Fig(15.0, 6.4)
    inp = f.box(0.2, 2.5, 1.45, 1.4, "Input\nFUNSD 50 頁 /\n模擬 PO 單", "io", fs=9.5)
    s1 = f.box(1.95, 2.35, 2.1, 1.7, "PaddleOCR 整頁\ndet + rec\n＋四層漏斗\n（Tier 1 直接放行）", "conv", fs=9)
    f.arrow(inp.right, s1.left)
    dv = f.box(4.35, 2.55, 1.7, 1.3, "雙視角裁切\n（加寬圖 +\n整頁縮圖）", "proc", fs=9)
    f.arrow(s1.right, dv.left)
    flag(f, 4.3, 2.3, "✗ F2：重讀加寬圖")
    f.group(6.35, 0.3, 4.15, 5.6, "多軌候選（零 VLM）", "proc", fs=10)
    ta = f.box(6.5, 4.55, 3.85, 0.85, "Track A：原始 PaddleOCR 文字", "plain", fs=9)
    tb = f.box(6.5, 3.1, 3.85, 1.3, "Track B（Cell 9）去格線：自適應二值化 →\n形態學開運算（水平 ≥ 0.35W、垂直 ≥ 0.65H）\n→ 抹白 → CLAHE 2.5 → 放大 2.5×\n→ PaddleOCR det + rec", "proc", fs=8.2)
    tc = f.box(6.5, 1.65, 3.85, 1.3, "Track C（Cell 11）紅章比例 ≥ 1.5% 才觸發：\nHSV 紅色（H ∈ [0,12] ∪ [165,180]，S ≥ 45）\n且 max(G, B) ≥ 75 → 抹白 → 去格線\n→ 2×2 侵蝕 → PaddleOCR det + rec", "proc", fs=8.2)
    td = f.box(6.5, 0.45, 3.85, 1.05, "Top-2（Cell 12）：CTC hook 取每個字元的\n第 1、2 名；margin < 0.45 → 換成第 2 名", "proc", fs=8.2)
    flag(f, 6.5, 0.2, "✗ F1：hook 掛在 instance 上，從未觸發")
    for t in (ta, tb, tc, td):
        f.path([dv.right, (6.25, 3.2), (6.25, t.center[1]), (6.5, t.center[1])])
    dd = f.box(10.8, 2.5, 1.5, 1.4, "候選去重\n（字串完全\n相同才合併）", "orig", fs=9)
    for t in (ta, tb, tc, td):
        f.path([t.right, (10.6, t.center[1]), (10.6, 3.2), (10.8, 3.2)])
    d = f.diamond(12.95, 3.2, 1.15, 1.1, "唯一\n候選？", "warn", fs=9.5)
    f.arrow(dd.right, (12.375, 3.2))
    ch = f.box(12.4, 0.55, 2.4, 1.5, "動態選擇題（H2O-4B）\nA–D = 各軌候選，\n最後一項 = [雜訊 / 空白]\n＋防呆回退", "attn", fs=8.5)
    flag(f, 12.4, 0.3, "✗ F6：89% 判給 A")
    out = f.box(13.75, 4.25, 1.15, 1.6, "Output\n最終文字", "io", fs=9.5)
    f.path([(12.95, 3.75), (12.95, 5.05), (13.75, 5.05)]); f.text(12.75, 4.4, "是", fs=9)
    f.arrow((12.95, 2.65), (12.95, 2.05)); f.text(13.1, 2.35, "否", fs=9)
    f.path([ch.right, (14.9, 1.3), (14.9, 4.0), (14.33, 4.0), (14.33, 4.25)])
    f.text(0.2, 5.6, "Cell 10 實測：2,496 框 → 1,028 進入重讀 → 568 有分歧送決策模型（22.8%）；\n其中 54 個採用新候選，CER 7.16% → 8.73%，延遲中位數 42 → 94 秒/頁", fs=8.6, ha="left", color="#4A5568")
    f.save(OUT / "O2_phase4_pipeline.png")


# ---------------------------------------------------------------- O3  Phase 5 full system (E1–E5 + gate)
def phase5():
    f = Fig(15.0, 7.6)
    f.group(0.15, 3.95, 1.95, 3.5, "Inputs", "plain", fs=10)
    img = f.box(0.25, 6.15, 1.75, 0.85, "頁面影像\n（掃描 / 傳真）", "io", fs=9)
    roi = f.box(0.25, 5.05, 1.75, 0.85, "欄位 ROI\n（版面模板）", "io", fs=9)
    erp = f.box(0.25, 4.05, 1.75, 0.8, "ERP 料號主檔\n＋領域規則", "io", fs=9)
    # E1 lane
    po = f.box(2.4, 6.15, 2.0, 0.85, "PaddleOCR 整頁\ndet + rec（CPU）", "conv", fs=9)
    asg = f.box(4.7, 6.15, 2.3, 0.85, "依 ROI 指派文字行\n（中心點落在 ROI 內）", "proc", fs=8.8)
    f.arrow(img.right, po.left); f.arrow(po.right, asg.left)
    # ROI lane
    cr = f.box(2.4, 4.6, 2.0, 0.85, "緊貼 ROI 裁切\n（向內縮 3 px）", "proc", fs=9)
    f.path([img.right, (2.2, 6.575), (2.2, 5.15), (2.4, 5.15)]); f.path([roi.right, (2.2, 5.475)], color="#2D3748")
    f.group(4.7, 3.82, 2.3, 2.23, "4 條 TTA 軌道", "proc", fs=9, label_xy=(4.8, 5.9))
    tr = [f.box(4.8, 5.3, 2.1, 0.38, "T0 原圖", "proc", fs=8.6),
          f.box(4.8, 4.86, 2.1, 0.38, "T1 去紅章（HSV＋暗墨保護）", "proc", fs=7.9),
          f.box(4.8, 4.42, 2.1, 0.38, "T2 去紅章＋去格線", "proc", fs=8.4),
          f.box(4.8, 3.98, 2.1, 0.38, "T3 Otsu 二值化", "proc", fs=8.4)]
    f.arrow(cr.right, (4.7, 5.03))
    rec = f.box(7.3, 4.35, 2.2, 1.5, "PP-OCRv6 rec-only\n（不偵測、批次）\n類別層級 CTC hook\n→ 文字、分數、P", "conv", fs=8.8)
    f.arrow((7.0, 4.97), (7.3, 4.97))
    e1 = f.box(9.8, 6.15, 2.3, 0.85, "E1：整頁 OCR 結果\n（多數決 0.5 票）", "plain", fs=8.8)
    f.arrow(asg.right, (7.15, 6.575)); f.path([(7.15, 6.575), (9.8, 6.575)])
    e1b = f.box(9.8, 5.2, 2.3, 0.7, "E1b：T0 文字\n（最強的純 OCR 基準）", "plain", fs=8.8)
    e2 = f.box(9.8, 4.3, 2.3, 0.7, "E2：多數決\n4 軌＋整頁，同票比分數", "plain", fs=8.6)
    nb = f.box(9.8, 3.35, 2.3, 0.75, "限定字元集解碼\n＋ N-best 候選（每軌）", "orig", fs=8.8)
    f.path([rec.right, (9.65, 5.1), (9.65, 5.55), (9.8, 5.55)])
    f.path([(9.65, 5.1), (9.65, 4.65), (9.8, 4.65)]); f.path([(9.65, 4.65), (9.65, 3.72), (9.8, 3.72)])
    ev = f.box(12.4, 3.35, 2.45, 1.65, "候選證據\nev(v) = Σ 軌道票\n＋ 0.5·Σ N-best·e^(Δlog p)\n＋ 0.5·[整頁 = v]\nE3 = argmax ev", "orig", fs=8.6)
    f.arrow(nb.right, (12.4, 3.72)); f.path([e1.right, (13.6, 6.575), (13.6, 5.0)])
    # row 2
    f.path([(13.6, 3.35), (13.6, 3.1), (1.2, 3.1), (1.2, 2.75)])
    f.path([erp.bottom, (1.125, 3.6), (0.75, 3.6), (0.75, 2.75)], color="#718096")
    sv = f.box(0.25, 0.25, 3.3, 2.5, "約束 MAP 求解器（E4）\nmin Σ −log P(v_k) + λ ·（違反數）\n每列 Q×P = A（±0.5）、ΣA = 小計、\n稅 = round(5% × 小計)、總計 = 小計 + 稅、\n統一編號檢核碼、日期、PO 格式、\n料號 ∈ ERP；beam search（寬 32）", "orig", fs=8.4)
    fl = f.box(3.85, 0.7, 2.25, 1.6, "E4 值＋旗標\nderived（推導值）\nrow_ok / doc_ok\nfmt_ok / ambiguous", "io", fs=8.6)
    f.arrow(sv.right, fl.left)
    de = f.box(6.4, 0.25, 3.6, 2.5, "決策模型階段（E5）H2O-Lightning-4B\n原生 one-way 讀法，只看緊貼 ROI 特寫\n① 不確定列 / 歧義欄位 → 選擇題\n（3 種循環排列取平均）\n② 釘住選定值 → 重新求解\n③ 仍是推導值 → 是非題驗證\n（p_yes < 0.5 → 改回最佳觀察值）", "attn", fs=8.4)
    f.arrow(fl.right, de.left)
    gt = f.box(10.3, 0.25, 2.3, 2.5, "選擇性閘門\n特徵：投票占比、\nmargin、旗標、\n決策模型信心\n→ logistic 分數\n→ SGR 門檻\n（CP 上界 ≤ α）", "orig", fs=8.4)
    f.arrow(de.right, gt.left)
    a = f.box(12.9, 1.55, 1.95, 1.2, "自動接受\n（直接入帳）", "io", fs=9)
    h = f.box(12.9, 0.25, 1.95, 1.05, "送人工確認", "io", fs=9)
    f.path([gt.right, (12.75, 1.5), (12.75, 2.15), (12.9, 2.15)]); f.path([(12.75, 1.5), (12.75, 0.78), (12.9, 0.78)])
    f.text(12.55, 2.35, "≥ θ", fs=8.5); f.text(12.55, 0.55, "< θ", fs=8.5)
    f.legend(2.4, 7.35, [("conv", "PaddleOCR"), ("proc", "影像處理 / 規則"), ("orig", "本研究方法"), ("attn", "決策模型"), ("io", "資料")], dx=2.05)
    f.save(OUT / "O3_phase5_system.png")


# ---------------------------------------------------------------- O4  constraint solver
def solver():
    f = Fig(14.6, 6.0)
    c = f.box(0.2, 2.35, 1.9, 1.3, "Input\n每個欄位的候選\n(v, ev(v))，來自 E3", "io", fs=9)
    ct = f.box(2.4, 1.95, 3.0, 2.1, "代價表（每欄最多 4 個候選）\n\n"
               "c(v) = −log[(1 − ε_f) · ev(v) / Σev]\n"
               "推導值：c_der = −log ε_f\n"
               "ε_f = 0.002 + 0.2·(1 − ev_top / max(Σev, 4.5))",
               "orig", fs=8.6)
    f.arrow(c.right, ct.left)
    fm = f.box(5.8, 4.15, 3.3, 1.45, "① 格式 / 主檔欄位\n取第一個 fmt_ok 的候選（統編檢核、\n日期合法、PO-dddd-ddddd）\n料號不在主檔 → 編輯距離 ≤ 2 的最近料號（推導）", "orig", fs=8.4)
    rh = f.box(5.8, 0.3, 3.3, 3.5, "② 每列假設（數量 q、單價 p、金額 a）\n(a) 觀察三元組且 |q·p − a| ≤ 0.5\n(b) 推導金額 a = round(q·p)\n(c) 推導數量 q = a / p（必須是正整數）\n(d) 推導單價 p = round(a / q, 2)，\n     且 |q·p − a| ≤ 0.5\n取代價最低的 5 個，\n並一定保留「各取第一名但違反約束」\n的假設（代價 +λ）← 廠商算錯時的正解", "orig", fs=8.4)
    f.path([ct.right, (5.6, 3.0), (5.6, 4.87), (5.8, 4.87)]); f.path([(5.6, 3.0), (5.6, 2.05), (5.8, 2.05)])
    bs = f.box(9.45, 1.35, 1.9, 1.4, "逐列 beam search\n保留總代價最低\n的 32 組", "head", fs=9)
    f.arrow(rh.right, (9.45, 2.05))
    tt = f.box(11.7, 0.3, 2.7, 2.7, "③ 合計層\nS ∈ 觀察 ∪ {Σa}\nT ∈ 觀察 ∪ {round(0.05·S)}\nG ∈ 觀察 ∪ {S + T}\n每條不成立的約束 +λ（λ = 6）\n選總代價最小者", "orig", fs=8.6)
    f.arrow(bs.right, (11.7, 2.05))
    out = f.box(11.7, 3.45, 2.7, 2.15, "Output（E4）\n每欄的值＋旗標：\nderived、fmt_ok、\nrow_ok、doc_ok、\nambiguous", "io", fs=9)
    f.arrow(tt.top, out.bottom); f.path([fm.right, (11.5, 4.87), (11.5, 4.52), (11.7, 4.52)])
    f.text(0.2, 1.4, "為什麼 ε_f 要隨一致度變化：\n4 軌都讀到同一個值時推導值很貴，\n避免讀得很清楚的值被算術改掉；\n只有一軌讀得出來時推導值便宜。", fs=8.5, ha="left", color="#4A5568")
    f.save(OUT / "O4_solver.png")


# ---------------------------------------------------------------- O5  E5 call policy
def e5_policy():
    f = Fig(14.6, 5.4)
    s = f.box(0.2, 2.05, 1.7, 1.3, "Input\nE4 值＋旗標\n＋頁面影像", "io", fs=9)
    d1 = f.diamond(3.5, 2.7, 3.0, 2.2, "需要看圖？\n(a) 同一列有推導值，且本欄\n不是料號、本身不是推導值\n(b) 格式欄位有歧義，且第二名\n合法候選的證據 ≥ 第一名一半", "warn", fs=8)
    f.arrow(s.right, (2.0, 2.7))
    no = f.box(2.5, 0.1, 2.0, 0.85, "否：維持 E4\n（違反約束的列不問，\n交給閘門）", "plain", fs=7.9)
    f.arrow((3.5, 1.6), no.top)
    ch = f.box(5.25, 1.75, 2.5, 1.9, "選擇題（choice）\n選項 = E4 值＋E3 前 3 名\n3 種循環排列各讀一次，\n對應回原選項後取平均，\n選平均機率最高者", "attn", fs=8.5)
    f.arrow((5.0, 2.7), ch.left); f.text(5.1, 2.9, "是", fs=9)
    pin = f.box(8.0, 1.95, 1.8, 1.5, "釘住選定值\n（視為 4.5 票\n全票一致）", "orig", fs=8.8)
    rs = f.box(10.05, 1.95, 1.5, 1.5, "整頁重新\n求解", "orig", fs=9)
    f.arrow(ch.right, pin.left); f.arrow(pin.right, rs.left)
    d2 = f.diamond(12.6, 2.7, 1.7, 1.4, "仍是推導值\n且還沒問過？", "warn", fs=8.2)
    f.arrow(rs.right, (11.75, 2.7))
    vf = f.box(10.8, 4.0, 3.55, 1.25, "是非題（noul）驗證\n'[image 1] shows exactly \"v\".'\np_yes < 0.5 → 改回最佳觀察候選", "attn", fs=8.6)
    f.arrow((12.6, 3.4), (12.6, 4.0)); f.text(12.75, 3.65, "是", fs=9)
    out = f.box(12.0, 0.15, 2.4, 1.2, "Output：E5 值\n重新檢查約束旗標\n→ 選擇性閘門", "io", fs=8.6)
    f.arrow((12.6, 2.0), (12.6, 1.35)); f.text(12.75, 1.7, "否", fs=9)
    f.path([vf.right, (14.5, 4.62), (14.5, 0.75), (14.4, 0.75)])
    f.text(5.25, 4.85, "決策模型只看緊貼 ROI 的特寫（不再附整頁縮圖）；\n140 頁共 94 題（選擇 60、驗證 34），平均每頁 1.52 次前向傳播。", fs=8.6, ha="left", color="#4A5568")
    f.save(OUT / "O5_e5_policy.png")


# ---------------------------------------------------------------- O6  synthetic benchmark generator
def bench_gen():
    f = Fig(14.8, 3.7)
    steps = [
        ("conv", "① 版面", "A4 1240×1754 px\n表頭：單號、日期、\n統編、廠商\n明細 3–6 列\n合計：小計 / 稅 / 總計"),
        ("proc", "② 內容（GT）", "PO-2026-ddddd\n合法統一編號\n料號取自 80 項主檔\nq·p 四捨五入 = 金額\n稅 = round(5% × 小計)"),
        ("orig", "③ 廠商算錯", "只在壓力頁：\n8% 的列金額\n被改 ±1–99\nGT = 紙上印的數字"),
        ("proc", "④ 手寫", "MNIST 真人數字\n藍色原子筆墨色\n一般頁 55% 有手寫；\n壓力頁 90%"),
        ("orig", "⑤ 紅章", "圓章 / 方章\n一般頁 60%（1–2 個）\n壓力頁 100%（2–3 個）\n透明度 0.6–1.0＋模糊"),
        ("proc", "⑥ 掃描 / 傳真退化", "旋轉 ±0.8°（±1.2°）\n傳真縮放 0.55–0.8\n高斯模糊、雜訊\nJPEG 品質 25–85"),
    ]
    x = 0.2
    prev = None
    for k, t, s in steps:
        b = f.box(x, 0.2, 1.95, 2.6, "", k)
        f.text(x + 0.975, 2.5, t, fs=10, weight="bold")
        f.text(x + 0.975, 1.35, s, fs=8.6)
        if prev:
            f.arrow(prev.right, b.left)
        prev, x = b, x + 2.2
    out = f.box(13.4, 0.2, 1.25, 2.6, "Output\n頁面 PNG\n＋ GT JSON\n（欄位、型別、\nGT、ROI、\n蓋章 / 手寫\n旗標）", "io", fs=8.4)
    f.arrow(prev.right, out.left)
    f.text(0.2, 3.3, "140 頁 / 3,340 欄位：前 100 頁一般頁，後 40 頁壓力頁；固定亂數種子 2026（可重現）。括號內是壓力頁的設定。", fs=9.5, ha="left", color="#4A5568")
    f.save(OUT / "O6_benchmark_generator.png")


# ---------------------------------------------------------------- O7  evaluation protocol
def eval_protocol():
    f = Fig(14.6, 5.0)
    b = f.box(0.2, 1.6, 1.8, 1.6, "140 頁\n3,340 欄位\nE1–E5 的預測", "io", fs=9.5)
    ev = f.box(2.35, 3.15, 1.6, 1.4, "偶數頁 70 頁\n校準集", "plain", fs=9)
    od = f.box(2.35, 0.35, 1.6, 1.4, "奇數頁 70 頁\n測試集", "plain", fs=9)
    f.path([b.right, (2.2, 2.4), (2.2, 3.85), (2.35, 3.85)]); f.path([(2.2, 2.4), (2.2, 1.05), (2.35, 1.05)])
    acc = f.box(4.4, 1.6, 2.7, 1.6, "A. 欄位準確率（不做閘門）\n全部 / 乾淨 / 蓋章 / 手寫 /\n一般頁 / 壓力頁 / 整頁全對", "head", fs=8.8)
    f.arrow(b.right, acc.left)
    pr = f.box(7.45, 1.6, 3.1, 1.6, "B. 配對檢定（同一批欄位）\nMcNemar 精確檢定\n以頁為單位 bootstrap 2,000 次\n→ ΔAcc 的 95% 信賴區間", "head", fs=8.8)
    f.arrow(acc.right, pr.left)
    lr = f.box(4.4, 3.45, 2.7, 1.3, "C1. 擬合信心分數\nlogistic regression\n（只用校準集）", "orig", fs=8.8)
    sg = f.box(7.45, 3.45, 3.1, 1.3, "C2. SGR 定門檻 θ\nCP 上界(錯誤數, m, δ/k) ≤ α\nα ∈ {0.5, 1, 2}%，δ = 0.05", "orig", fs=8.8)
    f.arrow(ev.right, (4.4, 3.85)); f.arrow(lr.right, sg.left)
    te = f.box(10.9, 3.45, 3.5, 1.3, "C3. 只在測試集回報\n自動化率、實測風險、\n每頁人工欄位數、AURC", "head", fs=8.8)
    f.arrow(sg.right, te.left); f.path([od.right, (10.75, 1.05), (10.75, 3.75), (10.9, 3.75)])
    sub = f.box(10.9, 0.35, 3.5, 2.6, "D. 子集合\n沒參與調參的壓力頁 109–139\n（求解器是看過 100–108 頁後\n修正的，所以分開回報）\n廠商算錯的 19 個欄位\n決策模型：選擇題 / 驗證題準確率", "plain", fs=8.6)
    f.arrow(pr.right, (10.9, 2.4))
    f.save(OUT / "O7_eval_protocol.png")


# ---------------------------------------------------------------- O8  large-sample probe design
def probe_design():
    f = Fig(14.6, 4.2)
    a = f.box(0.2, 1.2, 2.0, 1.8, "140 頁所有\n非料號欄位\n＋ E3 候選排序", "io", fs=9.5)
    b = f.box(2.55, 1.2, 2.6, 1.8, "篩題\nE3 前 3 名有 ≥ 2 個候選，\n且正確答案在前 3 名內\n→ 2,670 題", "orig", fs=9)
    c = f.box(5.5, 1.2, 2.8, 1.8, "決策模型讀圖\nnative / letter 兩種格式\n每題 3 種循環排列\n每種格式 7,983 次前向傳播", "attn", fs=9)
    d = f.box(8.65, 2.25, 2.7, 1.2, "決策模型答案\nargmax p_avg（去偏）\n或第一種排列（不去偏）", "head", fs=8.8)
    e = f.box(8.65, 0.55, 2.7, 1.2, "OCR 自己的第一名\n（E3 排序的 top-1）", "plain", fs=8.8)
    g = f.box(11.7, 0.55, 2.7, 2.9, "在同一批題目上比較\n準確率（全部 / OCR 答錯 /\n蓋章 / 手寫）\nMcNemar 配對檢定\n信心值 p_top 的 AUROC\n與分箱準確率", "head", fs=8.8)
    f.arrow(a.right, b.left); f.arrow(b.right, c.left)
    f.path([c.right, (8.5, 2.1), (8.5, 2.85), (8.65, 2.85)]); f.path([(5.0, 1.2), (5.0, 0.3), (8.4, 0.3), (8.4, 1.15), (8.65, 1.15)])
    f.path([d.right, (11.55, 2.85), (11.55, 2.0), (11.7, 2.0)]); f.path([e.right, (11.55, 1.15), (11.55, 2.0)])
    f.text(0.2, 3.75, "目的：E5 只問了 94 題而且多是簡單題，檢定力不足 → 直接量「給定正確答案在候選中，決策模型挑得比 OCR 準嗎？」", fs=9.5, ha="left", color="#4A5568")
    f.save(OUT / "O8_probe_design.png")


if __name__ == "__main__":
    for fn in (phase12, phase4, phase5, solver, e5_policy, bench_gen, eval_protocol, probe_design):
        fn(); print("ok", fn.__name__)
