"""第 25 節：Phase 30R（2026-12-18 ～ 12-19）—— 依另一台電腦的 Phase 30 實驗紀錄與復現指南，在本機（RTX 5060 Ti 16 GB）重寫並復現
「LiLT ＋ GeoLayoutLM 關係頭」的 key → value 連結、與 VLM 比較；新的一批發票樣本 19 份；再拿掉 8 GB 顯卡的妥協（PROTOCOL6）。
數字來源：phase30r_results/summary30r.json（table30r.py 從 score_all.json、gold_stats.json、e2e_stats.json、D:/p30r/runs/*/eval_val.json 整理）、
paired_inv_E4full.json（第一部分 P22 vs P23）。指南的數字（「指南」欄）抄自 參考資料/20261218/Phase30_實驗紀錄與復現指南.md §9，以常數記錄。"""
import json

from deck_lib import *          # noqa: F401,F403
from build_phase18_19 import _section, _box

PROJ = ROOT.parent
R30 = PROJ / "phase30r_results"
D_, Dp_ = "ENS(C2+B1)+ser@0.5", "ENS(C3+B1)+ser@0.5"
D2_, D4_ = "ENS(C2nc+B2)+ser@0.5", "ENS(C4+B2)+ser@0.5"


def _j(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


SM = _j(R30 / "summary30r.json") or {}
P1 = _j(R30 / "paired_inv_E4full.json") or {}

# ---- 指南 §9 的數字（另一台電腦：RTX 3050 8 GB）
G_GOLD = {"A1": (38.7, 42.4, 40.5), "A2": (72.3, 75.2, 73.7), "C1": (73.2, 73.8, 73.5), "C2": (79.4, 76.7, 78.0), "C3": (70.6, 78.6, 74.4),
          "B0": (77.0, 34.6, 47.7), "B1": (36.2, 64.7, 46.4), "D(C2)": (86.2, 78.0, 81.9)}
G_GOLD_GL = {"B0": 51.9, "B1": 83.0, "A2": 79.2, "C1": 78.7, "C2": 82.1, "C3": 81.8, "A1": 44.8}
G_GOLD_PAIR = {"C2 - C1": (4.5, 2.1, 6.9), "C2 - A2": (4.3, 2.0, 6.7), "C2 - C3": (3.6, 1.2, 6.0), "D(C2) - C2": (3.8, 2.1, 5.5),
               "C1 - A1": (33.1, 29.8, 36.3), "C1 - B1": (27.1, 22.1, 32.0), "C1 - B0": (25.8, 18.5, 33.6)}
G_XF = {"rules": 13.2, "rules+GBDT": 32.5, "A1@0.5": 28.2, "A2+ser@0.5": 48.1, "C1@0.5": 46.1, "C2+ser@0.5": 51.2, "C3+ser@0.5": 49.1,
        "B0@0.5": 28.9, "B1@0.5": 28.0, "B1+ser@0.5": 17.4, D_: 52.5, Dp_: 50.3, "rules+C2+ser@0.5": 38.4, f"rules+{D_}": 39.1}
G_XF20 = {"rules+GBDT": 28.1, "C2+ser@0.5": 49.8, D_: 52.7, Dp_: 49.7, "VLM4": 51.6}
G_XF_PAIR = {f"{D_}|rules+GBDT": (20.1, 15.5, 25.3), f"C2+ser@0.5|rules+GBDT": (18.8, 14.6, 23.5), f"{D_}|C2+ser@0.5": (1.3, -0.4, 3.2),
             "C2+ser@0.5|A2+ser@0.5": (3.2, 1.7, 4.7), f"{D_}|{Dp_}": (2.3, 0.2, 4.2), f"{D_}|VLM4": (1.1, -10.4, 14.6),
             "rules+GBDT|VLM4": (-23.5, -33.4, -12.9), "C2+ser@0.5|VLM4": (-1.8, -12.2, 11.1), f"{Dp_}|VLM4": (-1.9, -12.6, 11.6)}
E = lambda x: f"E4full[rules+{x}]"                       # noqa: E731
G_INV = {E("GBDT"): 29.0, E("A2+ser@0.5"): 36.1, E("C2+ser@0.5"): 35.8, E("C3+ser@0.5"): 37.7, E("B0@0.5"): 37.7, E(D_): 37.9, E(Dp_): 41.1,
         "VLM4": 26.5, "C2+ser@0.5": 28.5, "C3+ser@0.5": 31.6, D_: 30.9, Dp_: 34.1}
G_INV_PAIR = {f"{E(Dp_)}|{E('GBDT')}": (12.1, 3.6, 16.7, "10 / 0"), f"{E(D_)}|{E('GBDT')}": (8.9, 2.9, 12.2, "9 / 0"),
              f"{E('C3+ser@0.5')}|{E('GBDT')}": (8.7, 4.5, 11.4, "10 / 0"), f"{E('C2+ser@0.5')}|{E('GBDT')}": (6.8, 2.9, 9.6, "10 / 0"),
              f"{E(Dp_)}|{E(D_)}": (3.2, 0.3, 4.9, "4 / 0"), f"{E('GBDT')}|VLM4": (2.4, -5.6, 17.6, "15 / 4"),
              f"{E(D_)}|VLM4": (11.3, 3.9, 23.4, "16 / 3"), f"{E(Dp_)}|VLM4": (14.6, 6.2, 24.5, "16 / 3")}
G_ERR = {E("GBDT"): (31.1, 17.3, 34.3, 17.3), E(D_): (40.9, 27.0, 15.4, 16.7), E(Dp_): (47.2, 22.7, 13.6, 16.5), "VLM4": (32.4, 16.7, 36.2, 14.7)}
NICE = {"rules": "rules（規則）", "rules+GBDT": "rules+GBDT（現行）", "A1@0.5": "A1", "A2+ser@0.5": "A2+ser", "C1@0.5": "C1", "C2+ser@0.5": "C2+ser",
        "C3+ser@0.5": "C3+ser", "B0@0.5": "B0", "B1@0.5": "B1", "B1+ser@0.5": "B1+ser", D_: "D = ENS(C2+B1)+ser", Dp_: "D′ = ENS(C3+B1)+ser",
        "rules+C2+ser@0.5": "rules+C2+ser", f"rules+{D_}": "rules+D", "B2@0.5": "B2", "C2nc+ser@0.5": "C2nc+ser", "C4+ser@0.5": "C4+ser",
        D2_: "D2 = ENS(C2nc+B2)+ser", D4_: "D4 = ENS(C4+B2)+ser", "ENS(C2+B2)+ser@0.5": "ENS(C2+B2)+ser", "VLM4": "VLM 4-bit（Qwen3.5-4B）",
        "VLM16": "VLM bf16（Qwen3.5-4B）", E("GBDT"): "E4full[rules+GBDT]（現行）", E("A2+ser@0.5"): "E4full[rules+A2+ser]",
        E("C2+ser@0.5"): "E4full[rules+C2+ser]", E("C3+ser@0.5"): "E4full[rules+C3+ser]", E("B0@0.5"): "E4full[rules+B0]",
        E(D_): "E4full[rules+D]", E(Dp_): "E4full[rules+D′]", E(D2_): "E4full[rules+D2]", E(D4_): "E4full[rules+D4]",
        E("ENS(C2+B2)+ser@0.5"): "E4full[rules+ENS(C2+B2)+ser]"}


def nm(k):
    return NICE.get(k, k.replace("@0.5", ""))


def short(k):
    """比較表用的短名稱：E4full[rules+X] → rules+X、去掉「（…）」與「 = …」。"""
    t = nm(k).split("（")[0].split(" =")[0]
    return t.replace("E4full[rules+", "rules+").replace("]", "")


def f1(x, d=1):
    return "—" if x is None else f"{100 * x:.{d}f}"


def ci(c):
    return "—" if not c else f"[{100 * c[0]:+.1f}, {100 * c[1]:+.1f}]"


def _ge(m, mode="no_label"):
    return ((SM.get("gold_eval") or {}).get(m) or {}).get(mode) or {}


def _gs(name):
    return ((SM.get("gold") or {}).get("systems") or {}).get(name) or {}


def _gp(name):
    return ((SM.get("gold") or {}).get("pairs") or {}).get(name) or {}


def _xf(name, k="F1", first20=False):
    return ((SM.get("xfund20" if first20 else "xfund") or {}).get(name) or {}).get(k)


def _inv(name, k="KV"):
    return ((SM.get("inv") or {}).get(name) or {}).get(k)


def _e2e(kind, a, b, mode="strict"):
    for r in (SM.get("e2e") or {}).get(kind) or []:
        if r["a"] == a and r["b"] == b and r.get("mode", mode) == mode:
            return r
    return None


def _d(x):
    return "—" if x is None else f"{x:+.1f}"


def _xf20d(k):
    v = _xf(k, first20=True)
    return None if v is None or k not in G_XF20 else 100 * v - G_XF20[k]


def _invd(k):
    v = _inv(k)
    return None if v is None or k not in G_INV else 100 * v - G_INV[k]


def _vlm_claim():
    a = _e2e("xfund20", D_, "VLM4")
    b = _e2e("inv", E(Dp_), "VLM4")
    c = _e2e("inv", E(Dp_), "VLM16")
    x = _e2e("xfund", D_, "VLM16")
    parts = []
    if a:
        parts.append(f"XFUND 前 20 份 D − VLM 4-bit {100 * a['dF1']:+.1f} {ci(a['ci'])}")
    if x:
        parts.append(f"50 份 D − VLM bf16 {100 * x['dF1']:+.1f} {ci(x['ci'])}")
    if b:
        parts.append(f"發票 rules+D′ − VLM 4-bit {100 * b['dKV']:+.1f} {ci(b['ci'])}（{b['better']} / {b['worse']} 份）")
    if c:
        parts.append(f"− VLM bf16 {100 * c['dKV']:+.1f} {ci(c['ci'])}")
    return "；".join(parts) if parts else "執行中"


# ------------------------------------------------------------------------- 一頁摘要與時間線（build_deck.py 用）
def onepage_title():
    k = _inv(E(Dp_))
    return (f"一頁摘要：Phase 30 的 LiLT ＋ GeoLayoutLM 在本機重寫後重現；發票樣本整份輸出 29.0 → {f1(k)}%" if k else
            "一頁摘要：Phase 30 的 LiLT ＋ GeoLayoutLM 在本機重寫、復現中")


def onepage_stats():
    s = [(f"29.0 → {f1(_inv(E(Dp_)))}%", "發票樣本 19 份：整份輸出 KV", f"現行 → rules ＋ D′（指南 41.1%）"),
         (f"{f1(_xf(D_))}%", "XFUND-zh 端到端嚴格 F1", f"集成 D；現行 32.5%（指南 D 52.5%）"),
         (f"{(SM.get('funsd') or {}).get('F1', 0) * 100:.2f}" if SM.get("funsd") else "—", "GeoLayoutLM 移植驗證",
          "官方 FUNSD RE 權重在 FUNSD test（checkpoint：89.23）")]
    v = _inv("VLM4")
    s.append((f"{f1(v)}%" if v is not None else "執行中", "VLM（Qwen3.5-4B 4-bit）發票 KV", "指南 26.5%；零 VLM 的 D′ 較高"))
    return s


def onepage_bullet():
    k, x = _inv(E(Dp_)), _xf(D_)
    b = (f"**結論 11（Phase 30R）**：依 Phase 30 指南重寫 LiLT ＋ GeoLayoutLM 關係頭與集成，在本機重現：發票樣本整份輸出 KV 29.0 → {f1(k)}%"
         f"（指南 41.1%）、XFUND 端到端 32.5 → {f1(x)}%（指南 52.5%）；GeoLayoutLM 的移植以 FUNSD 89.23 驗證")
    p = _e2e("inv", E(Dp_), "VLM4")
    if p:
        b += f"；比 4-bit VLM 高 {100 * p['dKV']:+.1f} 點 {ci(p['ci'])}"
    return b


def timeline_result():
    k = _inv(E(Dp_))
    return f"發票 KV\n29.0 →\n{f1(k)}%" if k else "LiLT ＋\nGeoLayoutLM"


def tradeoff_row():
    return ["Phase 30R", "LiLT ＋ GeoLayoutLM 關係頭（C）、GeoLayoutLM 原版（B）、集成 D（C 的類型 ＋ (C ＋ B) / 2）、規則先放 ＋ 模型補",
            "雙仿射頭（A：同輪數較差）、B 單獨（段落類型差）、規則 ＋ 模型用在表單（規則擋掉較好的模型配對）",
            f"發票 E4full KV 29.0 → {f1(_inv(E(Dp_)))}%；XFUND 端到端 32.5 → {f1(_xf(D_))}%（與指南相符）"]


# ------------------------------------------------------------------------- 第 25 節
def part_p30r(D, S):
    _section(D, "25", "Phase 30R：復現 Phase 30", "Phase 30R：在本機復現 Phase 30（LiLT ＋ GeoLayoutLM 關係頭 vs VLM）＋ 新的發票樣本",
             "使用者要求（2026-12-18）：讀 Phase 30 實驗紀錄與復現指南；新的一批發票樣本 19 份（含 GT）",
             ["要求、決定與資料", "第一部分：Phase 22 / 23 在新樣本上", "方法 A / B / C / D", "移植驗證：FUNSD 89.23、[UNK] 57.2%、B0 校準",
              "gold 段落：復現", "端到端 XFUND：復現", "發票樣本：復現", "VLM 對照", "延伸：拿掉 8 GB 顯卡的妥協", "錯誤拆解"],
             notes="Phase 30 是在另一台電腦（Windows ＋ Ubuntu RTX 3050 8 GB）做的：把 GeoLayoutLM 論文的幾何關係抽取頭移植到 LiLT 後方，"
                   "與 GeoLayoutLM 原版、LiLT ＋ 雙仿射頭、集成、Qwen3.5-4B VLM 比較。使用者把實驗紀錄與復現指南（888 行）和一批新的發票樣本給這台電腦。"
                   "使用者選擇：先用 Phase 30 的計分方式評估 Phase 22 / 23，再在本機（RTX 5060 Ti 16 GB）依指南重寫程式復現（另一台的程式與權重不複製）。"
                   "最後依事先寫好的 PROTOCOL6 拿掉 8 GB 顯卡造成的妥協。")

    # ---------------------------------------------------------------- 1 要求、決定與資料
    s = S("要求與做法：先評估 → 依指南重寫復現 → 拿掉顯卡的妥協", "25", tag="原創",
          notes="左邊是使用者的要求與兩個決定（AskUserQuestion）。中間是資料的角色：XFUND-zh 是 Phase 30 的訓練與評估資料（CC BY-NC-SA 4.0，"
                "微調後的權重只能非商用）；發票樣本 19 份裡 9 份與 Phase 23 的開發集是同一張單據（dHash ＋ 目視），所以新舊分開報。"
                "右邊是流程：計分器先只用 P22 校準到與指南的「現行」數字完全相同，凍結之後才評 P23；"
                "復現的每個模型都與指南的數字比；延伸在訓練前寫好 PROTOCOL6。")
    _box(s, 0.55, 1.3, 4.0, 2.9, "使用者的要求（12-18）", [
        "讀 Phase 30 的實驗紀錄與復現指南（另一台電腦、8 GB 顯卡）",
        "新的一批發票樣本 19 份 ＋ GT（巢狀語意 JSON，含個資）",
        "決定 1：先評估 Phase 22 / 23，再復現",
        "決定 2：依指南重寫（另一台的程式與權重不複製）"], size=11)
    _box(s, 0.55, 4.35, 4.0, 2.55, "這台電腦", [
        "RTX 5060 Ti 16 GB（指南：RTX 3050 8 GB、上限 4.6 GB）",
        "torch 2.15 cu134、transformers 5.23.0（與指南相同）",
        "GeoLayoutLM 原始碼 fb6187eb，一行不改（加相容層）"], size=11, fill=PALE_BLUE)
    _box(s, 4.75, 1.3, 4.0, 5.6, "資料的角色", [
        "XFUND-zh train 149 份 → 129 訓練 ＋ 20 dev（種子 20261218，與指南相同的切分）",
        "XFUND-zh val 50 份（1,728 組 question → answer）：gold 段落與端到端（E1 OCR）",
        "C3 / C4：加 ja / es / fr / it / de / pt 各 149 份（只用 json）",
        "發票樣本 19 份、618 個值：{{9 份}}與 Phase 23 開發集是同一張單據、{{10 份}}是新的",
        "授權：LiLT（MIT）、GeoLayoutLM（Apache-2.0）；XFUND 微調後的權重只能非商用"], size=11)
    steps = [("計分器", "只用 P22 校準 → 與指南的現行數字相同 → 凍結"), ("P22 vs P23", "新 10 份 / 重疊 9 份分開"),
             ("重寫", "A / C（LiLT）、B（GeoLayoutLM）、D、VLM"), ("驗證", "FUNSD 89.23、資料統計、B0 校準"),
             ("復現", "gold 段落、端到端 XFUND、發票"), ("延伸", "PROTOCOL6：不裁切、B 全模型、C4、VLM bf16")]
    for i, (h, b) in enumerate(steps):
        y = 1.3 + i * 0.94
        r = rect(s, 8.95, y, 1.55, 0.78, fill=SEAL if i in (0, 5) else NAVY, radius=0.1)
        shape_text(r, h, size=11.5, color=WHITE, bold=True)
        text(s, 10.6, y + 0.04, 2.25, 0.72, b, size=10, color=SLATE, anchor="m")

    # ---------------------------------------------------------------- 2 第一部分
    pi = lambda k: P1.get(k) or {}                       # noqa: E731
    s = S("第一部分：計分器重現指南；Phase 23 = Phase 22（+0 / −0）", "25", tag="原創",
          notes="計分方式照指南 §7.3 重寫：GT 的葉節點（null、空字串、布林不算），V = 值出現在系統配對的值裡（一對一），KV = 值對而且 key 對得上 GT 路徑的任一層"
                "（互相包含或 fuzz.ratio ≥ 70）。只用 P22 校準兩個指南沒寫的細節（布林不算、固定欄位用 value 且含文件類型）之後，"
                "rules / rules+GBDT / E4full 的數字與指南完全相同，表示這台電腦重跑的 P22 OCR 與 Phase 30 一致。凍結計分器（sha256 a5e92306…）之後才算 P23。"
                "Phase 23 在這批樣本上與 Phase 22 完全相同（+0 / −0）：這批沒有一圖多張的台灣車票照片，車票是大陸的，GT 的 key 名稱也不同。")
    rows = [["系統（E4full KV）", "全部 19 份", "新的 10 份", "重疊 9 份（開發資料）"]]
    for lab, key in (("P22（= 指南的現行）", "a"), ("P23（Phase 23 凍結版）", "b")):
        rows.append([lab] + [f1(pi(f"{g}|KV").get(key)) + "%" for g in ("全部 19", "新的 10", "重疊 9（Phase 23 的開發資料）")])
    rows.append(["改好 / 改壞（McNemar）"] + [f"+{pi(f'{g}|KV').get('fixed', 0)} / −{pi(f'{g}|KV').get('broken', 0)}"
                                           for g in ("全部 19", "新的 10", "重疊 9（Phase 23 的開發資料）")])
    table(s, rows, 0.55, 1.3, 7.2, col_w=[2.6, 1.4, 1.4, 1.8], size=12, row_h=0.5)
    rows = [["計分器校準（只看 P22）", "本機", "指南"], ["rules+GBDT：V / KV / 配對 / 精確率", "28.0 / 22.3 / 249 / 71.9", "28.0 / 22.3 / 249 / 71.9"],
            ["E4full：V / KV / macro / 不含大型報告", "38.7 / 29.0 / 34.0 / 31.8", "38.7 / 29.0 / 34.0 / 31.8"],
            ["E4full 配對 / 精確率", "464 / 68.1", "463 / 68.3"], ["OCR 上限", "81.4%", "81.4%"]]
    table(s, rows, 0.55, 3.55, 7.2, col_w=[3.4, 1.9, 1.9], size=11, row_h=0.45)
    text(s, 8.05, 1.3, 4.75, 5.6, bullets([
        "計分照指南 §7.3 重寫：V（值出現）、KV（值 ＋ key 對上 GT 路徑任一層）、一對一；E4full = 固定欄位 ＋ 明細 ＋ 配對",
        "只用 P22 校準 2 個指南沒寫的細節 → 數字**與指南完全相同** → 凍結（sha256）→ 才算 P23",
        "**Phase 23 = Phase 22**（+0 / −0）：這批沒有一圖多張的台灣車票；車票是大陸的、GT 的 key 名稱不同（「出發站」≠「起程站」）",
        "第四個未見測試、同樣沒有差別（XFUND 四語、Commons 第三批、這批）"], size=12), space=8)

    # ---------------------------------------------------------------- 3 方法
    s = S("方法：A / C（LiLT ＋ 關係頭）、B（GeoLayoutLM）、D（集成）", "25", tag="原創＋引用", refs=(119, 124, 125, 121),
          notes="A 與 C 共用 LiLT（infoxlm-base：文字流 768 維、版面流 192 維、雙向互注意力 BiACM）。段落表示 = 段落內 token 的平均；"
                "長文件切成 ≤ 512 token 的視窗（切點在段落邊界、約重疊一半），同一段落在多個視窗取平均。"
                "A 是 LayoutXLM 式的雙仿射分類器；C 是 GeoLayoutLM 原始碼的關係頭原樣移植（維度改成 768）："
                "CRP 是雙線性打分，RFE 把 CRP 認為可能的配對（σ ≥ 0.5，最多 96 組）當成「連結樣式」，用 Transformer 編碼後，"
                "再讓所有配對用只有 cross-attention 的解碼層對照這些樣式修正分數。"
                "B 是 GeoLayoutLM 原版（BROS 文字 ＋ 版面 24 層、ConvNeXt 影像、雙向跨模態；關係頭用幾何預訓練初始化），詞表是 bert-base-uncased，"
                "XFUND-zh val 的 token 有 57.2% 是 [UNK]。D 把 C 與 B 的配對機率平均，段落類型用 C 的預測過濾。損失是 GeoLayoutLM 原文的連結損失。")
    blocks = [("輸入", "OCR 段落 / gold 實體\n文字 ＋ 框（0–1000）", 0.55, NAVY), ("LiLT", "文字流 768 ＋ 版面流 192\nBiACM；視窗 ≤ 512", 2.75, NAVY),
              ("段落表示", "段落內 token 平均\n多視窗再平均", 4.95, NAVY)]
    for h, b, x, c in blocks:
        r = rect(s, x, 1.45, 1.95, 1.05, fill=c, radius=0.08)
        shape_text(r, f"{h}\n{b}", size=10, color=WHITE, bold=False)
    for i, (h, b, c) in enumerate([("A 雙仿射", "LayoutXLM 式 FFN ＋ U（384）", SLATE),
                                    ("C 關係頭（移植）", "CRP 雙線性 → RFE：σ ≥ 0.5 的配對當樣式\nTransformer 編碼 ＋ cross-attention 修正", SEAL)]):
        r = rect(s, 7.2, 1.3 + i * 0.75, 3.0, 0.65, fill=c, radius=0.08)
        shape_text(r, f"{h}：{b}", size=9.5, color=WHITE)
    for x0 in (2.5, 4.7):                                # 輸入 → LiLT → 段落表示
        a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x0 + 0.02), Inches(1.85), Inches(0.21), Inches(0.25))
        a.fill.solid(); a.fill.fore_color.rgb = rgb("A0AEC0"); a.line.fill.background()
    a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(6.92), Inches(1.85), Inches(0.26), Inches(0.25))   # 段落表示 → A / C
    a.fill.solid(); a.fill.fore_color.rgb = rgb("A0AEC0"); a.line.fill.background()
    a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(6.92), Inches(3.05), Inches(0.26), Inches(0.25))   # B → D
    a.fill.solid(); a.fill.fore_color.rgb = rgb("A0AEC0"); a.line.fill.background()
    a = s.shapes.add_shape(MSO_SHAPE.DOWN_ARROW, Inches(8.6), Inches(2.705), Inches(0.2), Inches(0.15))     # C → D
    a.fill.solid(); a.fill.fore_color.rgb = rgb("A0AEC0"); a.line.fill.background()
    r = rect(s, 0.55, 2.75, 6.35, 0.85, fill=BLUE, radius=0.08)
    shape_text(r, "B GeoLayoutLM 原版：BROS 24 層（crel 相對位置）＋ ConvNeXt 影像 ＋ 雙向跨模態；關係頭用幾何預訓練初始化；bert-base-uncased 詞表（[UNK] 57.2%）",
               size=10, color=WHITE)
    r = rect(s, 7.2, 2.85, 3.0, 0.75, fill=GREEN, radius=0.08)
    shape_text(r, "D 集成：p = (p_C ＋ p_B) / 2\n段落類型用 C 的預測過濾", size=10, color=WHITE, bold=True)
    r = rect(s, 10.4, 1.3, 2.4, 2.3, fill=LIGHT, radius=0.08)
    shape_text(r, "rules+X：規則配對先放，模型只補規則沒用到的 key / 值（框重疊 ≥ 0.5 = 用過）\nE4full：固定欄位 ＋ 明細 ＋ 配對", size=9.5, color=INK)
    eq(s, r"\mathcal{L}_{link}=\overline{\mathrm{BCE}}_{\,i\neq j}+\overline{\mathrm{BCE}}_{\,y_{ij}=1}+\overline{\mathrm{Var}_j\left(\sigma(s_{ij})\,|\,y_{ij}=1\right)}",
       0.6, 3.85, fs=19, max_w=7.6)
    eq(s, r"\hat{\imath}(j)=\arg\max_{i\neq j}\,p_{ij}\cdot A_{ij},\quad \mathrm{output\ if}\ p_{\hat{\imath}j}\geq\tau=0.5", 0.6, 4.65, fs=19, max_w=7.6)
    eq(s, r"A_{ij}=\mathbb{1}[\hat{y}_i=\mathrm{question}]\,\mathbb{1}[\hat{y}_j=\mathrm{answer}],\qquad p^{D}_{ij}=\frac{1}{2}\left(p^{C}_{ij}+p^{B}_{ij}\right)",
       0.6, 5.45, fs=19, max_w=7.6)
    text(s, 8.5, 3.85, 4.3, 3.0, bullets([
        "s_ij：key 段 i → value 段 j 的分數；p = σ(s)；y = 1 是 GT 連結",
        "Var 項：同一個 key 的多個 value 機率要一致（GeoLayoutLM 原文）",
        "解碼：一個 value 只有一個 key；A 是「+ser」的段落類型遮罩（模型自己的預測）",
        "訓練（指南 §6.9）：AdamW、lr 2e-5（頭 1e-4）、warmup 10%、bf16、dev 選 checkpoint、種子 20261218"], size=10.5), space=4)

    # ---------------------------------------------------------------- 4 移植驗證
    fu = SM.get("funsd") or {}
    s = S(f"移植驗證：官方權重在 FUNSD test 得到 {fu.get('F1', 0) * 100:.2f}（= 89.23）", "25", tag="原創＋引用", refs=(124, 26),
          notes="GeoLayoutLM 原始碼是 transformers 4 的時代寫的。相容層照指南 §6.6：補 v4 已移除的函式、BrosConfig 的預設屬性、init_weights、"
                "get_extended_attention_mask 等；原始碼一行不改。指南沒有驗證移植在 FUNSD 上的數字（列在限制與下一步第 8 點），"
                "這裡照原版的前處理（block 依標註順序、512 token 截斷）與原版的 linking 評分（max_prob_as_father、兩端都不是 O）跑官方 FUNSD RE 權重，"
                "得到與 checkpoint 檔名完全相同的 F1。方法 B 的 word 切法指南沒寫：用固定權重的 B0 校準（在 D / D′ 算之前決定），依空白切最接近指南。")
    rows = [["檢查", "本機", "指南 / 預期"],
            ["官方 FUNSD RE 權重 → FUNSD test linking F1", f"{fu.get('F1', 0) * 100:.2f}（P {fu.get('P', 0) * 100:.1f} / R {fu.get('R', 0) * 100:.1f}）",
             "89.23（檔名）；指南未驗證"],
            ["權重載入：缺 / 多（預訓練、FUNSD）", "0 / 0、0 / 0", "0 / 0"],
            ["B1 可訓練參數", "126.2 M / 415.5 M", "126.2 M / 415.5 M"],
            ["XFUND-zh val 的 [UNK]（bert-base-uncased）", "57.2%", "57.2%"],
            ["段落 / 連結 / dev 切分（train 4,620、val 1,728、dev 532）", "完全相同", "—"]]
    table(s, rows, 0.55, 1.3, 7.6, col_w=[3.9, 2.0, 1.7], size=10.5, row_h=0.46)
    rows = [["B0 的 word 切法（XFUND 端到端）", "嚴格 F1", "配對", "發票 E4full KV"], ["每個中日韓字一個 word", "24.3", "744", "38.5"],
            ["整段一個 word", "28.7", "998", "37.5"], ["依空白切（採用）", "28.9", "992", "37.4"], ["指南", "28.9", "973", "37.7"]]
    table(s, rows, 0.55, 4.35, 7.6, col_w=[3.4, 1.3, 1.2, 1.7], size=10.5, row_h=0.42, hl_rows=(3,))
    text(s, 8.4, 1.3, 4.4, 5.6, bullets([
        "相容層（指南 §6.6）：補 v4 函式、BrosConfig 預設、init_weights、注意力遮罩；{{原始碼不改}}",
        "{{陷阱 1}}：transformers 5 的 BertTokenizerFast(vocab_file=…) 忽略詞表（全部 [UNK]）→ 改 from_pretrained(資料夾)",
        "{{陷阱 2}}：機率存 float16 → 飽和的機率同分、argmax 換 key（B0 差 0.7）→ 存 float32",
        "B 的 word 切法指南沒寫 → 用{{固定權重的 B0}}校準（D / D′ 算之前決定）"], size=11.5), space=8)

    # ---------------------------------------------------------------- 5 gold 段落
    s = S(f"gold 段落：C 比 A 好、集成 D 再加約 4 點（D {f1(_gs('D(C2)').get('F1'))}，指南 81.9）", "25", tag="原創",
          notes="XFUND-zh val 50 份的標註段落（不經過 OCR），門檻 0.5。no_label = 不給段落類型；pred_label = 用模型自己的類型過濾；"
                "gold_label = LayoutXLM 的標準 RE 設定。區間是文件層級 bootstrap 10,000 次。C2、A2、C3、C1、B0、D 都在指南的 ±2 以內；"
                "A1 與 B1 比指南強很多（A1 是還沒收斂的雙仿射頭、B1 是只微調上 6 層的 GeoLayoutLM；原本的程式不在本機，原因無法查證），"
                "所以 C1 − A1 與 C1 − B1 的差距較小，但方向相同。")
    rows = [["模型（no_label P / R / F1）", "本機", "95% 區間", "指南", "gold_label 本機 / 指南"]]
    for m in ("A1", "A2", "C1", "C2", "C3", "B0", "B1"):
        e = _ge(m)
        g = G_GOLD[m]
        rows.append([m, f"{f1(e.get('P'))} / {f1(e.get('R'))} / {f1(e.get('F1'))}", ci(_gs(m).get("ci")).replace("+", ""),
                     f"{g[0]} / {g[1]} / {g[2]}", f"{f1(_ge(m, 'gold_label').get('F1'))} / {G_GOLD_GL.get(m, '—')}"])
    dd = _gs("D(C2)")
    rows.append(["D(C2)（C 的類型）", f"{f1(dd.get('P'))} / {f1(dd.get('R'))} / {f1(dd.get('F1'))}", ci(dd.get("ci")).replace("+", ""),
                 "86.2 / 78.0 / 81.9", "—"])
    table(s, rows, 0.55, 1.3, 7.9, col_w=[2.2, 1.75, 1.35, 1.45, 1.15], size=10.5, row_h=0.42, hl_rows=(4, 8))
    rows = [["成對（ΔF1 [95% 區間]）", "本機", "指南"]]
    for k in ("C2 - C1", "C2 - A2", "C2 - C3", "D(C2) - C2", "C1 - A1", "C1 - B1", "C1 - B0"):
        p = _gp(k)
        g = G_GOLD_PAIR[k]
        rows.append([k.replace(" - ", " − "), f"{100 * p['dF1']:+.1f} {ci(p['ci'])}" if p else "—", f"{g[0]:+.1f} [{g[1]:+.1f}, {g[2]:+.1f}]"])
    table(s, rows, 8.65, 1.3, 4.15, col_w=[1.35, 1.45, 1.35], size=9.5, row_h=0.42, hl_rows=(1, 2, 4))
    text(s, 8.65, 4.85, 4.15, 2.0, bullets([
        "C2 / A2 / C3 / C1 / B0 / D 都在指南的 ±2 以內",
        "A1、B1 比指南強（原因無法查證）→ C1 − A1、C1 − B1 差距較小，方向相同"], size=10.5), space=4)

    # ---------------------------------------------------------------- 6 端到端 XFUND
    xf_rows = ["rules", "rules+GBDT", "A2+ser@0.5", "C1@0.5", "C2+ser@0.5", "C3+ser@0.5", "B0@0.5", "B1@0.5", D_, Dp_, f"rules+{D_}"]
    s = S(f"端到端 XFUND：基準相同；集成 D 32.5 → {f1(_xf(D_))}%（指南 52.5%）", "25", tag="原創",
          notes="OCR 是凍結的 P22 在 E1 模式（整頁 OCR）重跑的；OCR 文字行用 kv_learned.segments 切成 key 段 ＋ 值段，再給模型。"
                "rules 與 rules+GBDT 的數字（以及 GT 1,672 組、OCR 上限 92.0%）與指南完全相同，表示 OCR 重跑一致。"
                "嚴格：NFKC ＋ 繁體 ＋ 去空白後相同（key 再去冒號）；寬鬆：Phase 22 的比對。區間是文件層級 bootstrap。"
                "規則 ＋ 模型在表單上比模型單獨差：規則的切分先佔走 key / 值，擋掉了比較好的模型配對（指南的觀察也重現）。")
    rows = [["系統", "嚴格 P", "嚴格 R", "嚴格 F1", "寬鬆 F1", "配對", "指南 F1"]]
    for k in xf_rows:
        a = (SM.get("xfund") or {}).get(k) or {}
        rows.append([nm(k), f1(a.get("P")), f1(a.get("R")), f1(a.get("F1")), f1(a.get("lenF1")), f"{a.get('pred', 0):,}", str(G_XF.get(k, "—"))])
    table(s, rows, 0.55, 1.3, 8.1, col_w=[2.6, 0.9, 0.9, 0.95, 0.95, 0.85, 0.95], size=10.5, row_h=0.42, hl_rows=(2, 9))
    rows = [["比較（嚴格 F1）", "本機", "指南"]]
    for a, b in ((D_, "rules+GBDT"), ("C2+ser@0.5", "rules+GBDT"), (D_, "C2+ser@0.5"), ("C2+ser@0.5", "A2+ser@0.5"), (D_, Dp_)):
        r = _e2e("xfund", a, b)
        g = G_XF_PAIR.get(f"{a}|{b}")
        rows.append([f"{short(a)} − {short(b)}", f"{100 * r['dF1']:+.1f} {ci(r['ci'])}" if r else "—",
                     f"{g[0]:+.1f} [{g[1]:+.1f}, {g[2]:+.1f}]" if g else "—"])
    table(s, rows, 8.85, 1.3, 3.95, col_w=[1.45, 1.3, 1.2], size=9.5, row_h=0.48)
    text(s, 8.85, 4.4, 3.95, 2.5, bullets([
        "OCR 重跑（凍結 P22、OpenVINO CPU）：rules 13.2、rules+GBDT 32.5、GT 1,672 組、OCR 上限 92.0% 都與指南相同",
        "表單上{{規則 ＋ 模型 < 模型單獨}}（規則的切分擋掉較好的模型配對）"], size=10.5), space=4)

    # ---------------------------------------------------------------- 7 發票樣本
    inv_rows = [E("GBDT"), E("A2+ser@0.5"), E("C2+ser@0.5"), E("C3+ser@0.5"), E("B0@0.5"), E(D_), E(Dp_)]
    s = S(f"發票樣本：整份輸出 KV 29.0 → {f1(_inv(E(Dp_)))}%（指南 41.1%）", "25", tag="原創",
          notes="E4full = E4 的固定欄位（中文名稱當 key）＋ 明細 ＋ 配對；rules+X = 規則配對先放、模型只補規則沒用到的 key / 值。"
                "19 份、618 個值，一份 5 頁的檢測報告佔 238 個值，所以另外列 macro（每份平均）與不含大型報告。"
                "成對比較是文件層級 bootstrap（KV micro 的差）與較好 / 較差的份數。指南的主要結果 E4full[rules+D′] 41.1% 重現；"
                "D′ 比 D 好這一點在這裡的區間含 0。發票樣本不是沒看過的測試：Phase 30 與這次都看過很多次。")
    rows = [["系統", "V", "KV", "macro", "不含大型", "配對", "精確率", "指南 KV"]]
    for k in inv_rows:
        a = (SM.get("inv") or {}).get(k) or {}
        rows.append([nm(k), f1(a.get("V")), f1(a.get("KV")), f1(a.get("KV_macro")), f1(a.get("KV_nobig")), str(a.get("pairs", "—")),
                     f1(a.get("prec")), str(G_INV.get(k, "—"))])
    table(s, rows, 0.55, 1.3, 8.1, col_w=[2.55, 0.75, 0.75, 0.8, 0.95, 0.75, 0.8, 0.75], size=10.5, row_h=0.45, hl_rows=(1, 7))
    rows = [["比較（KV）", "本機", "較好 / 較差", "指南"]]
    for a, b in ((E(Dp_), E("GBDT")), (E(D_), E("GBDT")), (E("C3+ser@0.5"), E("GBDT")), (E("C2+ser@0.5"), E("GBDT")), (E(Dp_), E(D_))):
        r = _e2e("inv", a, b)
        g = G_INV_PAIR.get(f"{a}|{b}")
        rows.append([f"{short(a)} − {short(b)}",
                     f"{100 * r['dKV']:+.1f} {ci(r['ci'])}" if r else "—", f"{r['better']} / {r['worse']}" if r else "—",
                     f"{g[0]:+.1f} [{g[1]:+.1f}, {g[2]:+.1f}]" if g else "—"])
    table(s, rows, 0.55, 5.05, 8.1, col_w=[2.6, 2.1, 1.2, 2.2], size=10, row_h=0.31)
    text(s, 8.85, 1.3, 3.95, 5.6, bullets([
        "E4full[rules+D′] 與指南相符；**比現行 +12 點、10 份較好 / 0 份較差**",
        "D′ − D：指南 +3.2 [+0.3, +4.9]，這裡區間含 0 → 「多語 C3 對台灣單據幫助最大」沒有重現到可分辨的程度",
        "19 份中 9 份是 Phase 23 的開發資料，而且 Phase 30 與這次都看過很多次 → 不是沒看過的測試"], size=11), space=8)
    vlm_slides(D, S)
    ext_slides(D, S)
    err_slide(D, S)


def vlm_slides(D, S):
    s = S("VLM 對照：Qwen3.5-4B（4-bit 照指南重跑；另跑 bf16）", "25", tag="原創＋引用", refs=(3,),
          notes="VLM 的提示、生成設定（enable_thinking=False、greedy、max_new_tokens 2048、repetition_penalty 1.05）、影像處理（PDF 150 dpi、長邊 ≤ 1800）"
                "照指南 §6.8。4-bit 是指南的設定（NF4、double quant、visual 與 lm_head 保留 bf16），bitsandbytes 0.51 在這台可用。"
                "bf16 是延伸（16 GB 放得下）。VLM 的輸出寬鬆解析（任何 JSON 形狀；截斷時逐組抓）。XFUND 的比較用檔名排序的前 20 份（與指南相同），"
                "bf16 另跑全部 50 份。")
    rows = [["XFUND（嚴格 F1）", "前 20 份 本機", "前 20 份 指南", "50 份 本機"]]
    for k in ("rules+GBDT", "C2+ser@0.5", D_, Dp_, D2_, "VLM4", "VLM16"):
        full = _xf(k, "docs") == 50                     # 4-bit VLM 只跑前 20 份（同指南）→ 50 份那一欄不填
        rows.append([nm(k), f1(_xf(k, first20=True)), str(G_XF20.get(k, "—")), f1(_xf(k)) if full else "—（只跑 20 份）"])
    table(s, rows, 0.55, 1.3, 6.2, col_w=[2.6, 1.2, 1.2, 1.2], size=10.5, row_h=0.42, hl_rows=(6, 7))
    rows = [["發票（E4full KV）", "本機", "指南"]]
    for k in (E("GBDT"), E(D_), E(Dp_), E(D4_), "VLM4", "VLM16"):
        rows.append([nm(k), f1(_inv(k)), str(G_INV.get(k, "—"))])
    table(s, rows, 6.95, 1.3, 5.85, col_w=[3.35, 1.25, 1.25], size=10.5, row_h=0.42, hl_rows=(5, 6))
    rows = [["比較", "本機", "指南"]]
    for kind, a, b in (("xfund20", D_, "VLM4"), ("xfund20", "rules+GBDT", "VLM4"), ("xfund", D_, "VLM16"),
                       ("inv", E(Dp_), "VLM4"), ("inv", E(D_), "VLM4"), ("inv", E(Dp_), "VLM16")):
        r = _e2e(kind, a, b)
        g = (G_XF_PAIR if kind.startswith("xfund") else G_INV_PAIR).get(f"{a}|{b}")
        val = ("—" if not r else (f"{100 * r['dF1']:+.1f} {ci(r['ci'])}" if "dF1" in r else f"{100 * r['dKV']:+.1f} {ci(r['ci'])}（{r['better']} / {r['worse']}）"))
        lab = {"xfund20": "XFUND 前 20 份", "xfund": "XFUND 50 份", "inv": "發票 KV"}[kind]
        rows.append([f"{lab}：{short(a)} − {short(b)}",
                     val, f"{g[0]:+.1f} [{g[1]:+.1f}, {g[2]:+.1f}]" if g else "—"])
    table(s, rows, 0.55, 4.75, 12.25, col_w=[5.4, 3.85, 3.0], size=10, row_h=0.3)


def ext_slides(D, S):
    s = S("延伸（PROTOCOL6，事先寫定）：拿掉 8 GB 顯卡的妥協", "25", tag="原創",
          notes="指南的 8 GB 妥協：訓練裁切（≤ 100 段、≤ 760 token）、B1 只微調上 6 層（影像模組凍結）、VLM 4-bit、VLM 只跑 XFUND 20 份。"
                "PROTOCOL6 在訓練任何變體之前寫好：C2nc（不裁切）、B2（GeoLayoutLM 24 層全部 ＋ 影像模組）、C4（多語、不裁切、24 輪）、VLM bf16；"
                "主要比較 C2nc − C2、B2 − B1（gold_label）、D2 − D（gold 段落與端到端）、E4full[rules+D4] − E4full[rules+D′]、D − VLM。"
                "checkpoint 一律只用 dev 選；區間不含 0 才說有差。")
    rows = [["模型", "gold no_label F1", "gold gold_label F1", "dev 最好", "訓練（秒、峰值 GB）"]]
    tr = SM.get("train") or {}
    for m in ("C2", "C2nc", "C3", "C4", "B1", "B2"):
        t = tr.get(m) or {}
        rows.append([m, f1(_ge(m).get("F1")), f1(_ge(m, "gold_label").get("F1")), f1(t.get("best_dev_no_label_f1")),
                     f"{t.get('sec', 0):,.0f} s、{t.get('peak_mem_gb', '—')}" if t else "—"])
    table(s, rows, 0.55, 1.3, 7.0, col_w=[1.1, 1.5, 1.6, 1.2, 1.6], size=10.5, row_h=0.42, hl_rows=(2, 6))
    rows = [["主要比較（事先寫定）", "Δ [95% 區間]", "判讀"]]

    def judge(c):
        if not c:
            return "—"
        if c[0] > 0:
            return "較好（下界接近 0）" if c[0] < 0.002 else "有差（較好）"
        return "有差（較差）" if c[1] < 0 else "沒有可分辨的差別"
    for lab, p in (("gold：C2nc − C2（no_label）", _gp("C2nc - C2")), ("gold：B2 − B1（gold_label）", _gp("B2+gold - B1+gold")),
                   ("gold：D2 − D（C 的類型）", _gp("D(C2nc,B2) - D(C2)"))):
        rows.append([lab, f"{100 * p['dF1']:+.1f} {ci(p['ci'])}" if p else "—", judge(p.get("ci") if p else None)])
    r = _e2e("xfund", D2_, D_)
    rows.append(["端到端 XFUND：D2 − D（嚴格 F1）", f"{100 * r['dF1']:+.1f} {ci(r['ci'])}" if r else "—", judge(r["ci"] if r else None)])
    r = _e2e("inv", E(D4_), E(Dp_))
    rows.append(["發票：E4full[rules+D4] − [rules+D′]（KV）", f"{100 * r['dKV']:+.1f} {ci(r['ci'])}（{r['better']} / {r['worse']}）" if r else "—",
                 judge(r["ci"] if r else None)])
    for kind, a, b, lab in (("xfund", D_, "VLM16", "XFUND 50 份：D − VLM bf16"), ("inv", E(Dp_), "VLM16", "發票：rules+D′ − VLM bf16")):
        r = _e2e(kind, a, b)
        v = None if not r else (f"{100 * r['dF1']:+.1f} {ci(r['ci'])}" if "dF1" in r else f"{100 * r['dKV']:+.1f} {ci(r['ci'])}（{r['better']} / {r['worse']}）")
        rows.append([lab, v or "—", judge(r["ci"] if r else None)])
    table(s, rows, 0.55, 4.3, 12.25, col_w=[4.6, 4.6, 3.05], size=10.5, row_h=0.34)
    text(s, 7.8, 1.3, 5.0, 2.9, bullets([
        "B2（GeoLayoutLM 全模型微調）{{單獨就超過 C2}}：57% [UNK] 仍然配得最好 → 指南「B 只適合當配對打分器」是 8 GB 部分微調的結果",
        "不裁切（C2nc）小幅變好；集成的增益在 gold 段落大、到 OCR 段落變小（訓練用 gold 實體、推論用 OCR 段落的落差）"], size=11), space=6)


def err_slide(D, S):
    cols = [c for c in (E("GBDT"), E(D_), E(Dp_), E(D4_), "VLM4") if c in (SM.get("inv_err") or {})]
    s = S("錯誤拆解（發票）：「沒有配對」變少，剩下最大的是 key 不對", "25", tag="原創",
          notes="每個 GT 值歸到第一個成立的類別：正確（不要求一對一，所以略高於 KV）→ OCR 沒讀到 → 讀到但沒有配對 → 值配到但 key 不對。"
                "模型把「讀到但沒有配對」大幅壓低；剩下最大的是 key 不對：表格的欄名 → 格子（消費明細、檢測表的數據），以及沒有印出來的語意 key"
                "（例如「車次」「發票類型」）。「OCR 沒讀到」約 17% 是所有讀 OCR 的方法的上限；VLM 不讀 OCR，所以它的這一類只是參考。")
    rows = [["系統", "正確", "值配到但 key 不對", "讀到但沒有配對", "OCR 沒讀到", "指南（正確 / key / 沒配 / OCR）"]]
    for c in cols:
        e = SM["inv_err"][c]
        g = G_ERR.get(c)
        rows.append([nm(c), f1(e["ok"]), f1(e["key_wrong"]), f1(e["not_paired"]), f1(e["ocr_miss"]), " / ".join(str(x) for x in g) if g else "—"])
    table(s, rows, 0.55, 1.3, 12.25, col_w=[3.1, 1.3, 1.9, 1.9, 1.4, 2.65], size=11, row_h=0.46)
    docs = SM.get("inv_docs") or {}
    cats = list(docs)[:19]
    if cats:
        show = [c for c in (E("GBDT"), E(Dp_), "VLM4") if c in cols]   # 逐份圖只放 3 個系統（5 個太擠）
        ser = [(short(c).replace("rules+GBDT", "現行").replace("（Qwen3.5-4B）", ""), [docs[d].get(c, 0) / docs[d]["n"] * 100 for d in cats])
               for c in show if all(c in docs[d] for d in cats)]
        bar_chart(s, 0.55, 4.05, 12.25, 2.9, [d[:10] for d in cats], ser, [SLATE, SEAL, AMBER][:len(ser)],
                  title="逐份 KV（%）", vmin=0, vmax=100, fmt='0', label_size=7, gap=40)


# ------------------------------------------------------------------------- 總結（第 26 節）用
def expect_p30r(D, S):
    s = S("預期 vs 實際（Phase 30R）", "28", tag="原創", notes="Phase 30R 事前的假設（復現的容許範圍來自指南 §13.10；延伸的假設寫在 PROTOCOL6）與實際結果。")
    rows = [["假設（事前）", "實際結果", "成立？"],
            ["計分器只用 P22 校準就能重現指南的現行數字", "rules / rules+GBDT / E4full 的 V、KV、macro 完全相同", "✓"],
            ["Phase 23 在新樣本上比 Phase 22 好", "E4full KV 29.0 → 29.0%（+0 / −0；新 10 份也相同）", "✗"],
            ["依指南重寫的數字落在 §13.10 的容許範圍（9 項）",
             f"6 項符合：C2 {f1(_ge('C2').get('F1'))}（78.0 ± 2）、A2 / C1 / C3、D {f1(_gs('D(C2)').get('F1'))}（81.9 ± 2）、端到端 D {f1(_xf(D_))}（52.5 ± 2）、"
             f"發票 D′ {f1(_inv(E(Dp_)))}（41.1 ± 2）；超出：B1 gold_label {f1(_ge('B1', 'gold_label').get('F1'))}（83.0 ± 2，向上）、"
             f"4-bit VLM XFUND {f1(_xf('VLM4', first20=True))}（51.6 ± 3）、發票 {f1(_inv('VLM4'))}（26.5 ± 3）", "大致"],
            ["GeoLayoutLM 的移植正確", f"FUNSD test {(SM.get('funsd') or {}).get('F1', 0) * 100:.2f}（checkpoint 89.23）", "✓"],
            ["大顯卡拿掉妥協會更好（PROTOCOL6）", "gold 段落 +1.8 ～ +3.2（有差）；端到端 +1.2（下界接近 0）；發票 −0.2（沒有差別）", "部分"],
            ["表單上集成 D ≈ 4B VLM；發票上零 VLM 的 D′ 較好（指南）", _vlm_claim(), "✓"]]
    table(s, rows, 0.55, 1.3, 12.2, col_w=[4.4, 6.2, 1.6], size=10.5, row_h=0.6)


def conclusions_p30r(D, S):
    s = S("結論（Phase 30R）", "28", tag="原創",
          notes="Phase 30 的結論在另一台電腦、依文字重寫的程式上重現；移植以 FUNSD 驗證。大顯卡上 GeoLayoutLM 全模型微調單獨就是最好的單一模型，"
                "但端到端與發票上的增益比 gold 段落小。")
    b = [{"t": "22. Phase 30 可以依指南重現", "size": 15, "bold": True, "color": SEAL, "space": 2},
         {"t": f"gold 段落 C2 {f1(_ge('C2').get('F1'))}、D {f1(_gs('D(C2)').get('F1'))}；XFUND 端到端 D {f1(_xf(D_))}；"
               f"發票整份輸出 rules+D′ {f1(_inv(E(Dp_)))}%（現行 29.0%）——都在指南的容許範圍；基準與 OCR 完全相同。", "size": 12, "space": 7},
         {"t": "23. 關係頭（C）比雙仿射（A）好、集成（D）再加約 4 點：重現", "size": 15, "bold": True, "color": SEAL, "space": 2},
         {"t": "A1、B1 比指南強（原本的程式不在本機），所以「差 30 點」變成「差 13–23 點」，方向不變。", "size": 12, "space": 7},
         {"t": "24. 拿掉 8 GB 的妥協：GeoLayoutLM 全模型微調（B2）單獨就最好", "size": 15, "bold": True, "color": SEAL, "space": 2},
         {"t": f"gold 段落 B2 {f1(_ge('B2').get('F1'))}、C4 {f1(_ge('C4').get('F1'))}（C2 {f1(_ge('C2').get('F1'))}）；"
               "但到 OCR 段落增益變小、到發票消失（剩下的錯是 key 不對與 OCR 沒讀到）→ 下一步是用 OCR 段落訓練、表格與語意欄位。",
          "size": 12, "space": 7},
         {"t": "25. 4B VLM：表單上與集成沒有可分辨的差別；發票上零 VLM 的 rules ＋ D′ 明顯較好", "size": 15, "bold": True, "color": SEAL, "space": 2},
         {"t": _vlm_claim(), "size": 12, "space": 7}]
    text(s, 0.55, 1.3, 12.2, 5.6, b, line=1.05)


def limits_p30r(D, S):
    s = S("限制（Phase 30R）", "28", tag="原創", notes="Phase 30R 的限制。")
    for i, (title, items) in enumerate([
            ("資料", ["發票樣本 19 份已被 Phase 30 與這次看過很多次（不是沒看過的測試）", "一份報告佔 38% 的值", "XFUND 是簡體表單，不是台灣單據",
                     "微調資料 XFUND 是 CC BY-NC-SA 4.0 → 權重只能非商用"]),
            ("方法", ["原本的 re30 / geo30 不在本機：A1、B1 的偏差原因無法查證", "B 的 word 切法、rules+X 的補法是指南沒寫的細節（B0 校準、照 kv_learned）",
                     "訓練用 gold 實體、推論用 OCR 段落", "VLM 只比 4B；更大的模型沒有測"]),
            ("統計", ["GPU bf16 的非決定性約 ±1–2 F1；每個變體只訓練一次", "XFUND 前 20 份的 VLM 比較區間很寬（±10 點）",
                     f"4-bit VLM 與指南差 {_d(_xf20d('VLM4'))}（XFUND 20 份）/ {_d(_invd('VLM4'))}（發票）：量化 kernel、硬體",
                     "延伸的變體很多，只有 PROTOCOL6 的主要比較是事先寫定的"])]):
        x = 0.55 + i * 4.12
        rect(s, x, 1.4, 3.92, 5.4, fill=LIGHT, radius=0.05)
        text(s, x + 0.2, 1.5, 3.6, 0.5, title, size=17, bold=True, color=NAVY)
        text(s, x + 0.2, 2.1, 3.6, 4.6, bullets(items, size=12), space=8)


def next_steps(D, S):
    s = S("下一步", "28", tag="原創",
          notes="Phase 30R 之後的下一步（依證據排序）：模型在 gold 段落很強、到 OCR 段落變弱 → 用 OCR 段落訓練；剩下最大的錯是 key 不對（表格、語意 key）；"
                "要脫離 XFUND 的非商用授權與「看過很多次」的問題，需要台灣單據的標註與一批新的、事先登記的測試集。整合進管線等使用者決定。")
    table(s, [["#", "工作", "目的 / 證據", "狀態"],
              ["1", "用 OCR 段落訓練（XFUND train 的 OCR 行對齊到 GT 實體）", "gold 段落 vs 端到端的落差（B2：gold 81 → 端到端 46–48）", "下一步"],
              ["2", "表格的欄名 → 格子；語意欄位對照（沒有印出來的 key）", "錯誤拆解中最大的一類是 key 不對", "下一步"],
              ["3", "台灣單據的 key → value 標註（GT 值對回 OCR 框）＋ 一批新的、事先登記的測試集", "發票樣本已看過很多次；XFUND 非商用", "等使用者"],
              ["4", "整合：webapp/kv_lilt.py（表單只用模型；發票 / 收據用規則 ＋ 模型補）", "發票 E4full KV 29.0 → 約 41%（開發中的樣本）", "等使用者決定"],
              ["5", "更大的 VLM 當上限（9B 以上、雲端）", "4B VLM 在發票上不如零 VLM 的 D′", "下一步"]],
          0.55, 1.3, 12.2, col_w=[0.55, 6.1, 4.55, 1.0], size=10.5, row_h=0.7, align=["c", "l", "l", "c"], hl_rows=(1, 2))
