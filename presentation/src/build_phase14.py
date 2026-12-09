"""第 16 節：Phase 14（2026-11-28）—— E6 加速、核銷固定欄位、國內外實測、電子發票 QR Code。
由 build_deck.py 的 main() 呼叫；數字讀 phase14_results 的檔案（bench_*.json、score_*.json、schema_*.json、foreign_schema_E4.json）。"""
import json
import sys
from pathlib import Path

from deck_lib import *          # noqa: F401,F403

PROJ = ROOT.parent
P14 = PROJ / "phase14_results"


def pc(x, nd=1):
    return f"{x * 100:.{nd}f}%"


def _j(name):
    p = P14 / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _n03_text():
    """n03 的固定欄位文字（用目前的 schema.py 重算；失敗時用存下的）。"""
    try:
        sys.path.insert(0, str(PROJ / "webapp"))
        from schema import extract_schema
        res = json.loads((P14 / "ntnu_e6_gpu" / "n03.json").read_text(encoding="utf-8"))[0]
        return extract_schema(res, "E4")["text"]
    except Exception as e:                                   # noqa: BLE001
        return f"（無法重算：{e}）"


def part_p14(D, S):
    D.section("16", "Phase 14：E6 加速與核銷固定欄位", "使用者要求（2026-11-28）：E6 每頁 30–45 秒；只輸出核銷欄位；零 VLM 仍是主目標；國內外實測",
              ["時間花在哪裡：CPU 版 PaddleOCR 與 kernel 啟動開銷", "架構：GPU 版 PaddleOCR 與 OCRia-1 分開兩個程序",
               "E6 的準確率從哪裡來 → 只讀整頁", "核銷固定欄位：定義、輸出、國內外評測", "電子發票 QR Code、其他實驗"])

    # ---------------------------------------------------------------- 1 瓶頸
    s = S("瓶頸：PaddleOCR 在 CPU、VLM 解碼受 kernel 啟動限制", "16", tag="原創＋引用", refs=(14, 91, 92, 94),
          notes="E6 舊版平均每頁約 178 秒（E1–E5 平均 73 s ＋ E6 平均 105 s）。逐段量測：PaddlePaddle 裝的是 CPU 版（cuda False），而且 oneDNN 對 PP-OCRv6 會報錯"
                "（ConvertPirAttribute2RuntimeAttribute not support，所以之前關掉），n01 整頁 OCR 31.6 s、每張裁切 rec 約 0.3 s × 數百張。"
                "OCRia-1 的解碼約 10–14 token/s：4B 模型 bf16 約 8.6 GB，RTX 5060 Ti 頻寬 448 GB/s，讀一次權重約 19 ms，"
                "實測每個 token 約 100 ms → 受 kernel 啟動開銷限制（每個 token 上千個小 kernel，Windows WDDM 的啟動開銷大），不是算力或頻寬。"
                "另外 transformers 沒有 flash-linear-attention 時，Qwen3.5 的 Gated DeltaNet 層（佔 75%）走 PyTorch 參考實作。")
    table(s, [["項目（本機 RTX 5060 Ti）", "之前", "之後", "做法"],
              ["整頁 OCR（n01）", "31.6 s", "0.45 s", "paddlepaddle-gpu 3.3.1（cu129；官方 Windows wheel 支援 sm_120）"],
              ["每張裁切 rec", "270–320 ms", "18–20 ms", "同上（輸出：整頁 124/125、rec 124/125 相同）"],
              ["零 VLM 管線（每頁）", "57–182 s", "1.2–4.5 s", "同上；師大 182 欄逐欄比對退步 0"],
              ["OCRia-1 解碼", "8.6–13.8 tok/s", "24.8 tok/s", "flash-linear-attention ＋ 靜態 KV cache 編譯（CUDA Graphs）"],
              ["E6（每頁）", "平均約 178 s", "12.9–38.7 s", "上述 ＋ 只讀整頁、不逐欄重讀 ＋ VLM 常駐另一程序"]],
          0.55, 1.3, 12.2, col_w=[2.6, 1.6, 1.5, 6.5], size=11.5, row_h=0.46, align=["l", "c", "c", "l"])
    eq(s, r"t_{\mathrm{step}} \approx \max\!\left(\frac{\mathrm{weights}}{\mathrm{bandwidth}},\; N_{\mathrm{kernel}}\cdot t_{\mathrm{launch}}\right)"
          r",\qquad \frac{8.6\,\mathrm{GB}}{448\,\mathrm{GB/s}} \approx 19\,\mathrm{ms} \ll 100\,\mathrm{ms}\ (\mathrm{measured})", 0.6, 4.25, fs=15, max_w=12.0)
    text(s, 0.55, 5.0, 12.2, 1.9, bullets([
        "解碼一步的時間 = 讀一次權重（頻寬）與啟動上千個小 kernel（Windows WDDM 開銷大）兩者取大；實測 ≫ 19 ms → {{受 kernel 啟動限制}}",
        "CUDA Graphs：把一步的上千個 kernel 錄成一張圖重播；需要固定形狀 → 靜態 KV cache（長度固定 8,448，每個程序只編譯一次，啟動時 warmup）",
        "CPU 的 oneDNN 在 paddle 3.3.1 ＋ PP-OCRv6 會報錯（之前關閉的原因）→ CPU 路線沒有捷徑，GPU 版是最大的一步",
    ], size=12), space=5)

    # ---------------------------------------------------------------- 2 架構
    s = S("架構：PaddleOCR（GPU）與 OCRia-1 分在兩個程序", "16", tag="原創", refs=(91, 92, 93),
          notes="paddlepaddle-gpu（CUDA 12.9 / cuDNN 9.9）與 torch 2.14（cu130）各帶一份 cudnn*64_9.dll，檔名相同、版本不同；"
                "同一個程序裡誰先載入，另一個就 WinError 127（找不到指定的程序）。torch 是 modelscope 的 logger 載入的（用 find_spec('torch') 判斷），"
                "所以 GPU 環境（py312gpu）不安裝 torch，零 VLM 管線完整跑在 GPU；OCRia-1 放在原本的 torch 環境（py312），以 HTTP（127.0.0.1:8001）提供"
                "「整頁轉錄 / 裁切重讀」兩個介面；融合邏輯仍在網頁伺服器的 runner.fuse_page（同一份程式）。決策模型（E5）在 GPU 模式不啟用："
                "加了知識層之後 E5K 95.1% < E4K 95.6%。PaddleX 要求在它初始化前 paddle 沒被 import，所以健康檢查改用 nvidia-smi。")
    for x, title, lines, fill in ((0.55, "網頁伺服器（py312gpu，沒有 torch）", ["app.py ＋ runner：E1 → 版面 → E1b–E3 → E4 → 知識層 → 固定欄位",
                                    "PaddleOCR GPU（det ＋ rec，約 1–2 GB）", "電子發票 QR Code 解碼", "零 VLM：每頁 1.2–4.5 s"], LIGHT),
                                  (6.85, "OCRia-1 worker（py312，torch cu130）", ["vlm_worker.py：/read_page、/read_crops、/health",
                                    "flash-linear-attention ＋ triton-windows", "靜態 KV cache ＋ 編譯（啟動時 warmup）", "約 10 GB；常駐、自動啟動"], LIGHT)):
        rect(s, x, 1.35, 5.9, 2.75, fill=fill, radius=0.05)
        text(s, x + 0.2, 1.45, 5.5, 0.45, title, size=15, bold=True, color=NAVY)
        text(s, x + 0.2, 1.95, 5.5, 2.1, bullets(lines, size=12.5), space=5)
    text(s, 6.25, 2.35, 0.7, 0.6, "⇄", size=28, color=SEAL, align="c")
    text(s, 5.9, 2.95, 1.4, 0.5, "HTTP 8001", size=10.5, color=MUTED, align="c")
    text(s, 0.55, 4.3, 12.2, 2.6, bullets([
        "{{cuDNN DLL 衝突}}：paddle（CUDA 12.9 / cuDNN 9.9）與 torch（cu130）的 cudnn*64_9.dll 同名 → 同一程序誰先載入另一個就 WinError 127",
        "torch 是 modelscope 載入的（find_spec('torch')）→ GPU 環境不裝 torch；VLM 另開程序，融合仍在 runner.fuse_page（同一份程式）",
        "start.bat 自動選模式：有 GPU 環境 → GPU 模式（VLM worker 背景預載）；-Cpu → 舊的單一程序（可用 E5）；stop.bat 一起關 worker",
        "驗證：師大 10 張 E4K（GPU）95.6%，與 CPU 逐欄退步 0、進步 0；回歸 po_047 / po_131 / po_105 / 3INVOICE 相同；網頁 API 實測零 VLM 1.5–4.5 s / 頁",
    ], size=12), space=6)

    # ---------------------------------------------------------------- 3 E6 消融
    sims = {}
    for k in ("base", "noref", "nogap", "noref_nogap", "page_only"):
        d = _j(f"sim_e6/score_{k}.json")
        if d:
            sims[k] = d["summary"]["certain"]
    s = S("E6 的準確率從哪裡來（離線模擬）", "16", tag="原創", refs=(58, 75),
          notes="用 Phase 11 存下的 OCRia-1 讀值（整頁轉錄 ＋ 349 次裁切重讀）離線重做融合，逐一拿掉各個成分。結果：整頁轉錄當第三讀者（page_ref）"
                "拿掉也是 98.4%；不做補抓（整頁轉錄裡有、欄位裡沒有的段落）掉到 96.2%；兩個都拿掉 = E4K 的 95.6%；"
                "只用整頁轉錄、完全不做裁切重讀仍是 98.4%（退步 0，還多對 1 個不確定欄位）。"
                "→ 加了知識層之後，E6 的增益幾乎全來自「整頁轉錄補抓 PaddleOCR 沒偵測到的手寫」，逐欄裁切重讀沒有貢獻卻占大部分時間。"
                "新版 E6 預設只讀整頁（E6_CROPS=none；weak = 只重讀沒把握的欄位、all = 舊版）。")
    rows = [["變體", "整頁轉錄當第三讀者", "補抓（框外 / 漏偵測）", "裁切重讀", "exact（182 欄）"]]
    for k, name, a, b, c in (("base", "現行 E6 ＋ 知識層", "✓", "✓", "349 次"), ("noref", "不當第三讀者", "—", "✓", "359 次"),
                             ("nogap", "不補抓", "✓", "—", "349 次"), ("noref_nogap", "都不用（= E4K）", "—", "—", "359 次"),
                             ("page_only", "只讀整頁（新版預設）", "✓", "✓", "0 次")):
        v = sims.get(k, {}).get("exact")
        rows.append([name, a, b, c, pc(v) if v is not None else "—"])
    table(s, rows, 0.55, 1.3, 12.2, col_w=[3.6, 2.4, 2.4, 1.6, 2.2], size=12, row_h=0.48, align=["l", "c", "c", "c", "c"])
    text(s, 0.55, 4.35, 12.2, 2.5, bullets([
        "E6 的增益 = {{整頁轉錄補抓 PaddleOCR 沒偵測到的手寫}}（98.4% → 96.2%）；逐欄裁切重讀 349 次的貢獻 0",
        "→ 新版 E6 只讀整頁（E6_CROPS=none）：師大 10 張實跑 98.4%（與舊版逐欄比對退步 0、進步 1）",
        "注意：離線模擬用的是舊 kernel 的讀值；新 kernel（FLA、編譯）的轉錄略有不同，所以另外實跑確認",
    ], size=12.5), space=6)

    # ---------------------------------------------------------------- 4 E6 結果
    t6 = _j("ntnu_e6_gpu/_times.json") or {}
    s6 = (_j("score_ntnu_e6_gpu.json") or {}).get("summary", {}).get("certain", {})
    s = S(f"E6 新版：每頁 13–39 秒（舊版約 178 秒），{pc(s6.get('exact', 0))} 不變", "16", tag="原創",
          notes="師大 10 張，GPU 模式、E6 只讀整頁。E1–E4 欄是零 VLM 管線（含知識層與固定欄位）的時間，n01 含第一次初始化；E6 欄是 OCRia-1 整頁轉錄 ＋ 補抓。"
                "OCRia-1 worker 先啟動並完成編譯（約 160 秒，只在啟動時一次；之後重啟有快取約 40 秒）。網頁 API 端到端實測：n03 30.2 s、n09 35.7 s、n06 13.1 s。"
                "GPU 記憶體：兩個程序合計約 13.5 GB（16 GB 卡）。")
    rows = [["頁", "E1–E4（零 VLM）", "E6 整頁轉錄", "合計"]]
    for k in sorted(t6):
        a, b = t6[k].get("E1-E5"), t6[k].get("E6")
        rows.append([k, f"{a:.1f} s" if a else "—", f"{b:.1f} s" if b else "—", f"{(a or 0) + (b or 0):.1f} s"])
    table(s, rows, 0.55, 1.3, 6.2, col_w=[0.9, 1.9, 1.8, 1.6], size=11, row_h=0.4, align=["c", "c", "c", "c"])
    rect(s, 7.05, 1.35, 5.7, 4.3, fill=LIGHT, radius=0.05)
    text(s, 7.25, 1.45, 5.3, 4.1, [
        {"t": "準確率（師大 182 個確定欄位）", "size": 14, "bold": True, "color": NAVY, "space": 2},
        {"t": f"E6：exact {pc(s6.get('exact', 0))}、cover {pc(s6.get('cover', 0))}、char {pc(s6.get('char', 0))}", "size": 12.5, "space": 2},
        {"t": "與舊版 E6 ＋ 知識層逐欄比對：退步 0、進步 1", "size": 12.5, "space": 8},
        {"t": "網頁 API 端到端（上傳 → 結果）", "size": 14, "bold": True, "color": NAVY, "space": 2},
        {"t": "n03 30.2 s、n09 35.7 s、n06 13.1 s（E6）", "size": 12.5, "space": 2},
        {"t": "零 VLM：n04 1.5 s、n09 3.8 s、n03 4.5 s", "size": 12.5, "space": 8},
        {"t": "回歸（E6）", "size": 14, "bold": True, "color": NAVY, "space": 2},
        {"t": "po_047 100%、po_131 93.33%、po_105 96.15%、3INVOICE 10/10（與之前相同）", "size": 12.5},
    ])
    text(s, 0.55, 5.85, 12.2, 1.0, bullets(["目標 30–45 秒 / 頁：達成（最慢的 n09 38.7 s；VLM 只在勾選 E6 時用，零 VLM 是預設）"], size=12.5))

    # ---------------------------------------------------------------- 5 固定欄位定義
    s = S("核銷固定欄位：每種單據只輸出這些欄位（webapp/schema.py）", "16", tag="原創＋引用", refs=(74, 73, 89),
          notes="依據：統一發票使用辦法第 9 條（交易日期、品名、數量、單價、金額、銷售額、課稅別、稅額及總計；三聯式 / 電子計算機發票須載明買受人名稱與統一編號）、"
                "發票字軌號碼、營業人統一發票專用章（賣方名稱、統編、地址）；收據與採購單依核銷 / 三方比對（PO ↔ 收貨 ↔ 發票）實務。"
                "只從讀到的內容「挑選與檢查」，不產生新字：依標籤（同列左邊 / 正上方）、欄位角色、位置、樣式、算術三元組、查表打分，取最高分。"
                "唯一的補全：讀到本公司名稱的開頭（手寫只讀到「國立」）→ 依本公司名稱補全並標「請確認」。")
    table(s, [["文件類型", "固定欄位", "必要（缺了列入待確認）"],
              ["統一發票（三聯式 / 二聯式 / 收銀機 / 電子計算機 / 電子發票證明聯）",
               "發票號碼、隨機碼、開立日期、期別、賣方名稱 / 統編 / 地址 / 電話、買受人名稱 / 統編、品項、銷售額、營業稅、總計、中文大寫、課稅別、聯別",
               "發票號碼、日期、賣方統編、總計"],
              ["收據（免用統一發票收據、證明單）", "單據號碼、日期、賣方名稱 / 統編 / 地址 / 電話、買受人、品項、總計、中文大寫", "日期、賣方、總計"],
              ["採購單", "採購單號、日期、交貨日期、供應商 / 統編、買方 / 統編、品項、小計、稅、總計、幣別", "單號、日期、供應商、總計"],
              ["國外發票 / 收據", "單號、日期、到期日 / 時間、店名、地址、電話、稅號、品項、小計、稅、總計、幣別", "日期、店名、總計"]],
          0.55, 1.3, 12.2, col_w=[3.3, 6.5, 2.4], size=11, row_h=0.62, align=["l", "l", "l"])
    text(s, 0.55, 4.55, 12.2, 2.35, bullets([
        "審核檢查（✓ / ✗）：發票號碼格式、統編檢查碼、賣方在財政部登記、買受人是本公司、銷售額 ＋ 稅額 ＝ 總計、稅額 ＝ 5%、中文大寫 ＝ 總計、Σ 品項、數量 × 單價、日期在期別內",
        "金額角色：算術三元組 c = a + b、b = round(5% × a)（台灣應稅）＋ 標籤分數；國外 b / a ∈ [1%, 30%]；付款列（收錢、找零、CASH、CHANGE）不當金額",
        "統編角色：本公司統編 = 買方；有本公司統編時其他統編不是買方；二聯式 / 收銀機 / 收據只印賣方統編；章裡 / 營業人旁 = 賣方",
        "網頁：右側最上面是「核銷固定欄位」（✓ / ✗、待確認、一鍵複製「欄位: 值」文字），全部欄位收在下面（除錯用）",
    ], size=11.5), space=4)

    # ---------------------------------------------------------------- 6 輸出範例
    s = S("固定欄位的輸出（n03，零 VLM，網頁「複製文字」的內容）", "16", tag="原創",
          notes="n03（手寫三聯式統一發票）。每一行後面的 ✓ 是審核檢查通過：發票號碼格式、賣方 / 買方統編檢查碼與財政部登記、本公司、"
                "銷售額 ＋ 稅額 ＝ 總計、5%、中文大寫 ＝ 總計。開立日期是手寫、讀不到 → 列入「待確認」。品項的金額 9,000 是從同一列補上的（數量 × 單價）。")
    txt = _n03_text()
    rect(s, 0.55, 1.3, 6.6, 5.6, fill=LIGHT, radius=0.03)
    text(s, 0.75, 1.4, 6.3, 5.4, [{"t": ln, "size": 11.5, "space": 0} for ln in txt.splitlines()[:22]])
    text(s, 7.45, 1.4, 5.3, 5.4, bullets([
        "使用者要的格式：「欄位: 值」，金額加「元」",
        "✓ = 審核檢查通過；✗ = 不符（例如 QR 與 OCR 不一致）",
        "賣方名稱：頁面讀到的與財政部登記一致；買受人：本公司統編 → 名稱",
        "賣方地址：候選中與登記地址最一致的讀值（不是生成）",
        "缺手寫日期 →「待確認」（零 VLM 讀不到；E6 的整頁轉錄可以補）",
        "注意：使用者範例的「AB12345678」是{{發票號碼}}的格式；統一編號是 8 碼數字",
    ], size=12), space=8)

    # ---------------------------------------------------------------- 7 評測
    ne4, ne6 = _j("schema_ntnu_E4.json"), _j("schema_ntnu_E6.json")
    fr = _j("foreign_schema_E4.json") or {}
    s = S("固定欄位評測：值對且放對欄位（國內、國外）", "16", tag="原創", refs=(83, 84, 85, 81),
          notes="國內：師大 10 張的 GT 鍵（title、date、buyer、seller_tax_id…）對應到固定欄位，量「值對、而且放在對的欄位」——比 182 欄的「找得到」嚴格。"
                "第一版 60.5%，修正規則後零 VLM 84.4%、E6 86.9%；剩下的錯是手寫（日期 4、品名 5）與 OCR 個別字。"
                "國外：各取 50 張（SROIE 有圖的 42 張；FATURA 取策略二 10 個沒看過的版型 × 5），用資料集的欄位標註當 GT。"
                "exact = 正規化後相同；soft = 名稱 / 地址的相似度 ≥ 0.8（地址標註常斷行、標點不同）；頁面上讀得到 = GT 值出現在任何讀值（分辨讀錯與放錯欄位）。"
                "國外的差距主要在欄位角色（讀得到 95.6–100%）。FATURA 是合成資料，金額不一定滿足 小計 ＋ 稅 ＝ 總計；WildReceipt 的地址標註常只有一部分。")
    def tot(d):
        t = (d or {}).get("total", {}); n = sum(t.values()) if t else 0
        return f"{t.get('ok', 0) / n:.1%}" if n else "—"
    table(s, [["國內（師大 10 張）", "值對且放對欄位"], ["零 VLM（E4 ＋ 知識層 ＋ 固定欄位）", tot(ne4)], ["E6（加 OCRia-1 整頁）", tot(ne6)],
              ["第一版（修正規則前）", "60.5%"]],
          0.55, 1.3, 4.6, col_w=[3.2, 1.4], size=11.5, row_h=0.45, align=["l", "c"])
    rows = [["國外資料集", "張", "exact", "soft", "讀得到"]]
    for k, name in (("SROIE", "SROIE"), ("CORD", "CORD"), ("WildReceipt", "WildReceipt"), ("FATURA", "FATURA（未見版型）")):
        t = (fr.get(k) or {}).get("total")
        if t:
            n = t["n"]
            rows.append([name, str(sum((fr[k].get("categories") or {}).values())), f"{t['exact'] / n:.1%}", f"{t['soft'] / n:.1%}", f"{t['anywhere'] / n:.1%}"])
    table(s, rows, 5.45, 1.3, 7.3, col_w=[2.5, 0.7, 1.35, 1.35, 1.4], size=11.5, row_h=0.45, align=["l", "c", "c", "c", "c"])
    text(s, 0.55, 3.75, 12.2, 3.1, bullets([
        "國內的修正：同列合併字軌（UK ＋ 28307695）、期別、統編角色（本公司 = 買方）、窄長紙卷 = 收銀機、證明單 ≠ 統一發票、付款列、名稱片段合併、無表格品項（數量 × 單價 = 金額）",
        "國外的修正：日 / 月 / 年（含「25/12/2018813.39」）、美國 月 / 日 / 年、標籤只給同列最右邊的金額、負數、「GST(7%)」、「.70」、英文地址區塊、店名、美國電話",
        "SROIE 店名 98%、日期 98%、地址 93%（soft）；CORD 總計 94%；國外差距在{{欄位角色}}（讀得到 95.6–100%）→ 下一步：用這些標註訓練非生成式 KIE 或擴充規則",
    ], size=11.5), space=5)

    # ---------------------------------------------------------------- 8 QR
    s = S("電子發票 QR Code：不需要辨識的真值（財政部規格 1.9 版）", "16", tag="原創＋引用", refs=(89,),
          notes="現在公司收到的發票大多是電子發票證明聯。左方 QR Code 前 77 碼是固定長度欄位，解碼就得到字軌號碼、日期、隨機碼、銷售額、總計額、"
                "買 / 賣方統編，不經 OCR、沒有辨識錯誤；品目在冒號之後（編碼參數 0 Big5 / 1 UTF-8 / 2 Base64）。加密驗證資訊需要賣方的 AES 金鑰，只讀出不驗證。"
                "規格書範例：AB11223344、102/05/23、隨機碼 9999、銷售額 00000144（16 進位 = 324）、總計 00000154（= 340）→ 稅 16。"
                "合成的電子發票證明聯（PIL 中文字 ＋ OpenCV 產生的兩個 QR Code）跑網頁同一條管線：QR 解碼 0.08 s，所有欄位與兩個品目正確；"
                "交叉檢查抓到 OCR 把期別「115年11-12月」當成日期 2026-11-12（已修正期別樣式）。")
    table(s, [["左方 QR（前 77 碼）", "長度", "說明"], ["發票字軌號碼", "10", "例 AB11223344"], ["開立日期", "7", "民國 yyyMMdd（102/05/23）"],
              ["隨機碼", "4", "例 9999"], ["銷售額", "8", "16 進位；不能分離稅額時 00000000"], ["總計額", "8", "16 進位（0x154 = 340）"],
              ["買方統編", "8", "一般消費者 00000000"], ["賣方統編", "8", "例 01234567"], ["加密驗證資訊", "24", "AES ＋ Base64（需賣方金鑰）"],
              ["之後（:分隔）", "—", "自行使用區、品目筆數、編碼參數、品名:數量:單價…；右方 QR 以 ** 開頭"]],
          0.55, 1.3, 6.4, col_w=[1.9, 0.7, 3.8], size=10.5, row_h=0.42, align=["l", "c", "l"])
    text(s, 7.25, 1.3, 5.5, 5.6, bullets([
        "解碼：OpenCV QRCodeDetector（原圖 / 放大 / 二值化）；每頁約 0.08 s",
        "解得到 → 固定欄位用 QR 的值（信心 0.99）；OCR 讀值只做交叉檢查，不一致列入「待確認」",
        "規格書範例解析正確：銷售額 0x144 = 324、總計 0x154 = 340 → 稅額 16",
        "合成電子發票證明聯實測：發票號碼、日期、隨機碼、統編、金額、2 個品目全部正確",
        "交叉檢查抓到 OCR 的錯：期別「115年11-12月」被當成日期 → 已修正",
        "限制：只做了合成資料測試；師大 10 張是 2011 年的單據，沒有 QR Code",
    ], size=12.5), space=8)

    # ---------------------------------------------------------------- 9 其他實驗
    sw = {}
    for k in ("box050", "box040_th020", "unclip20", "side2400"):
        d = _j(f"sweep/score_{k}.json")
        if d:
            sw[k] = d["summary"]["certain"]
    base = (_j("score_ntnu_e4k_gpu.json") or {}).get("summary", {}).get("certain", {})
    s = S("其他實驗：偵測參數、CPU oneDNN（零 VLM 的準確度）", "16", tag="原創", refs=(14,),
          notes="偵測參數掃描（GPU，每組師大 10 張約 1 分鐘）：預設 box_thresh 0.6、thresh 0.3、unclip 1.5。降低 box_thresh 到 0.5 → cover 96.7% → 98.4%"
                "（多抓到一些手寫框），但 exact 少 1 個；再降到 0.4 ＋ thresh 0.2 → 雜訊框太多，exact 86.8%；unclip 2.0 → 框太大，91.8%；"
                "長邊限制 2400 → 這些頁面本來就小於 2400，結果相同。→ 維持預設。CPU 的 oneDNN 在 paddle 3.3.1 ＋ PP-OCRv6 報錯，無法用來加速 CPU。")
    rows = [["設定", "exact", "cover", "char", "說明"], ["預設（0.6 / 0.3 / 1.5）", pc(base.get("exact", 0)), pc(base.get("cover", 0)), pc(base.get("char", 0)), "採用"]]
    for k, name, note in (("box050", "box_thresh 0.5", "多抓手寫框，但 exact −1"), ("box040_th020", "box 0.4 ＋ thresh 0.2", "雜訊框太多"),
                          ("unclip20", "unclip 2.0", "框太大"), ("side2400", "長邊 2400", "頁面本來就 < 2400")):
        v = sw.get(k)
        if v:
            rows.append([name, pc(v["exact"]), pc(v["cover"]), pc(v["char"]), note])
    table(s, rows, 0.55, 1.3, 12.2, col_w=[3.2, 1.4, 1.4, 1.4, 4.8], size=11.5, row_h=0.45, align=["l", "c", "c", "c", "l"])
    text(s, 0.55, 4.3, 12.2, 2.6, bullets([
        "偵測參數：預設最好；放寬門檻能多抓手寫（cover +1.7 pp），但雜訊框讓 exact 下降 → 剩下的錯要靠{{手寫辨識}}，不是偵測門檻",
        "CPU oneDNN：paddle 3.3.1 ＋ PP-OCRv6 報錯（ConvertPirAttribute2RuntimeAttribute）→ 沒有 GPU 時仍是每頁 1–3 分鐘",
        "決策模型（E5）：知識層之後沒有加分（95.1% < 95.6%）→ GPU 模式不啟用，省 9 GB GPU 記憶體",
        "下一步（零 VLM）：台灣手寫單據的標註資料 → 微調 PP-OCRv6 rec（仍是 CTC）；國外欄位角色 → 用 SROIE / CORD / WildReceipt / FATURA 的標註",
    ], size=12), space=6)
