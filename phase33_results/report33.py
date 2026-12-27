"""Phase 33 書面報告（Word）：python report33.py [--out <docx>]
數字全部從結果檔讀（p33/ = 實驗檔案，原本在 D:/p33）：p33/V/final_V1.json（第一輪）、p33/v2/final_V2.json（第二輪，主系統）、final_V2_S2.json（第二輪，語言模型文字層的對照）、p33/dev33.json（開發資料每一步）、
curves/*.png（訓練曲線）、figs/*（過程中的圖；說明、來源與授權在 figs/index.csv）。還沒有的檔案 → 寫「待跑」。輸出不進 git。"""
import argparse
import csv
import json
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
P33, WAIT, FONT = HERE / "p33", "（待跑）", "Microsoft JhengHei"
NAVY, GREY, RED = RGBColor(0x1F, 0x2A, 0x44), RGBColor(0x66, 0x66, 0x66), RGBColor(0xB9, 0x1C, 0x1C)
STR = {"s1": "電子發票", "s2": "統一發票", "s3": "收據", "s4": "車票、票券", "i1": "國外收據", "i2": "國外票證", "i3": "國外帳單", "i4": "國外表單"}


def J(p):
    p = Path(p); return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


DEC, NOTE, REVIEW = J(P33 / "dec3.json"), J(P33 / "notes33.json"), J(P33 / "rev/review.json"); USE = lambda k: bool((DEC.get(k) or {}).get("用"))      # 照固定規則自動做的決定（只看第一輪照片）：fix（標籤修好後重練）、teach（主系統有沒有用到語言模型標的弱標籤）、lilt、o1（第三讀者微調）、nolm（訓練也沒有語言模型的版本）
M33 = J(P33 / "main33.json"); MAIN = [x for x in (M33.get("主系統") or "").split(",") if x]; MN = {"E210": "EuroBERT 第一階段", "E210n": "EuroBERT 第二階段（標籤修好）", "E210d": "EuroBERT 第三階段（再加弱標籤）", "L2": "LiLT（標籤修好，一次練完）"}
CNT = lambda f: f"{sum(1 for _ in open(P33 / f, encoding='utf-8')):,}" if (P33 / f).exists() else "—"
K1 = lambda V: {k.replace("／v2s", "／s").replace("／v2j", "／i"): v for k, v in V.items()}                               # 第二輪的類別代號（v2s1、v2j1…）→ 和第一輪相同的 s1、i1…  # noqa: E731
V1, V2, S2, N2 = J(P33 / "V/final_V1.json").get("結果") or {}, *(K1(J(P33 / f"v2/final_V2{x}.json").get("結果") or {}) for x in ("", "_S2", "_E210n"))
V3, C3, READ, M35 = J(P33 / "V3/final_V3.json").get("結果") or {}, {k: J(P33 / f"V3/final_V3_{k}.json").get("結果") or {} for k in ("nolm", "r2", "S2")}, J(P33 / "r3/webread/score.json"), J(P33 / "main35.json"); AFTER = J(P33 / "v2/after.json"); R3 = J(P33 / "r2/round3.json"); RULES = {"第一輪照片": (73.1, 78.6), "第二輪照片": (72.1, 72.3)}; DEV = J(P33 / "dev33.json"); IDX = {r["檔名"]: r for r in csv.DictReader(open(HERE / "figs/index.csv", encoding="utf-8-sig"))}
n1 = lambda x: "—" if x is None else f"{x:.1f}"                                                                      # noqa: E731


def val(V, k, m, ci=False):
    r = V.get(k)
    if not r:
        return WAIT
    t = n1(r["分數"][m]); q = (r.get("區間") or {}).get(m)
    return f"{t} [{q[0]:.1f}, {q[1]:.1f}]" if ci and q else t


class Report:
    def __init__(s):
        s.d = Document(); s.nf = s.nt = 0; sec = s.d.sections[0]; s.d.settings.element.find(qn("w:zoom")).set(qn("w:percent"), "100")      # python-docx 的範本少了這個必填屬性
        sec.page_width, sec.page_height = Cm(21), Cm(29.7); sec.left_margin = sec.right_margin = Cm(2.3); sec.top_margin = sec.bottom_margin = Cm(2.2); s.w = 16.4
        q = sec.footer.paragraphs[0]; q.alignment = WD_ALIGN_PARAGRAPH.CENTER                       # 頁碼
        for k, t in (("begin", ""), ("", "PAGE"), ("end", "")):
            r = q.add_run(); r.font.size = Pt(9); e = OxmlElement("w:fldChar" if k else "w:instrText")
            if k:
                e.set(qn("w:fldCharType"), k)
            else:
                e.text = t
            r._r.append(e)
        for name, size, before, after in (("Normal", 11, 0, 6), ("Title", 22, 0, 6), ("Heading 1", 16, 18, 6), ("Heading 2", 13, 12, 4), ("List Bullet", 11, 0, 3)):
            st = s.d.styles[name]; st.font.name = FONT; st.font.size = Pt(size); rp = st.element.get_or_add_rPr(); f = rp.find(qn("w:rFonts"))
            for a in ("w:eastAsia", "w:ascii", "w:hAnsi"):
                f.set(qn(a), FONT)
            for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
                f.attrib.pop(qn(a), None)
            st.paragraph_format.space_before, st.paragraph_format.space_after = Pt(before), Pt(after); st.paragraph_format.line_spacing = 1.1
            if name != "Normal" and name != "List Bullet":
                st.font.color.rgb = NAVY; st.font.bold = True; st.paragraph_format.keep_with_next = True

    def runs(s, p, t, size=None, color=None):
        """**粗體**"""
        for i, x in enumerate(t.split("**")):
            if x:
                r = p.add_run(x); r.bold = bool(i % 2) or None
                if size:
                    r.font.size = Pt(size)
                if color is not None:
                    r.font.color.rgb = color
        return p

    def h1(s, t): s.d.add_heading(t, 1)

    def h2(s, t): s.d.add_heading(t, 2)

    def p(s, t, **k): return s.runs(s.d.add_paragraph(), t, **k)

    def ul(s, items):
        for t in items:
            s.runs(s.d.add_paragraph(style="List Bullet"), t)

    def cap(s, t, src=""):
        q = s.d.add_paragraph(); q.alignment = WD_ALIGN_PARAGRAPH.CENTER; s.runs(q, t, 9.5, GREY)
        if src:
            q.add_run().add_break(); s.runs(q, src, 8, GREY)
        q.paragraph_format.space_after = Pt(10); return q

    def table(s, title, rows, w, hl=(), size=9.5):
        s.nt += 1; q = s.p(f"**表 {s.nt}**　{title}", size=10); q.paragraph_format.keep_with_next = True; q.paragraph_format.space_after = Pt(3)
        t = s.d.add_table(len(rows), len(rows[0])); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False; k = s.w / sum(w); L = [j == 0 or any(len(str(r[j])) > 16 for r in rows[1:]) for j in range(len(w))]
        for i, r in enumerate(rows):
            for j, x in enumerate(r):
                c = t.cell(i, j); c.width = Cm(w[j] * k); q = c.paragraphs[0]; q.paragraph_format.space_after = Pt(1); q.paragraph_format.line_spacing = 1.1
                q.alignment = WD_ALIGN_PARAGRAPH.LEFT if L[j] else WD_ALIGN_PARAGRAPH.CENTER; q.paragraph_format.keep_with_next = i < len(rows) - 1 or None
                s.runs(q, f"**{x}**" if i == 0 else str(x), size, RGBColor(255, 255, 255) if i == 0 else None)
                fill = "1F2A44" if i == 0 else "FBE3E3" if i in hl else None
                if fill:
                    sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), fill); c._tc.get_or_add_tcPr().append(sh)
            tr = t.rows[i]._tr.get_or_add_trPr(); e = OxmlElement("w:cantSplit"); tr.append(e)
            if i == 0:
                tr.append(OxmlElement("w:tblHeader"))
        s.d.add_paragraph().paragraph_format.space_after = Pt(4)

    def pic(s, path, cap, src="", w=None, hmax=17.0):
        from PIL import Image
        path = Path(path); s.nf += 1
        if not path.exists():
            s.cap(f"**圖 {s.nf}**　{cap}（{WAIT[1:-1]}：{path.name}）"); return
        iw, ih = Image.open(path).size; w = w or s.w; w = min(w, hmax * iw / ih); q = s.d.add_paragraph(); q.alignment = WD_ALIGN_PARAGRAPH.CENTER; q.paragraph_format.keep_with_next = True
        q.add_run().add_picture(str(path), width=Cm(w)); s.cap(f"**圖 {s.nf}**　{cap}", src)

    def fig(s, name, cap="", **k):
        r = IDX.get(name) or {}; s.pic(HERE / "figs" / name, cap or r.get("說明", ""), r.get("來源與授權", ""), **k)

    def eq(s, tex, fs=15):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["mathtext.fontset"] = "cm"; f = Path(tempfile.mkdtemp()) / "eq.png"; g = plt.figure(figsize=(0.1, 0.1)); g.text(0, 0, f"${tex}$", fontsize=fs)
        g.savefig(f, dpi=300, bbox_inches="tight", pad_inches=0.04); plt.close(g)
        from PIL import Image
        w = min(s.w, Image.open(f).size[0] / 300 * 2.54); q = s.d.add_paragraph(); q.alignment = WD_ALIGN_PARAGRAPH.CENTER; q.add_run().add_picture(str(f), width=Cm(w))


def why(k):
    """dec3.json 裡「試過、沒有用」的那幾項 → 一句結果；沒試或有用 → 空的"""
    d = DEC.get(k)
    if not d or d.get("用"): return ""
    return d.get("結果") or f"第一輪照片的 F1：{d['F1'][1]:.1f} 對 {d['F1'][0]:.1f}，沒有變好"


def scores(R, title, V, other=None, oname=""):
    H = ["", "① 讀字", "② 讀得到時配對", "③ 召回", "③ 精確", "F1 [95% 區間]", "部署中的系統 F1"] + ([oname] if other is not None else []); rows = [H]
    for k in ("合計", "國內", "國外", "上傳者沒有出現在訓練資料"):
        r = V.get(k); b = (((r or {}).get("對照") or {}).get("分數") or {}).get("F1")
        rows.append([k + (f"（{r['文件']} 份）" if r else "")] + [val(V, k, m) for m in ("讀字", "讀得到時配對", "召回", "精確")] + [val(V, k, "F1", True), n1(b) if r else WAIT] + ([val(other, k, "F1")] if other is not None else []))
    R.table(title, rows, [3.6, 1.4, 1.9, 1.4, 1.4, 3.1, 1.9] + ([1.9] if other is not None else []), hl=(1,))


def strata(R, title, V, W=None, wn=""):
    rows = [["單據類別", "份數", "讀字", "召回", "精確", "F1"] + ([wn] if W else [])]
    for k, nme in STR.items():
        q = ("國內／" if k[0] == "s" else "國外／") + k; r = V.get(q); rows.append([nme, str(r["文件"]) if r else WAIT] + [val(V, q, m) for m in ("讀字", "召回", "精確", "F1")] + ([val(W, q, "F1")] if W else []))
    R.table(title, rows, [3, 1.2, 1.5, 1.5, 1.5, 1.5] + ([2.2] if W else []))


GN = {"中文": "中文（港澳、大陸）", "日": "日文", "英": "英文", "德": "德文", "荷": "荷蘭文", "法": "法文", "義": "義大利文", "西": "西班牙文", "葡": "葡萄牙文", "波蘭": "波蘭文", "捷克": "捷克文", "其他": "其他（羅馬尼亞、匈牙利、丹麥文）"}
REJ = [("公文與公告", 183), ("廣告、文章、說明", 140), ("空白表單", 114), ("報表與支出明細", 90), ("範本、填寫說明", 21), ("詢價（請別人報價）", 19), ("價目表", 11), ("這一種語言已經收滿", 5), ("標籤不到 3 組", 5), ("證明", 4), ("一頁有兩份不同的單據", 3), ("考試名單", 1)]                # PROTOCOL10 §6（17:38 重新數過）


WHY3 = [["沒有輸出：項次、編號", "項次欄（Pol.、#、N°、LP）、編號的說明條款"], ["沒有輸出：句子裡的標籤", "整段備註、合約句子裡的金額與日期、簽名欄旁邊印好的姓名"], ["二維價目表", "上方有兩層欄名、左邊又有列名，值連到錯的那一層"], ["欄名或品名印成兩行", "只取第一行，標籤或值就少一段"],
        ["字距很寬的標籤", "上下兩行印成「電　話」「網　址」，左邊的「電」「網」被當成直排的一行，標籤變成「話」與「電網址」"], ["同一欄的數字黏在一起", "自己寫的規則造成的（10.8 節）"], ["填空式的句子", "羅馬尼亞文的土地買賣要約 3 份、58 組答案只抓對 1 組：標籤印在句子裡，值是手寫的"], ["手寫、很淡或糊掉", "69 份裡有 11 份，讀得到的答案不到七成"]]          # 計分後看影像整理的（rev/v3_list.txt、v3crops）


def third(R):
    """第 10 章：第三輪驗收。數字讀 V3/final_V3*.json（final34.py）與 V3/after35.json、V2/after35.json（review35.py）；不放任何第三輪的影像（可能有公司或個人資料）"""
    g = lambda k, m, X=V3: val(X, k, m); a, t = V3["合計"], V3["合計"]["組數"]; B = lambda k: n1(((V3[k].get("對照") or {}).get("分數") or {}).get("F1")); A3, A2, LK = J(P33 / "V3/after35.json"), J(P33 / "V2/after35.json"), J(P33 / "V3/review35.json")      # noqa: E731
    R.h1("10. 第三輪驗收"); R.p(f"{a['文件']} 份全新的掃描件，{t[2]:,} 組計分的配對：國內 {V3['國內']['文件']} 份、{V3['國內']['組數'][2]:,} 組，國外 {V3['國外']['文件']} 份、{V3['國外']['組數'][2]:,} 組。執行時沒有 VLM，也沒有語言模型。")
    R.h2("10.1 單據從哪裡來"); R.p("前兩輪都是 Wikimedia Commons 的照片，國內幾乎都來自同幾位上傳者。第三輪改用網路上公開的掃描件 PDF（清單來自 FinePDFs，原檔取自 Common Crawl），同一個網站最多收一份，來源比前兩輪分散得多。")
    R.p("候選照固定的亂數順序一份一份看，符合條件就收：交易或繳費用的單據、已經填好、至少三組標籤與值、主要欄位看得清楚。「看起來很難」不是排除的理由。照順序處理了 671 份，6 份打不開，看過 665 份，收 69 份。")
    R.table("看過但沒有收的 596 份", [["理由", "份數"]] + [[k, str(x)] for k, x in REJ], [9, 2.5]); R.p("278 份中文候選全部看完，只有 14 份是台灣開立、填好的單據，所以國內這一組的分數很不確定。英文、波蘭文、法文各看完 60 份，只收到 3、3、4 份。收不滿的沒有從別處補。")
    R.h2("10.2 怎麼避免偏樂觀"); R.ul(["**系統先凍結**：程式、權重、規則共 180 項記下雜湊值，之後才下載單據。", "**答案只看圖**：AI 助理（Claude）看圖抄寫，再放大核對一遍，改了 47 筆、25 份，沒有發現抄錯的字或數字；然後凍結。另有 186 組看不清楚、簽名或蓋章、或照規則仍然不唯一，不計分。",
          "**只計分一次**：讀字在背景跑，答案凍結之前沒有打開輸出；配對等答案凍結之後才跑。", "**比對規則只多一條**：直引號與彎引號、長短橫線、圓點的不同寫法，在掃描件上分不出來，算同一個字；答案、輸出、讀字三邊都一樣處理，在下載單據之前就寫定。", "**選模型不看第三輪**：凍結時還有三個編碼器沒練完，訓練程式、資料、份數與選擇規則都先寫死（9.7 節）。"])
    R.h2("10.3 成績"); K = [k for k in ("合計", "國內", "國外") if k in V3]
    R.table("第三輪驗收（%）", [["", "① 讀字", "② 讀得到時配對", "③ 召回", "③ 精確", "F1 [95% 區間]", "部署中的系統 F1"]] + [[f"{k}（{V3[k]['文件']} 份）", g(k, "讀字"), g(k, "讀得到時配對"), g(k, "召回"), g(k, "精確"), val(V3, k, "F1", True), B(k)] for k in K], [3.6, 1.4, 1.9, 1.4, 1.4, 3.1, 1.9], hl=(1,))
    h = (a.get("人類參考線") or {}).get("結果"); R.p(f"**{'達標' if a['達標'] else '沒達標'}**：召回 {g('合計', '召回')}%、精確 {g('合計', '精確')}%，標準是兩個都 ≥ 90%。" + "".join(f"{k}{'達標' if V3[k]['達標'] else '沒達標'}（召回 {g(k, '召回')}%、精確 {g(k, '精確')}%）。" for k in K[1:]) + f"和人類參考線 82 比：{ {'高於': '高於，95% 區間整個在線上', '低於': '低於，95% 區間整個在線下'}.get(h, '分不出高低，95% 區間跨過這條線')}。每份單據各算一次再平均，F1 是 {a['每份平均F1']:.1f}。")
    R.fig("三輪驗收.png", hmax=7.8)
    R.h2("10.4 各種單據"); R.fig("第三輪驗收_各組.png", hmax=17.5)
    R.table("第三輪：各組（%）", [["", "份數", "答案組數", "讀字", "召回", "精確", "F1", "部署中的系統 F1"]] + [[GN[k.split("／")[1]] if "／" in k else k, str(x["文件"]), f"{x['組數'][2]:,}", *(g(k, m) for m in ("讀字", "召回", "精確", "F1")), B(k)] for k in [*(f"國外／{c}" for c in GN), "有品項表", "沒有品項表", "有手寫"] if (x := V3.get(k))], [5.2, 1.2, 1.7, 1.4, 1.4, 1.4, 1.4, 2.2])
    R.p("每一種語言只有 3 到 5 份，單獨一種語言的分數差十幾分都可能是運氣，不要拿來排名。「有品項表」是排成欄、至少兩列的表格；「有手寫」是至少有一組計分的值是手寫的。")
    if A3 and A2:
        X, Y = A3["漏掉的答案"], A2["漏掉的答案"]; sx, sy = sum(map(sum, X.values())), sum(map(sum, Y.values())); E = A3["多給的輸出"]; se = sum(map(sum, E.values()))
        R.h2("10.5 錯在哪裡"); R.p(f"召回 ＝ 讀字 × 讀得到時配對 ＝ {g('合計', '讀字')}% × {g('合計', '讀得到時配對')}%。所以讀字就是召回的上限：就算配對全對，也只到 {g('合計', '讀字')}%。要到 90，讀字和配對都要進步。"); R.table("漏掉的答案", [["", "第三輪（組）", "第三輪", "第二輪"]] + [[k, str(sum(x)), f"{100 * sum(x) / sx:.0f}%", f"{100 * sum(Y[k]) / sy:.0f}%"] for k, x in X.items()] + [["合計", str(sx), "100%", "100%"]], [6.2, 2.6, 2.2, 2.2], hl=(len(X) + 1,))
        R.ul(["**字沒有讀對**：標籤或值沒有一字不差地讀到。" + "、".join(f"{ {'標籤': '只有標籤', '值': '只有值', '兩個都': '兩個都'}[k]}錯 {n} 組" for k, n in A3["沒有讀對的是"].items()) + "。", "**切的範圍不同**：找到了同一格，但是標籤或值多一段、少一段。", "**標籤對，值是別的；值對，標籤是別的**：連到旁邊的格子。", "**沒有輸出**：字讀對了，系統沒有給任何相關的配對；有些是被驗證器擋下來的。"])
        R.table("計分後看影像，常見的錯", [["情形", "例子"]] + WHY3, [5.2, 11.2]); R.p(f"系統多給了 {se} 組：{sum(E['和漏掉的答案有關'])} 組就是上面那些錯的另一半（例如範圍不同），{sum(E['標籤和值都不在答案裡'])} 組的標籤和值都不在答案裡。其中 31 組來自同一份義大利文報價單：一整格的條列說明被拆成一行一組。")
        if x := A3.get("內容相同"):
            R.p(f"**放寬比對也差不多**：忽略標點、大小寫與重音，標籤與值各有八成以上相同就算對，F1 由 {g('合計', 'F1')} 變成 {x['合計']['F1']:.1f}（第二輪由 {val(V2, '合計', 'F1')} 變成 {A2['內容相同']['合計']['F1']:.1f}）。所以差距主要不是標點，而是切錯、連錯或沒有讀到。這個分數只供參考，不影響判定。")
    R.h2("10.6 只用有把握的輸出"); R.p("每一組輸出都有一個 0 到 1 的可靠度 q。只採用 q 高的，其餘交給人看，精確率會變高，但是會少拿到一些答案。門檻是事先固定的，沒有照結果挑。")
    R.table("不同門檻的精確與召回（第三輪，%）", [["只採用", "輸出組數", "精確", "召回"]] + [["全部輸出", f"{t[1]:,}", g("合計", "精確"), g("合計", "召回")]] + [[f"q ≥ {c}", f"{k:,}", n1(100 * h_ / max(1, k)), n1(100 * h_ / t[2])] for c, (h_, k) in zip((0.5, 0.8, 0.9, 0.95), a["有把握"])], [4, 3, 3, 3])
    R.h2("10.7 換不同的配對模型"); R.table("同樣的讀字結果，換配對模型（F1，%）", [["", "合計", "國內", "國外"]] + [[n_, *(g(k, "F1", X) for k in ("合計", "國內", "國外"))] for n_, X in (("主系統", V3), ("訓練也沒有用到語言模型", C3["nolm"]), ("第二輪的主系統", C3["r2"]), ("對照：語言模型文字層", C3["S2"]))] + [["部署中的系統（自己讀字）", *(B(k) for k in ("合計", "國內", "國外"))]], [6.4, 2.4, 2.4, 2.4], hl=(1,))
    if D := J(P33 / "V3/diff35.json"):
        z = lambda k: f"{D[k][0]:+.1f} 分 [{D[k][1]:+.1f}, {D[k][2]:+.1f}]".replace("-", "−")      # noqa: E731
        R.p(f"同一批單據成對重抽 5,000 次，主系統減對照的差距與 95% 區間：比第二輪的主系統 {z('第二輪的主系統')}，比語言模型文字層 {z('語言模型文字層')}，這兩個區間都包含 0，不能說一定比較好；比訓練也沒有用到語言模型的版本 {z('訓練也沒用過語言模型')}，差距是確定的。")
    if LK:
        R.h2("10.8 計分後的核對"); [R.p(x) for x in LK["段落"]]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(HERE / "Phase33_報告.docx")); a = ap.parse_args(); R = Report(); v = V2.get("合計"); ok = WAIT if not v else "達標" if v["達標"] else "沒達標"
    R.d.add_paragraph("沒看過的國內外單據：標籤與值的嚴格配對", style="Title"); R.p("Phase 33 實驗報告（2026-12-23 起）。系統不使用 VLM；用到 VLM 或語言模型的數字都另外註明。", color=GREY)

    R.h1("1. 摘要")
    if V3:
        w3, (h9, k9) = V3["合計"], V3["合計"]["有把握"][2]; hum = (w3.get("人類參考線") or {}).get("結果"); base = lambda k: n1(((V3[k].get("對照") or {}).get("分數") or {}).get("F1"))      # noqa: E731
        R.ul([f"**驗收結果**：第三輪用 {w3['文件']} 份全新的掃描件，端到端 F1 {val(V3, '合計', 'F1', True)}，{'達標' if w3['達標'] else '沒達標'}（標準：召回與精確都 ≥ 90%）。三輪的 F1 依序是 {val(V1, '合計', 'F1')}、{val(V2, '合計', 'F1')}、{val(V3, '合計', 'F1')}。第一輪的讀字用了 VLM 當第二讀者，後兩輪整套不用。",
              f"**國內與國外**：第三輪國內 {val(V3, '國內', 'F1')}、國外 {val(V3, '國外', 'F1')}；部署中的系統在同一批單據上是 {base('國內')} 與 {base('國外')}。",
              f"**有一類到 90**：電子發票（格式固定、印刷清楚）前兩輪各 15 份，召回與精確都超過 90，F1 是 {val(V1, '國內／s1', 'F1')} 與 {val(V2, '國內／s1', 'F1')}。其他種類都還沒到。",
              f"**不靠語言模型也沒有比較差**：第三輪主系統是兩個只會遮字預測的編碼器（{val(V3, '合計', 'F1')}），語言模型文字層的對照是 {val(C3['S2'], '合計', 'F1')}，差距在誤差範圍內。",
              f"**和人比**：不同團隊對同一批表單標的答案，用同一把尺互比，平均一致 82%。第三輪的 F1 { {'高於': '高於這條人類參考線', '低於': '低於這條人類參考線'}.get(hum, '和這條人類參考線分不出高低')}。",
              "**拿掉 VLM 沒有變差**：改用三個 CTC 辨識結果投票，加上微調過的辨識模型，開發資料上讀得到的答案由 879 組增加到 901 組（共 976 組）。",
              f"**主要瓶頸**：第三輪有 {100 - w3['分數']['讀字']:.0f}% 的答案沒有讀對；讀得到的裡面，又有 {100 - w3['分數']['讀得到時配對']:.0f}% 沒有完全配對。",
              f"**可以先用的部分**：每一組輸出都有可靠度 q。只採用 q ≥ 0.9 的，精確率 {100 * h9 / max(1, k9):.1f}%，拿得到 {100 * h9 / w3['組數'][2]:.1f}% 的答案；其餘交給人看。"])
    else:
        R.ul([f"**驗收結果**：第二輪用全新的照片、整套不用 VLM，端到端 F1 {val(V2, '合計', 'F1', True)}，{ok}（標準：召回與精確都 ≥ 90%）。第一輪 F1 {val(V1, '合計', 'F1', True)}，沒達標，而且那一輪的讀字用了 VLM 當第二讀者。",
          f"**國內與國外**：第二輪國內 {val(V2, '國內', 'F1')}、國外 {val(V2, '國外', 'F1')}；第一輪國內 {val(V1, '國內', 'F1')}、國外 {val(V1, '國外', 'F1')}。部署中的系統在同樣的照片上是 {n1((((v or {}).get('對照') or {}).get('分數') or {}).get('F1'))} 與 41.0。",
          f"**和人比**：不同團隊對同一批表單標的答案，用同一把尺互比，平均一致 82%。第二輪的 F1 {({'高於': '高於這條人類參考線', '低於': '低於這條人類參考線'}.get(h, '和這條人類參考線分不出高低') if (h := ((v or {}).get('人類參考線') or {}).get('結果')) else WAIT)}。",
          "**拿掉 VLM 沒有變差**：改用三個 CTC 辨識結果投票，加上微調過的辨識模型，開發資料上讀得到的答案由 879 組增加到 901 組（共 976 組）。",
          "**主要瓶頸**：配對。" + (f"第二輪讀得到的答案裡，{100 - v['分數']['讀得到時配對']:.0f}% 沒有完全配對" if v else WAIT) + "；其次是手寫與糊掉的點陣字。",
          *([f"**可以先用的部分**：每一組輸出都有可靠度分數。分數最高的 {AFTER['可靠度'][-1][2]:.0f}% 輸出，精確率 {AFTER['可靠度'][-1][3]:.1f}%；放寬到 {AFTER['可靠度'][0][2]:.0f}%，精確率 {AFTER['可靠度'][0][3]:.1f}%。"] if AFTER else [])])

    R.h1("2. 目標與驗收規則")
    R.p("使用者的要求：沒看過的國內外單據，OCR 要讀得到，標籤（key）與值（value）要嚴格配對 9 成以上；整套不使用 VLM。單據由 AI 助理（Claude）蒐集" + ("（前兩輪是 Wikimedia Commons 的照片，第三輪是網路上公開的 PDF 掃描件）" if V3 else "，來自 Wikimedia Commons") + "，答案也由它看圖製作。")
    R.p("一組配對算對的條件：標籤與值都一字不差。比對前只統一全形半形、繁簡體與空白，標籤另外去掉冒號；大小寫有分別。看不清的字標成 □，不計分。")
    R.table("三段分數的定義", [["分數", "算法", "標準"], ["① 讀字", "標籤與值都被 OCR 讀對的答案 ÷ 全部答案", "—"], ["② 讀得到時的配對", "完全正確的配對 ÷ ① 的答案", "≥ 90%"], ["③ 召回 R", "完全正確的配對 ÷ 全部答案", "≥ 90%"], ["③ 精確 P", "完全正確的配對 ÷ 系統輸出的配對", "≥ 90%"]], [3.2, 9, 1.8])
    R.eq(r"F_1=\frac{2PR}{P+R}")
    R.p("P 是精確、R 是召回。F1 是兩者的調和平均，任何一個偏低，F1 就會被拉低。95% 信賴區間以「一份單據」為單位重抽 2,000 次，取 2.5% 與 97.5% 分位數，因為同一份單據裡的配對彼此相關。")
    R.p("為了不讓結果偏樂觀，順序固定：系統先凍結（程式與權重記下 sha256）→ 才看照片、做答案 → 答案凍結 → 才打開系統輸出，只計分一次。沒達標就照實寫；那一輪的照片之後只當開發資料，再用全新的照片驗收。使用者自己的樣本沒有用來訓練或選模型。")

    R.h2("2.1 人的準確率與目標")
    R.p("第一輪之後，使用者要求評估「人看沒看過的單據大約幾 % 準」，再決定 90% 的目標要不要往下調。沒有找到直接量過「把整張單據的標籤與值全部列出來」的研究，所以改用驗收的同一把尺，比較不同團隊對同一批表單標的答案。")
    R.eq(r"F_1=\frac{2\,|A\cap B|}{|A|+|B|}"); R.p("A 與 B 是兩個團隊對同一份表單標出的配對；標籤與值都一字不差才算同一組。")
    R.fig("人類參考線.png")
    R.table("只找一個指定欄位時，人的正確率", [["研究", "量什麼", "結果"], ["DocVQA", "志願者回答 5,188 個文件問題，答案完全相同", "94.4%"], ["Kleister", "兩個標註者抄同一份文件的固定欄位，兩種文件各 100 份", "一致 97.9%、97.5%"], ["Garza 等人", "從病歷找資料抄出來，93 篇論文的統合分析", "每欄錯 6.57%"]], [2.6, 9, 3.4])
    R.ul(["**估計**：人第一次看到沒看過的單據、沒有先講好規則、一次列完而且一字不差，約 82%（合理範圍 75–88%）。82 是英文表單三個版本兩兩互比的平均。",
          "**差在哪**：不一致的部分約八成是界線畫法不同，或只有一邊列了那一組；抄錯字只佔 1.4 個百分點。",
          "**決定**：目標維持 90%。模型照固定的規則訓練，應該比第一次看的人準；仔細的人找一個指定欄位有 93–98%，90% 沒有高過人的能力。另外畫一條 82% 的人類參考線：F1 的 95% 區間整個在線上才寫「高於」，整個在線下寫「低於」，其他寫「分不出高低」。這個決定在打開第二輪照片之前就寫進驗收規則。",
          "**限制**：後兩個版本是拿原版去改的，一致率偏高；RFUND 還刻意改了幾條標註規則。這是人對人的一致率，不是真人考試的成績。"])

    R.h1("3. 系統架構")
    R.p("整套系統分成讀字與配對兩段。讀字的模型都是 CTC 辨識模型：輸入一行影像，輸出每一格的字元機率，不會自己編文字。配對模型只決定「哪一段是標籤、哪一段是值、誰連誰」，輸出一定是 OCR 文字裡的一段。")
    R.table("用到的模型", [["元件", "模型", "授權"], ["文字偵測、主讀者", "PP-OCRv6 medium（辨識部分微調）", "Apache-2.0；微調資料含非商業授權"], ["第二讀者", "同一個模型讀墨色影像", "同上"], ["第三讀者", "OpenOCRv2（CTC 版" + ("，微調）" if USE("o1") else "）"), "Apache-2.0" + ("；微調資料含非商業授權" if USE("o1") else "")],
                                  *([["配對（第三輪）", "mmBERT-base 與 EuroBERT-2.1B，機率平均；都是遮字訓練的雙向編碼器，加版面嵌入與四個輸出頭", "MIT、Apache-2.0；訓練資料含非商業授權"]] if M35 else []), ["配對（第二輪）" if M35 else "配對", ("EuroBERT-210M" if M35 else "EuroBERT") + "：遮字訓練的雙向編碼器，加版面嵌入與四個輸出頭" + (f"；{n} 個訓練階段的機率平均" if (n := sum(x[0] == "E" for x in MAIN)) > 1 else ""), "Apache-2.0；訓練資料含非商業授權"], *([["配對（第二輪，和上一個的機率平均）" if M35 else "配對（和上一個的機率平均）", "LiLT-InfoXLM：預訓練時學過版面的遮字編碼器；不看影像、不生成文字", "MIT；訓練資料含非商業授權"]] if USE("lilt") else []), *([["驗證器（第三輪起）", "梯度提升樹，75 個特徵（9.1 節）；不是語言模型，不看影像", "自己訓練"]] if V3 else []), ["配對（只當對照）", "Qwen3-VL-4B 的文字層；不看影像、不生成文字，但來自語言模型", "Apache-2.0；訓練資料含非商業授權"]], [3, 7.5, 5])
    if M35:
        R.p("第三輪的兩個配對模型都不看影像，也不能生成文字，所以不是 VLM，也不是一般說的語言模型。它們的輸入是文字與位置，輸出是每一段的分類機率。EuroBERT-2.1B 有 21 億個參數，體積和小型語言模型差不多，只訓練其中的 LoRA 與輸出頭。")

    R.h1("4. 讀字")
    R.h2("4.1 轉正與墨色影像")
    R.p("歪 2° 以上的單據先把影像轉正再讀。褪色、有底紋或蓋章的單據另外做一張「墨色影像」：先估每個位置的紙張顏色，再看像素和紙張差多少；底紋與紅章變淡，褪色的字變深。這張影像用來補第一次沒框到的行，也當投票的第二讀者。")
    R.fig("歪斜校正_i3_057.png"); R.fig("墨色影像_s2_085.png", hmax=8.5)
    R.h2("4.2 三個讀者投票")
    R.eq(r"S(c)=\Delta_A(c)+\sum_{m\neq A}w_m\,\mathrm{clip}(\Delta_m(c),\pm 10)+\gamma\,n_{label}(c)-z\,n_{0\to 8}(c)", 13); R.eq(r"\Delta_m(c)=\ln P_m(c\,|\,X_m)-\ln P_m(b\,|\,X_m)", 13)
    R.ul(["c 是候選文字，b 是底稿（主讀者的文字經過標籤字典修正），A 是主讀者，m 是其他讀者，X_m 是讀者 m 看到的那一行影像。",
          "Δ_m(c) 是讀者 m 認為 c 比 b 合理多少（對數機率差）。截在 ±10，讓單一讀者不能獨自決定。權重 w：墨色影像 0.5、OpenOCRv2 1.0。",
          "n_label 是變成標籤字典用字的字數（γ = 8）；n₀→₈ 是把 0 改成 8 的個數（z = 4），因為點陣字最常把 0 誤讀成 8。",
          "S 最高而且大於 0.5 才改字。這些數字都是事先定的預設值，沒有在驗收照片上調。"])
    R.fig("投票_s2_085_0.png", hmax=9)
    R.h2("4.3 微調辨識模型")
    R.eq(r"L=L_{CTC}^{syn}+L_{CTC}^{fade}+L_{CTC}^{gold}+3\,\mathrm{KL}(p_{old}\,\|\,p_{new})", 14)
    R.p("L_CTC 是正確文字的負對數機率，分三種資料：電腦合成的字行（syn）、把讀得清楚的真實字行人工弄褪色（fade）、有標準答案而原模型讀錯的真實字行（gold）。KL 項要求清楚的字行和原模型一樣，避免忘掉原本會的字。最後把原模型與微調後的權重加權平均。")
    R.fig("辨識微調_合成字行.png", hmax=8); R.fig("辨識微調_人工褪色.png", hmax=7)
    R.pic(HERE / "curves/P33_F3v_rec.png", "辨識模型微調的曲線：loss、訓練當下與沒訓練過的字行整行正確率。細線是原始記錄，粗線是最近 5 點平均")
    R.table("讀得到的答案（開發資料與驗證頁）", [["資料", "原始 PP-OCRv6", "含 VLM 第二讀者", "現在（不用 VLM）"], ["第一輪照片（976 組）", "829（84.9%）", "879（90.1%）", "901（92.3%）"], ["驗證頁（972 組）", "891（91.7%）", "—", "933（96.0%）"]], [4, 3.5, 3.5, 3.5])

    R.h1("5. 配對")
    R.p("把整頁的 OCR 文字排成一串 token，每個 token 加上它在頁面上的位置，送進雙向編碼器。四個輸出頭依序決定：切段（哪裡是標籤和值的分界）、角色（標籤、值或其他）、合併（換行的值）、連結（這個值屬於哪個標籤）。")
    R.eq(r"P(j\to i)=\mathrm{softmax}_i\left(q_j^{\top}k_i/\sqrt{d}+\mathrm{MLP}(g_{ij})\right)", 14)
    R.p("j 是值的段，i 是標籤的段（多一個「沒有標籤」的選項）；q 與 k 是兩段特徵的線性轉換，d 是維度；g_ij 是兩段的相對位置，包含水平與垂直距離、有沒有對齊、中間隔幾條格線。機率 ≥ 0.5 才輸出。")
    R.eq(r"L=L_{cut}+L_{role}+0.3\,L_{field}+L_{merge}+L_{link}", 14)
    R.p("五個損失都是交叉熵。field 是欄位種類（29 類），只當輔助，所以權重是 0.3。")
    R.table("配對模型的訓練資料", [["來源", "份數"], ["XFUND 7 語、FUNSD", "1,194"], ["CORD、WildReceipt、SROIE", "2,258"], ["FATURA、增值税发票", "1,374"], ["SIBR、KVP10k", "3,179"], ["電腦合成的單據（5 種產生器）", "16,500"], ["自己照規則標的真實單據（換標籤擴充後）", "212（2,898）"], ["公開收據照我們的規則重標（用切開規則做的弱標籤）", CNT("clean/plr.jsonl")], ["上一列與自己標的國外單據，標籤換成同語言或 15 種歐洲語言的其他名稱", f"{sum(1 for f in ('swap_plr', 'swap_eu') for _ in open(P33 / f'clean/{f}.jsonl', encoding='utf-8')):,}"], *([["照片池與公開頁的弱標籤（語言模型文字層標的，只留機率 ≥ 0.95 的配對）", CNT("x/pl_t2.jsonl")]] if USE("teach") else [])], [10, 3])
    R.fig("配對訓練_合成版面.jpg", hmax=10)
    CUR = {"E210": "EuroBERT-210m 第一階段", "E210b": "EuroBERT-210m 第二階段（標籤修好之前；沒有變好，不採用）", "E210n": "EuroBERT-210m 第二階段（標籤修好之後；訓練也沒有用到語言模型）", "E210d": "EuroBERT-210m 第三階段（再加語言模型標的弱標籤：照片池與公開頁）", "L2": "版面編碼器 LiLT（標籤修好之後一次練完）",
           "L2s": "版面編碼器 LiLT 接著練 8,000 份（弱標籤改用機率當目標）", "L2w": "版面編碼器 LiLT 再接著練 9,000 份（加上網路 PDF、長表格、各國數字寫法、勾選題）", "E210w": "EuroBERT-210m 再接著練 9,000 份（和上一張同樣的配方）", "MB": "多語編碼器 mmBERT-base（全部資料，一次練 22,000 份）", "B21": "較大的純編碼器 EuroBERT-2.1B（只訓練 LoRA 與輸出頭，8,000 份）"}; M3 = [x for x in (M35.get("主系統") or "").split(",") if x]
    R.p("下面是" + ("第二輪" if M35 else "") + "主系統" + ("兩個" if len(MAIN) == 2 else "") + "模型的訓練曲線，其他模型的在附錄 B。「接行」是合併換行的文字；最後三張是第一輪照片的召回、精確與 F1，這些照片沒有用來訓練。")
    for m in MAIN:
        R.pic(HERE / f"curves/P33_{m}_c2.png", CUR[m], hmax=21.5)
    if NOTE:
        R.h2("5.1 訓練標籤的三個問題")
        R.p("小型編碼器第一次練完時，第一輪照片上答錯的配對有兩到四成卡在「切段」：把「TEL. 0821/3120」整段當成一個值，沒有切成標籤和值。原因是下面前兩個；第三個是修正時又犯的錯。")
        R.ul(["**公開資料的標註習慣**：很多資料集把「Date: 26-Aug」整行標成值或一般文字，等於教模型不要切開。", "**我們自己的程式錯誤**：我們的標註把冒號放在標籤和值的中間，不屬於任何一段；程式看到這種字就跳過，所以有冒號的切點一個都沒有教到。對照用的語言模型文字層是在修正之前練的，也受同樣的影響。",
              "**我們自己的第二個錯**：為了補足而重標的公開收據，沒有用到的文字全部設成「不教」，整頁沒有一個反例，模型只學到「這是標籤、這是值」，沒學到「這兩者都不是」。第一次重練看了 2,000 份時，國外精確率掉到 52%，所以停下來，補上店名、地址、品項、感謝詞這類有把握的反例（佔 26% 的文字）再重練。"])
        R.table("公開資料與合成資料裡「標籤: 值」的行", [["資料", "份數", "「標籤: 值」行數", "有切開", "沒切開的標成"]] + NOTE["切開"], [3.2, 2, 4, 1.8, 4.5])
        R.table("有冒號的切點，訓練時有沒有教到", [["資料", "修正前", "修正後"]] + [[k, *v] for k, v in NOTE["冒號監督"].items()], [6, 3.5, 3.5])
        R.p("修正：冒號算標籤那一段；看得出是「標籤: 值」卻標成別的行，不拿來教；公開收據照我們的規則重標；標籤另外換成 15 種歐洲語言，讓模型看版面與格式，不是背標籤。" + (f"同一個模型重練之後，第一輪照片的 F1 由 {DEC['fix']['F1'][0]:.1f} 變成 {DEC['fix']['F1'][1]:.1f}，沒有變高；兩個平均是 {DEC['nolm']['F1']:.1f}。" if DEC.get("fix") and DEC.get("nolm") else ""))
        q = NOTE["滿分測試"]; R.h2("5.2 滿分測試：配對模型的上限")
        R.p("把正確標籤當成模型的輸出，走一遍同樣的後處理，再和答案比。得到的分數，就是現在的讀字品質之下，配對模型最多能到多少。")
        R.table("配對每一步都對時的分數（第一輪照片，%）", [["", "答案", "召回", "精確"]] + [[k, str(q[k]["組"]), n1(q[k]["召回"]), n1(q[k]["精確"])] for k in ("國內", "國外", "合計")], [3, 2.5, 2.5, 2.5], hl=(3,))
        R.p(f"合計 F1 {q['合計']['F1']:.1f}。少掉的多半是讀錯的字：手寫、褪色、長備註差一個標點。所以要到 90，讀字和配對都要再變好，只改一邊不夠。")
    if len(M33.get("候選") or []) > 2:
        R.h2(f"5.3 {'第二輪的' if M35 else ''}主系統用哪幾個模型平均"); F = M33["F1"]
        R.p("規則在看到最後兩個模型的分數之前就寫定，而且只看第一輪照片：從 F1 最高的一個開始，每次加進一個做機率平均（權重相同），F1 有變高才加，沒有就停。")
        T = {"E210": "沒有", "E210n": "沒有", "E210d": "有（弱標籤）", "L2": "有（弱標籤）"}
        R.table("單獨與平均的 F1（第一輪照片；開發資料，偏樂觀）", [["模型", "F1", "訓練時有沒有用到語言模型"]] + [[MN[c], n1(F[c]), T[c]] for c in M33["候選"]] + ([["EuroBERT 第一、第二階段平均", n1(DEC["nolm"]["F1"]), "沒有"]] if DEC.get("nolm") and MAIN != ["E210", "E210n"] else []) +
                [["**主系統**：" + "、".join(MN[c].split("（")[0] for c in MAIN) + ("平均" if len(MAIN) > 1 else ""), n1(M33["V1 F1"]), "有（弱標籤）" if USE("teach") else "沒有"]], [8, 2, 4.5], hl=(len(M33["候選"]) + 1 + bool(DEC.get("nolm") and MAIN != ["E210", "E210n"]),))

    R.h1("6. 第一輪驗收"); R.p("95 份、976 組配對。這一輪的讀字用了 VLM 當第二讀者（PaddleOCR-VL），所以不是「不用 VLM」的成績。"); R.fig("第一輪照片總覽.png")
    scores(R, "第一輪驗收（%）", V1); strata(R, "第一輪：各類單據（%）", V1); R.fig("第一輪驗收_各類.png", hmax=11)

    R.h1("7. 開發過程")
    R.p("第一輪沒達標之後，那 95 份就當開發資料：看著它們的錯誤改程式，所以下表後面幾列的分數偏樂觀，不能當成績。")
    q = {r.get("key"): r["total"][4] for r in DEV.get("runs") or []}
    if q.get("S2") and q.get("E210_E210n"):
        R.p(f"讀字拿掉 VLM 之後沒有變差。配對從語言模型的文字層換成小型純編碼器則少了分數：F1 由 {q['S2']:.1f} 變成 {q['E210_E210n']:.1f}" + ("，加上弱標籤" + ("、版面編碼器 LiLT" if USE("lilt") else "") + f"，並選出最好的組合之後是 {q['MAIN']:.1f}" if q.get("MAIN") else "") + "。這是執行時完全不用語言模型的代價。")
    rows = [["版本", "配對模型", "VLM", "讀字", "配對", "召回", "精確", "F1", "國內", "國外"]] + [[r["name"], r.get("pair", ""), "有" if r["vlm"] else "無"] + [n1(x) for x in r["total"]] + [n1(r["tw"]), n1(r["intl"])] for r in DEV.get("runs") or []]
    R.table("第一輪照片上每一步的分數（%）", rows, [4.4, 2.6, 1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1], hl=(len(rows) - 1,), size=8.5)
    R.table("試過但沒有採用的做法", [["做法", "結果"], ["VLM 第二、第三讀者", "違反專案目標；不用它反而多讀到 22 組"], ["第四個投票讀者、調投票權重", "沒有超過預設值"], ["把第一輪單據加進訓練（對半拆；對照模型）", "76.2 對 76.8，沒有變好"], ["調整切分與連結的門檻", "預設的 0.5 就是最好或差不多"],
                                 ["影像特徵、標籤字典提示、合成資料加重", "驗證頁沒有變好或變差"], ["多練驗收照片讀錯的字行（辨識模型）", "90 頁沒標註的照片上看不出差別（42 對 45 行）"],
                                 *([[n, x] for k, n in (("o1", "微調第三讀者"), ("lilt", "加上第二個編碼器 LiLT"), ("teach", "用語言模型標的照片池當老師")) if (x := why(k))])], [6.5, 8.5])

    R.p("下面兩張是開發資料上的例子。藍框是標籤，綠框是抓對的值，紅框是抓錯的值；右邊列出系統的每一組輸出和漏掉的答案。")
    for n, t in (("s1_072", "電子發票證明聯（第一輪照片，開發資料）"), ("s2_085", "收銀機統一發票（第一輪照片，開發資料）")):
        R.fig(f"配對_V1開發_{n}.png", t, hmax=11)

    R.h1("8. 第二輪驗收"); R.p("全新的照片，在系統凍結之後才打開；整套不用 VLM。主要成績是純編碼器那一套；同樣的讀字結果另外用語言模型文字層的配對模型計分一次，只當對照。")
    if v:
        R.p(f"這一輪有 {v['文件']} 份、{v['組數'][2]} 組計分的配對：國內 {V2['國內']['文件']} 份、國外 {V2['國外']['文件']} 份。國外的收據與表單各只收到 1 份，這兩類不能單獨下結論；電子發票與收據各來自同一位上傳者，版面種類少，實際的不確定比區間寫的大。")
    R.fig("第二輪照片總覽.png")
    scores(R, "第二輪驗收（%）", V2, S2, "對照：語言模型文字層 F1"); strata(R, "第二輪：各類單據（%）", V2, V1, "第一輪 F1"); R.fig("第二輪驗收_各類.png", hmax=11)
    if N2:
        R.p("主系統訓練時用過語言模型標的弱標籤（執行時沒有）。下表是訓練與執行都沒有用到語言模型的版本，同一批照片、同樣只計分一次。"); scores(R, "第二輪驗收：訓練也沒有用到語言模型的版本（%）", N2)
    if AFTER and v:
        R.h2("8.1 漏掉的答案卡在哪一步"); M = AFTER["漏"]; t = sum(M.values())
        R.p(f"主系統漏掉 {t} 組答案。{M['字沒有讀對']} 組是字沒有讀對，其他 {t - M['字沒有讀對']} 組的字都讀對了，是配對出錯。")
        R.table("第二輪漏掉的答案", [["原因", "組數", "比例"]] + [[k, str(n), f"{100 * n / t:.0f}%"] for k, n in M.items()], [8, 2.5, 2.5])
        R.p(f"主系統和對照（語言模型文字層）的召回一樣（{val(V2, '合計', '召回')}% 對 {val(S2, '合計', '召回')}%），差別只在精確（{val(V2, '合計', '精確')}% 對 {val(S2, '合計', '精確')}%）；兩者 F1 的信賴區間大部分重疊。弱標籤就是這個對照模型標的，所以只加更多弱標籤，召回應該不會再明顯變高；下一輪要靠真實標註、訓練時的折行擾動，以及更好的讀字。")
        R.p(f"第一輪照片的開發分數是 {n1(M33.get('V1 F1'))}，換成全新的照片剩 {val(V2, '合計', 'F1')}。這個落差就是反覆看同一批照片改程式造成的樂觀偏差，也是每一輪都要用新照片驗收的原因。")
        R.h2("8.2 可靠度分數：哪些輸出可以直接用"); R.p("每一組輸出另外算一個 0 到 1 的可靠度分數，用讀字與配對的信心推算。門檻在計分之前就用第一輪照片定好，下表是它在第二輪照片上的實際表現。")
        R.table("可靠度分數在第二輪的表現", [["門檻", "定門檻時的精確率", "涵蓋的輸出", "實際精確率"]] + [[f"≥ {a:.2f}", f"{b:.0f}%", f"{c:.1f}%", f"{e:.1f}%"] for a, b, c, e in AFTER["可靠度"]], [3, 3.5, 3.5, 3.5])
        R.p("實際用法：分數高的直接採用，其餘交給人看。這個分數不影響驗收的召回與精確率。")
    R.h2("8.3 例子" if AFTER and v else "例子"); R.p("藍框是標籤，綠框是抓對的值，紅框是抓錯的值；右邊列出系統的每一組輸出和漏掉的答案。")
    for n, t in (("v2s1_014", "電子發票：14 組答案漏 2 組。一組是標籤的字太淡、讀錯了，另一組切錯位置"), ("v2s4_012", "客運票：9 組答案漏 2 組。「票種票價」被切成兩個標籤；另一組的值多讀了一個 4"), ("v2j2_016", "球賽門票：下半部的標籤印在數字下面，模型把數字連到別的標籤；「PRICE」的值印在標籤上面，也沒有抓到"), ("v2j3_015", "瑞士繳款單的範本：單行的值都對；帳號、地址這類分成好幾行的值，模型一行一行分開輸出，都算錯")):
        R.fig(f"配對_V2_{n}.png", t, hmax=11)

    if R3 and AFTER and v:
        A, B, Q = R3["平均"], R3["驗證器"], R3["可靠度"]["第二輪照片"]
        R.h1("9. 第二輪之後的改進（開發資料，不是驗收成績）")
        R.p("第二輪計分之後，兩輪共 161 份照片都改當開發資料。這一節的數字是在這些照片上量的，用來決定下一版怎麼做，偏樂觀；" + ("真正的成績在第 10 章。" if V3 else "要等第三輪的新照片才能算成績。"))
        R.h2("9.1 驗證器：只留下可信的配對")
        R.p("幾個小型編碼器各自給答案，再由一個小的驗證器（梯度提升樹）判斷每一組配對有多可能正確，用 q 表示（0 到 1）。它看的線索有：幾個模型說法相同、切分與連結的信心、標籤和值的相對位置、有沒有切在字的中間、辨識的把握，等等。它不是語言模型，也不看影像。")
        R.p("q 低於 0.4 的配對不輸出。門檻的由來：F1 = 2 ×（抓對的組數）÷（輸出組數 ＋ 答案組數）。多輸出一組正確機率為 q 的配對，分子平均增加 2q、分母增加 1，所以只有 q 大於 F1 的一半時，F1 才會變高。F1 大約 0.78，一半就是 0.39。" + ("第三輪凍結的版本改用 0.3：換成沒看過的種類時 q 會偏低，留一類不看的測試裡 0.3 比較穩。" if M35 else ""))
        R.p("驗證器用依文件的 10 折交叉驗證評估：每一份照片都由沒有看過它的驗證器打分數。換三種分組方式再平均。")
        R.table("驗證器的效果（%）", [["", "原本召回", "原本精確", "原本 F1", "驗證後召回", "驗證後精確", "驗證後 F1"]] + [[k, *map(n1, A[k]), *map(n1, B[k])] for k in A], [3.2, 1.9, 1.9, 1.9, 2.1, 2.1, 2.1], hl=(1,))
        R.p(f"精確率明顯變高，召回則變低，因為有些對的配對也被擋下來。同一個 q 也可以當可靠度：在第二輪照片上，精確率 95% 以上的輸出占 {Q['95']:.0f}%，90% 以上的占 {Q['90']:.0f}%；8.2 節原本的可靠度分數，最高一級只涵蓋 {AFTER['可靠度'][-1][2]:.0f}%。")
        R.h2("9.2 手調的後處理規則不會推廣")
        R.p("後處理有 42 條規則，都是看第一輪照片的錯誤寫的。把規則全部拿掉再計分一次，就知道它們在兩批照片上各值幾分。")
        R.table("後處理規則值幾分（F1，%）", [["", "不用規則", "用規則", "差"]] + [[k, n1(x), n1(y), f"{y - x:+.1f}"] for k, (x, y) in RULES.items()], [4, 2.5, 2.5, 2.5])
        R.p("規則在第一輪照片上值 5.5 分，在沒看過的第二輪照片上幾乎沒有用。所以第一輪的開發分數偏高，之後也不再加手調規則，改從資料、模型和驗證器下手。")
        R.h2("9.3 韓文罰單：是程式錯誤，不是模型看不懂")
        R.p("第二輪有一張韓國停車罰單，19 組答案一組都沒有讀到，占國外答案的一成。原因是照片把正反兩面拼在一起，程式切成兩頁之後，後面的步驟以為頁面被轉過而略過它。下一版在最前面就把一張圖裡的多張單據分開，重跑之後 19 組讀得到 18 組、配對正確 5 組。第二輪的正式分數不改。")

    if READ:
        T = {tuple(k) if isinstance(k, list) else k: x for k, x in READ["分組"]}; pc = lambda k, i: 100 * T[k][i] / T[k][0]      # noqa: E731
        R.h2("9.4 換成 A4 掃描件：讀字夠不夠好")
        R.p(f"第三輪改用網路上公開的掃描件，A4 的發票、訂單、收據為主，和前兩輪的照片很不一樣。先量讀字：{READ['份']} 頁本來就有文字層的 PDF 畫成掃描圖，分四種品質，用和驗收一樣的流程讀，再和 PDF 裡的文字比。")
        R.fig("讀字測試_A4.png", hmax=7); R.p(f"標籤讀對 {pc('全部', 1):.1f}%、值 {pc('全部', 2):.1f}%，兩者都對 {pc('全部', 3):.1f}%。只有重度模糊的頁明顯變差，其他三種品質都在 90–95%。剩下的錯集中在一份波蘭文與俄文並列的表單、很小的字，以及 ț、ł、İ 這類附加符號。A4 文件的瓶頸在配對。")
        R.h2("9.5 為 A4 文件做的修改")
        R.ul(["**一頁就是一份**：原本的程式看到兩個表格就把頁面切開，76 頁 A4 有 4 頁被誤切，切掉的部分全部漏讀。PDF 改成整頁讀。", "**橫躺與顛倒的頁面**：第一次讀字的信心很低、或文字行多半是直的，就轉正再讀一次，讀得比較好才採用。", "**勾選方塊**：OCR 不認得 □ 與 ☑，改由程式看影像補回；輸出只留有勾的選項。",
              "**訓練資料**：加入約 1,900 頁網路 PDF（由老師模型標弱標籤），並隨機加長品項表、換各國的數字寫法、把值折成兩行、改寫成勾選題。",
              "**跨行的值**：買賣方的名稱與地址、品項表裡印成好幾行的一格，都算一個值；訓練標籤與輸出用同一套規則接起來。第一版的排除字太寬，捷克文的 Dodavatel（供應商）含有 vat 而整類被漏掉，訓練兩小時後發現，修正之後重練。",
              "**重音符號**：讀到的字不是常用詞、補上重音就是常用詞時，再看影像支不支持，兩項都成立才改。標籤和值都讀對的比例從 90.1% 變成 90.5%。",
              "**用空格當千分位的數字**：真的捷克文掃描件上，整行只有一個數字的 95 行裡，有 31 行被切成兩個值（196 900.00）。這種行現在不切。",
              "**框線**：從影像找出表格的格子。一格一個值；折行的一格接成一個值；標籤跨過兩格時，只留靠近值的那一格。標籤和值隔著幾條框線，也交給驗證器當線索。",
              "**驗證器也看 A4 頁**：原本只看過照片，在 A4 上太保守。另外給它約 270 頁網路 PDF，標準答案由老師模型產生；加了有沒有變好，由事先寫定的規則決定。"])
        R.p("後三項是看了開發用的真掃描件之後才加的。手寫規則在新照片上幾乎沒有效果（9.2 節），所以它們在開發資料上的進步要打折看" + ("；第三輪的結果確實如此，框線那一項還幫了倒忙（10.8 節）。" if V3 else "。"))
        R.h2("9.6 試過但沒有採用的做法")
        R.table("沒有採用的做法", [["做法", "結果"], ["PDF 改用 200 dpi 轉圖", "22 頁真的掃描件，讀到的字數、信心、字典命中都和 150 dpi 一樣"], ["同一行換 6 種裁切各讀一次再投票", "國內多對 0–1 組、變錯 5–15 組；國外多對 0–1 組、變錯 10–11 組"], ["加第四個讀者", "976 組答案，讀得到的從 883 組變成 880 組"],
            ["兩次讀字各配對一次再合併", "只在其中一次出現的 60 組，只有 7 組是對的"], ["大量合成單據（1,200 份、11 種語言）", "沒看過的標籤：國內 33／50 → 28／50，國外 213／276 不變"], ["配對模型加影像與字典分支", "71 份驗證單據，差距都在 ±1 分以內"], ["字典加到 9.6 萬種標籤", "標籤判斷的錯誤率 13.82% → 13.80%"],
            ["把第一輪的照片也拿來訓練", "另一半沒看過的 48 份，F1 76.8 → 76.2"], ["三個模型都同意才算可靠", "三個都同意的占 95%，精確率只有 82%：它們犯一樣的錯"], ["品項表漏掉的列用規則補", "A4 上召回最多多 3.5 分，而且大半在兩份文件裡；照片上只有 6 組"], ["認得標籤的格子，用隔壁格子補值", "補對 3 組、補錯 21 組：空白欄位太多"], ["直的框線穿過一行字就切開", "沒切的 78 處只有約 3 處該切；其他是粗體筆畫、一格一字的號碼、商標"]], [6.2, 10.2])
    if M35:
        R.h2("9.7 更多的編碼器，以及第三輪的主系統"); N = {"L2s": "LiLT（接著練，換成機率標籤）", "L2w": "LiLT（再加網路 PDF、長表格）", "E210d": "EuroBERT-210M", "E210w": "EuroBERT-210M（再加網路 PDF、長表格）", "MB": "mmBERT-base", "B21": "EuroBERT-2.1B（只訓練 LoRA）"}; nm = lambda k: " ＋ ".join(N.get(x, x) for x in k.split("+"))      # noqa: E731
        R.p("候選都是只會遮字預測的編碼器，不能產生文字。每一種組合都用自己的驗證器，在兩輪共 161 份照片上做 10 折交叉驗證。從分數最高的一個開始，加進來有變高才加，最多三個；差不到 0.5 分的當作平手，選 A4 頁上和老師模型一致率最高的。這些規則在下載第三輪的單據之前就寫定。")
        R.table("各種組合（F1，%）", [["組合", "兩輪照片（交叉驗證）", "A4 頁與老師的一致率"]] + [[nm(k), n1(x), n1(M35["平手的（A4 一致率）"].get(k))] for k, x in sorted(M35["交叉驗證 F1"].items(), key=lambda z: -z[1])], [9, 3.6, 3.8], hl=(1 + sorted(M35["交叉驗證 F1"], key=lambda z: -M35["交叉驗證 F1"][z]).index(M35["主系統"].replace(",", "+")),)); q = M35["驗證器（A4 一致率、V1＋V2 交叉驗證）"]
        R.p(f"第三輪的主系統是 {nm(M35['主系統'].replace(',', '+'))}。驗證器加上 A4 頁之後，A4 一致率 {q['不加'][0]:.1f} → {q['加 A4 頁'][0]:.1f}，照片交叉驗證 {q['不加'][1]:.1f} → {q['加 A4 頁'][1]:.1f}，所以{'採用' if M35['驗證器有沒有加 A4 頁'] else '沒有採用'}。")
        if x := [m for m in M3 if m not in MAIN and (HERE / f"curves/P33_{m}_c2.png").exists()]:
            R.p("下面是第三輪新加的主系統模型的訓練曲線；其他模型的在附錄 B。")
            for m in x: R.pic(HERE / f"curves/P33_{m}_c2.png", CUR[m], hmax=21.5)
        R.p("參考：如果讓語言模型的文字層 S2 也一起投票（LiLT ＋ EuroBERT-210M ＋ S2），交叉驗證由 80.3 變成 81.7，只多 1.4 分。主系統維持沒有語言模型。")

    if V3:
        third(R)
    n = 10 + bool(V3)
    R.h1(f"{n}. 限制")
    R.ul(["**國內照片來源集中**：第一輪 60 份裡，57 份的上傳者也出現在訓練照片，第二輪國內 47 份全部都是，所以國內分數代表「同一批來源的新單據」。國外的上傳者多半沒有出現過（第一輪 35 份全部、第二輪 19 份裡 15 份）。" + ("第三輪換成網路上不同單位的掃描件，沒有這個問題。" if V3 else ""),
          f"**答案與訓練標註由 AI 製作**：{'三' if V3 else '兩'}輪驗收的答案，以及 212 份訓練與驗證單據的標註，都是 AI 助理（Claude）看圖做的，沒有經過人工複核；系統執行時不使用 VLM。另外請一個 AI 標註代理重標公開資料集，和原本答案的內容一致率只有 74%，可見標註本身就有分歧。", *([f"**計分後的核對**：計分用的是事先凍結的答案；計分之後，AI 助理再把系統和答案不一致的地方回到原圖核對。{'；'.join(REVIEW[k] for k in ('V1', 'V2', 'V3') if k in REVIEW)}。"] if REVIEW else []), "**兩輪答案的慣例有一點不同**：第一輪有 1 份把「中華民國」當成日期的標籤、2 份列了「第二聯」與它的用途；第二輪都沒有列。影響不到 0.5 分。" + ("第三輪是 A4 文件，抄寫規則另外補了清單、填空句、二維表格等寫法，都在看系統輸出之前寫定。" if V3 else ""), "**份數偏少**：國外每一類不到 15 份，第二輪的國外收據與表單各只有 1 份，信賴區間寬。" + ("第三輪國內只有 14 份，國外每一種語言 3 到 5 份。" if V3 else ""),
          *(["**訓練時用過語言模型**：照片池與公開頁的弱標籤是語言模型的文字層標的；執行時的系統沒有用到它。另外列了一個訓練時也沒有用到的版本。"] if USE("teach") else []), "**標註中斷**：標註訓練照片時，有 5 個代理被安全機制中斷，那幾批照片沒有使用。", "**授權**：XFUND、FUNSD、SROIE、增值税发票是非商業授權，訓練出來的模型只能非商業使用。KVP10k 的影像沒有標授權，只在本機訓練。",
          "**語言與字體**：主辨識模型不支援越南文；手寫字仍常讀錯。"])

    R.h1(f"{n + 1}. 下一步")
    if V3:
        R.p("三輪都在 70 分上下，換更大的編碼器、更多弱標籤只多一兩分。照目前的做法，看不出短期內能讓「任何沒看過的單據」都到 90。比較有機會的方向：")
        R.ul(["**先用有把握的部分**：q ≥ 0.8 的輸出精確率超過 90（10.6 節），可以直接採用，其餘交給人看。人改過的結果同時就是最缺的訓練資料。", f"**增加人工確認的訓練單據**：漏掉的答案有一半以上是模型根本沒有提出來（10.8 節）；弱標籤都來自同一個老師模型，它在第三輪的召回也只有 {val(C3['S2'], '合計', '召回')}%，再多加幫助有限。最缺的是 A4 訂單、報價單、保險與繳費文件，以及各國語言的品項表。三輪驗收的 230 份、3,455 組答案也可以轉成訓練資料，但之後要再用全新的單據驗收。",
              "**修輸出端**：拿掉或改寫會把整欄黏在一起的規則（10.8 節）；輸出端另外四步在第三輪的影響都不到 0.2 分，可以精簡。", "**表格**：欄名與列名的對應另外做，不要只靠一段一段的連結；二維價目表與印成兩行的欄名是主要的錯。", "**縮小範圍**：如果只處理固定幾種單據，90 是做得到的：電子發票的 F1 兩輪都超過 95。",
              "**上線**：目前的模型只能非商業使用，而且沒有達標，所以還沒有取代部署中的系統。"])
    else:
        R.ul(["**讀字**：韓文罰單的程式錯誤已經修好（9.3 節）；手寫與褪色的字繼續微調辨識模型。", "**配對**：把驗證器接進系統；再訓練更大、而且和現有模型不同的純編碼器，讓驗證器有更多不同的意見可以比較。弱標籤改用機率當目標，訓練時隨機把標籤與值折成兩行。",
          "**驗收**：第三輪改用不同來源的掃描文件，降低對同幾位上傳者的依賴。第二輪的照片之後只當開發資料。", "**上線**：目前的模型只能非商業使用，而且沒有達標，所以還沒有取代部署中的系統。"])
    R.h1(f"{n + 2}. 主要參考文獻")
    for t in ("Boizard et al., EuroBERT: Scaling Multilingual Encoders for European Languages, arXiv:2503.05500, 2025.", *(["Marone et al., mmBERT: A Modern Multilingual Encoder with Annealed Language Learning, arXiv:2509.06888, 2025."] if M35 else []), "Wang et al., LiLT: A Simple yet Effective Language-Independent Layout Transformer for Structured Document Understanding, arXiv:2202.13669, ACL 2022.", *(["Hu et al., LoRA: Low-Rank Adaptation of Large Language Models, arXiv:2106.09685, ICLR 2022.", "Hugging Face, FinePDFs dataset (HuggingFaceFW/finepdfs), ODC-By 1.0, 2025."] if V3 else []), "Du et al., SVTRv2: CTC Beats Encoder-Decoder Models in Scene Text Recognition, arXiv:2411.15858, ICCV 2025.",
              "Graves et al., Connectionist Temporal Classification, ICML 2006.", "Wortsman et al., Robust fine-tuning of zero-shot models (WiSE-FT), arXiv:2109.01903, CVPR 2022.", "Wortsman et al., Model soups, arXiv:2203.05482, ICML 2022.",
              "BehnamGhader et al., LLM2Vec, arXiv:2404.05961, 2024.", "KVP10k: A Comprehensive Dataset for Key-Value Pair Extraction in Business Documents, arXiv:2405.00505, 2024.", "Jaume et al., FUNSD: A Dataset for Form Understanding in Noisy Scanned Documents, 2019.", "Vu and Nguyen, Revising FUNSD dataset for key-value detection in document images, arXiv:2010.05322, 2020.",
              "Lin et al., PEneo: Unifying Line Extraction, Line Grouping, and Entity Linking for End-to-end Document Pair Extraction (RFUND), arXiv:2401.03472, ACM MM 2024.", "Mathew et al., DocVQA: A Dataset for VQA on Document Images, arXiv:2007.00398, WACV 2021.",
              "Stanisławek et al., Kleister: Key Information Extraction Datasets Involving Long Documents with Complex Layouts, arXiv:2105.05796, ICDAR 2021.", "Garza et al., Error Rates of Data Processing Methods in Clinical Research, Research Square preprint, doi:10.21203/rs.3.rs-2386986/v2, 2023."):
        R.d.add_paragraph(t, style="List Bullet")
    G = {}                                                 # 附錄：同一位作者、同一種授權的照片寫在一起
    for r in csv.DictReader(open(HERE / "figs/credits.csv", encoding="utf-8-sig")):
        G.setdefault((r["author"].split("  -  ")[0].strip().removeprefix("User:") or "作者未註明", r["licence"]), []).append(r["title"][5:])
    R.h1("附錄 A：照片的作者與授權"); R.p("兩輪驗收與圖例用到的照片都來自 Wikimedia Commons。冒號後面是檔名，在 Commons 搜尋檔名就能找到原圖、作者頁與授權全文。報告裡的圖有縮小、裁切或加上標示。" + ("第三輪的單據是網路上的掃描件，可能有公司或個人資料，所以報告不放它們的影像。" if V3 else ""))
    for (w, l), t in sorted(G.items(), key=lambda q: (-len(q[1]), q[0])):
        q = R.runs(R.d.add_paragraph(style="List Bullet"), f"**{w}，{l}**（{len(t)} 張）：" + "；".join(sorted(t)), 8)
    R.h1("附錄 B：其他訓練曲線"); R.p("細線是原始記錄，粗線是最近 5 點平均。每張圖的原始數字都有同名的 CSV 檔。")
    for f, t in [(f"P33_{m}", CUR[m]) for m in CUR if m not in MAIN + M3] + [("P33_M1", "對照模型（語言模型的文字層）第一階段。當時沒有記錄 acc"), ("P33_O1_rec", "第三讀者 OpenOCRv2 的微調（沒有變好，不採用）" if not USE("o1") else "第三讀者 OpenOCRv2 的微調")]:
        if (HERE / f"curves/{f}.png").exists():
            R.pic(HERE / f"curves/{f}.png", t)
    R.d.core_properties.title = "沒看過的國內外單據：標籤與值的嚴格配對"; R.d.core_properties.author = ""; R.d.save(a.out); print(a.out, "圖", R.nf, "表", R.nt)


if __name__ == "__main__":
    main()
