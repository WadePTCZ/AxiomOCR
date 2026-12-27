"""Phase 33（200）：開放詞彙的合成單據 —— 標籤從 6 萬多種真實欄位名稱抽（labels33：政府開放資料的欄位、ERP 的欄位翻譯），值照標籤的型態產生。
為什麼：沒看過的標籤是最大的錯誤來源；模型要靠「版面 ＋ 語意」認出標籤，不能靠背標籤。
版面：欄位區（1–4 欄；同行 / 對齊 / 靠右 / 標籤在上值在下）、費用明細（標籤 → 金額，加小計 / 總計）、表格（欄名一行或兩行、合計列）、小卡片；夾雜沒有標籤的品項、標題、說明。
標註規則 = D:/p33/anno/RULES.md：表格 = 欄名 → 每一格；合計列 = 列標籤 → 金額（不再連到欄名）；沒有值的標籤只標角色；沒有欄名的品項行 = 其他。
沒有看驗收集。語言：tw（四成）、en、cn、de、fr、es、it、pt、ja、ko。
python -I synth33d.py --n 4000 --out D:/p33/extra/synth_open/train.jsonl [--show 5]"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synth33 as S                                        # noqa: E402
import synth33c as C                                       # noqa: E402
from synth33 import dig, pick                              # noqa: E402

R = S.R
X = json.loads(Path("D:/p33/extra/labels/x.json").read_text(encoding="utf-8"))
GOODS = json.loads(Path("D:/p33/extra/labels/goods.json").read_text(encoding="utf-8"))       # 訓練資料裡「品名 / Description」欄的真實值：沒有欄名的品項行（反例）用
CJK = ("tw", "cn", "ja", "ko")
C.LOC["tw"] = (["$", "NT$", "", "", "NT$ "], False, list("王李張劉陳楊黃趙林吳"), "志明 淑芬 俊傑 美玲 家豪 怡君".split(), ["股份有限公司", "有限公司", "商行", "企業社", "藥局"], ["中正路12號", "民生東路三段88號"], ["臺北市大安區", "臺中市西屯區", "高雄市前鎮區"],
               ["紅茶", "美式咖啡", "便當", "礦泉水", "衛生紙", "A4影印紙", "原子筆", "雞腿飯", "鮮乳", "停車", "洗衣精", "電池", "吐司", "口罩"])
C.HEAD["tw"] = ["品名|品名規格|項目|商品名稱|摘要", "數量|數量", "單價|單價", "金額|金額|小計"]
C.TITLE["tw"] = "繳費通知單|收據|統一發票|申請書|通知單|明細表|報價單|出貨單|繳款書|證明單"
C.THX["tw"] = "謝謝惠顧|請於期限內繳納|本單據請妥善保存|如有疑問請洽客服中心|塗改無效"
C.CAPS["tw"] = ["性別:男|女", "付款方式|繳費方式:現金|信用卡|轉帳|支票", "是否開立發票|是否同意:是|否", "申請類別:新申請|變更|補發"]
TOT = {"tw": ["小計", "合計", "總計", "應繳總金額", "本期應繳金額", "費用合計", "應付總額", "總金額"], "en": ["Total", "Total Charges", "Total Due", "Balance", "Amount Payable", "TOTAL"], "de": ["Summe", "Gesamtbetrag"], "fr": ["Total", "Total à payer"], "es": ["Total", "Importe total"],
       "it": ["Totale", "Totale da pagare"], "pt": ["Total", "Total a pagar"], "ja": ["合計", "請求金額", "お支払金額"], "ko": ["합계", "총액", "납부금액"], "cn": ["合計", "總計", "應付金額"]}
UNIT = ["", "", "", "度", "人", "次", "公斤", "件", "天", "張", "個", " m2"], ["", "", "", " kg", " pcs", " days", " h", " km", " kWh", " m2", "%"]
SEC = {"tw": ["資料", "明細", "資訊", "事項"], "en": [" Information", " Details", " Summary"], "ja": ["情報", "明細"], "ko": [" 정보", " 내역"], "cn": ["信息", "明細"]}


class Doc(C.Doc):
    """欄位一律用「型態」抽標籤：lab(型態) → 標籤；value(型態) → 值"""
    def __init__(s, lg, w):
        super().__init__(lg if lg != "tw" else "tw", w)
        s.bi = R.random() < .5 if lg not in ("en",) and R.random() < .22 else None      # None = 單語；True = 同一行雙語；False = 上下兩行
        s.st = S.mst(); s.seen = set(); s.blank = .06
        s.dec = lg not in ("ja", "ko", "tw")
        g = GOODS["cn" if lg == "tw" else "en" if lg not in CJK else lg] if lg != "ko" else []
        if len(g) > 40 and R.random() < .8:
            s.it = R.sample(g, 25)

    def date(s):
        return S.date() if s.g == "tw" else super().date()

    def lab(s, k, w=1e9):
        """→ (標籤, 英文或 None)；同一份單據不重複；w = 最寬多少（英文另外印在下一行或接在後面時也要放得下）"""
        for _ in range(40):
            if s.bi is not None:
                q = [b for b in X["_bi"][s.g] if b[2] == k] or [b for b in X["_bi"][s.g] if b[2] == "text"]    # 沒有這一類的雙語標籤 → 用一般文字的
                t, e = R.choice(q)[:2] if q else ("", None)
            else:
                v = X[s.g].get(k) or X[s.g]["text"]; t, e = v[int(len(v) * R.random() ** (2.2 if s.g == "tw" else 1))], None    # 常見的欄名抽多一點
            if t and t not in s.seen and (max if s.bi is False else sum)((s.p.w(t), s.p.w(e or ""))) <= w:
                break
        s.seen.add(t)
        return (t.upper() if s.case and s.g not in CJK else t), e

    def fit(s, k, w):
        """寬度放得下的值（放不下就重抽；文字型的最後截到詞的邊界）"""
        for _ in range(12):
            v = s.value(k)
            if s.p.w(v) <= w:
                return v
        if k in ("text", "org", "person", "addr"):
            n = max(2, int(len(v) * w / s.p.w(v))); return (v[:n].rsplit(" ", 1)[0] if " " in v[:n] else v[:n]).strip()
        return str(R.randint(0, 999))

    def value(s, k):
        g = s.g
        if k == "amount":
            v = R.uniform(1, 3000) if s.dec else S.money(1, 30000)
            return S.fm(v, s.st) if g == "tw" else pick(s.amt(v), s.num(v))
        if k == "qty":
            return pick(str(R.randint(0, 99)), f"{R.randint(100, 99999):,}", f"{R.uniform(0, 500):.{R.randint(1, 2)}f}") + pick(*UNIT[g not in CJK])
        if k == "pct":
            return pick(f"{R.randint(0, 100)}%", f"{R.uniform(0, 100):.2f}%", f"{R.uniform(0, 100):.1f}", f"{R.uniform(0, 5):.4f}")
        if k == "date":
            return s.date() + (pick("~", " ~ ", "-", "至") + s.date() if R.random() < .1 and g in CJK else "")
        if k == "time":
            return S.tm() if g == "tw" else s.tm()
        if k == "tel":
            return S.tel() if g == "tw" else s.tel()
        if k == "code":
            return s.id()
        if k == "email":
            return s.val("email")
        if k == "person":
            return S.name() if g == "tw" else s.name()
        if k == "addr":
            return S.addr() if g == "tw" else s.addr()
        if k == "org":
            return (R.choice(X["_org"]) if R.random() < .5 else S.comp()) if g == "tw" else s.comp()
        r = R.random()                                     # 其他：選項、短句、名稱、代碼
        if r < .55:
            return R.choice(X["_opt"][g])
        if r < .7:
            return pick(*s.it)
        if r < .8:
            return S.comp() if g == "tw" else s.comp()
        if r < .9:
            return pick(str(R.randint(0, 999)), R.choice("ABCDEFG"), s.id(), "V", "-", "0", "N/A")
        return " ".join(R.choice(X["_opt"][g]) for _ in range(R.randint(2, 5))) if g not in CJK else "、".join(R.choice(X["_opt"][g]) for _ in range(R.randint(2, 4)))

    def kinds(s, n):
        return R.choices(["text", "code", "date", "amount", "qty", "person", "org", "addr", "tel", "time", "pct", "email"], [26, 13, 11, 14, 9, 8, 6, 4, 4, 3, 2, 2], k=n)

    def heading(s):
        t = s.lab("text")[0] + (pick(*SEC[s.g]) if s.g in SEC else ""); s.p.text(pick("", "", "■", "【", "一、", "A. ") + t if s.g in CJK else pick("", "", "1. ") + t, 0, pick("l", "l", "c"), s.p.h * R.uniform(1, 1.4))

    def put(s, x, k, e, v, h=None, gap=None, below=False):
        """一組（可能雙語）：→ [(這一列的片段…)], [(下一列的片段…)]"""
        p = s.p; a = p.e(); sp = p.sep
        up, dn = [], []
        t = k if e is None or s.bi is False else k + pick(" ", " ", "/", " / ") + e if R.random() < .75 else f"{k}({e})"
        if v in (None, ""):
            return [(x, [(t + sp, 2, a)])], []
        b = p.e(); p.links.append([a, b])
        if below:
            up.append((x, [(t, 2, a)])); dn.append((x + R.uniform(0, .6) * p.h, [(v, 3, b)]))
        elif gap is None:
            up.append((x, [(t + sp, 2, a), (v, 3, b)]))
        else:
            up.append((x, [(t + sp, 2, a)])); up.append((max(gap, x + p.w(t + sp) + .25 * p.h), [(v, 3, b)]))
        if e is not None and s.bi is False:
            dn.insert(0, (x, [(e, 2, a)]))
        return up, dn

    def fields(s, n, cols, style):
        p, w = s.p, (s.p.x1 - s.p.x0) / cols
        q = [(k, *s.lab(k, w * {"inline": .6, "tab": .4, "right": .55, "below": .92}[style])) for k in s.kinds(n)]
        for i in range(0, n, cols):
            up, dn = [], []
            for c, (k, t, e) in enumerate(q[i:i + cols]):
                v, x = (s.fit(k, .9 * w) if R.random() > s.blank else None), p.x0 + c * w
                gap = {"inline": None, "below": None, "tab": x + w * .42, "right": x + w * .95 - p.w(v or "")}[style]
                u, d = s.put(x, t, e, v, gap=gap, below=style == "below"); up += u; dn += d
            p.row(up, p.h * (.8 if style == "below" and R.random() < .5 else 1)); p.nl(.8 if dn else 1)
            if dn:
                p.row(dn); p.nl(1.15)

    def fees(s):
        """費用明細：標籤 → 金額（靠右），最後小計 / 總計；有時分左右兩欄"""
        p, c = s.p, pick(1, 1, 1, 2); w = (p.x1 - p.x0) / c; n = min(R.randint(3, 10) * c, s.nfee())
        if R.random() < .4:
            s.heading()
        cur, xr, cx = None if getattr(s, "post", False) else pick(None, None, None, "$", "NT$" if s.g == "tw" else "USD"), R.uniform(.55, .95), R.uniform(5, 9) * p.h
        for i in range(0, n, c):
            fr = []
            for j in range(c):
                t, e = s.lab("amount", w * (xr - (.3 if cur else .2))); v = s.value("amount"); x = p.x0 + j * w; a, b = p.e(), p.e(); p.links.append([a, b])
                fr.append((x, [(t + pick("", p.sep), 2, a)]))
                if cur:                                     # 幣別自成一欄，在金額左邊
                    v = v.lstrip("NT$£€¥￥₩RMUSDCHF /").strip(); fr.append((min(x + w * xr - cx, x + w * xr - p.w(v) - p.w(cur) - .5 * p.h), [(cur, 3, b)]))
                fr.append((x + w * xr - p.w(v), [(v, 3, b)]))
            p.row(fr); p.nl()
        for t in R.sample(TOT[s.g], R.randint(1, min(2, len(TOT[s.g])))):
            a, b = p.e(), p.e(); p.links.append([a, b]); v = s.value("amount"); p.row([(p.x0 + pick(0, 0, .3) * w, [(t + pick("", p.sep), 2, a)]), (p.x0 + (p.x1 - p.x0) * xr - p.w(v), [(v, 3, b)])], p.h * pick(1, 1, 1.3)); p.nl()

    def nfee(s):
        return 99

    def cols(s):
        n = R.randint(3, 7); return [pick("text", "text", "code", "date", "org", "person")] + R.choices(["amount", "qty", "date", "code", "text", "pct", "amount", "amount"], k=n - 1)

    def grid(s):
        """表格：欄名（一行、兩行或雙語）→ 每一格；合計列的標籤 → 金額"""
        p, ks = s.p, s.cols(); n = len(ks)
        xs = [p.x0 + (p.x1 - p.x0) * v for v in [0.0] + sorted((i + R.uniform(-.2, .2)) / n for i in range(1, n))]
        ids = [p.e() for _ in ks]; W = [(b - a) for a, b in zip(xs, xs[1:] + [p.x1])]; up, dn = [], []
        L = [s.lab(k, w * (.95 if s.bi is not None else 1.7)) for k, w in zip(ks, W)]
        for x, (t, e), i, w in zip(xs, L, ids, W):
            if e is not None and s.bi is False:
                up.append((x, [(t, 2, i)])); dn.append((x, [(e, 2, i)]))
            elif e is not None:
                up.append((x, [(t + " " + e, 2, i)]))
            elif p.w(t) > w * .95 or (len(t) > 5 and R.random() < .2):         # 太長 → 折成兩行
                m = len(t) // 2 if s.g in CJK else (t.find(" ", len(t) // 3) if " " in t[len(t) // 3:] else len(t))
                up.append((x, [(t[:m].strip(), 2, i)])); dn.append((x, [(t[m:].strip(), 2, i)]))
            else:
                up.append((x, [(t, 2, i)]))
        p.row(up); p.nl(.75 if dn else 1)
        if dn:
            p.row(dn); p.nl()
        ra = [k in ("amount", "qty") and R.random() < .6 for k in ks]
        for _ in range(R.randint(1, 9)):
            fr = []
            for x, k, i, w, z in zip(xs, ks, ids, W, ra):
                if R.random() < .08:
                    continue
                v = s.fit(k, .95 * w); b = p.e(); p.links.append([i, b]); fr.append((x + (max(0, w * .9 - p.w(v)) if z else 0), [(v, 3, b)]))
            p.row(fr); p.nl(R.uniform(.95, 1.3))
        am = [j for j, k in enumerate(ks) if k == "amount" and j]
        if am and R.random() < .6:
            a = p.e(); fr = [(xs[pick(0, 0, max(0, am[0] - 1))], [(pick(*TOT[s.g]), 2, a)])]
            for j in am:
                b = p.e(); p.links.append([a, b]); fr.append((xs[j], [(s.value("amount"), 3, b)]))
            p.row(fr); p.nl()


    def side(s):
        """左右兩塊各自獨立、同一段高度（帳單常見）：同一列上的文字不屬於同一組"""
        p = s.p; x0, x1, y0 = p.x0, p.x1, p.y; m = x0 + (x1 - x0) * R.uniform(.42, .6); end = []
        for a, b in ((x0, m - 1.5 * p.h), (m, x1)):
            p.x0, p.x1, p.y = a, b, y0 + R.uniform(0, .5) * p.h
            if R.random() < .5:
                s.fields(R.randint(2, 7), 1, pick("inline", "inline", "tab", "right", "below"))
            else:
                s.fees()
            end.append(p.y)
        p.x0, p.x1, p.y = x0, x1, max(end)


def opendoc(lg):
    d = Doc(lg, pick(720, 960, 1280, 1600, 2000)); p = d.p; p.h = p.W / R.uniform(30, 80)
    if R.random() < .8:
        p.text(S.comp() if lg == "tw" else d.comp(), 0, pick("c", "c", "l"), p.h * R.uniform(1, 1.7))
    if R.random() < .75:
        p.text(pick(*C.TITLE[lg].split("|")), 0, pick("c", "c", "l", "r"), p.h * R.uniform(1.1, 1.7))
    if R.random() < .3:
        p.row([(R.uniform(p.x0, p.x1 - 12 * p.h), [(d.date(), 0, p.e())])]); p.nl()        # 沒有標籤的日期
    for _ in range(R.randint(1, 4)):
        r = R.random()
        if r < .46:
            if R.random() < .3:
                d.heading()
            d.fields(R.randint(2, 12), pick(1, 1, 2, 2, 3, 4), pick("inline", "inline", "inline", "tab", "tab", "right", "below", "below"))
        elif r < .62:
            d.fees()
        elif r < .75:
            d.grid()
        elif r < .82:
            d.side()
        elif r < .94:
            d.dec, z = lg not in ("ja", "ko", "tw"), d.dec; d.items(.2); d.dec = z        # 沒有欄名的品項（不是配對）
        else:
            for _ in range(R.randint(1, 3)):
                p.text(pick(*C.THX[lg].split("|")), 0, pick("c", "l"))
        p.nl(R.uniform(.1, 1.2))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000); ap.add_argument("--out", default="D:/p33/extra/synth_open/train.jsonl"); ap.add_argument("--seed", type=int, default=20261225); ap.add_argument("--show", type=int, default=0)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8"); R.seed(a.seed); Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    LG = ["tw"] * 10 + ["en"] * 5 + ["cn", "cn", "de", "fr", "es", "it", "pt", "ja", "ja", "ko"]
    n1 = n2 = 0; K = set()
    with open(a.out, "w", encoding="utf-8") as fo:
        for i in range(a.n):
            lg = R.choice(LG); p = opendoc(lg).p; p.noise = pick(0.0, 0.0, .005, .015, .03)
            r = p.out(f"open_{lg}_{i}"); r["ds"] = "synth_open"
            if not r["lines"]:
                continue
            T = {}
            for q in r["spans"]:
                T[q[5]] = (T[q[5]] + " " if q[5] in T else "") + r["lines"][q[0]]["text"][q[1]:q[2]]
            K |= {T[x] for x, _ in r["links"]}; n1 += len(r["lines"]); n2 += len(r["links"])
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
            if i < a.show:
                print("==", r["id"], r["W"], r["H"]); print([l["text"] for l in r["lines"]]); print([(T[x], T[y]) for x, y in r["links"]])
    print(a.n, "份，平均", round(n1 / a.n, 1), "行、", round(n2 / a.n, 1), "組配對、", len(K), "種標籤 →", a.out)


if __name__ == "__main__":
    main()
