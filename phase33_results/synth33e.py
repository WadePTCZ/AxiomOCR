"""Phase 33（205）：照「單據類型」產生的合成單據 —— 標題、欄位、費用名稱、表格欄名都來自同一種單據（types33：193 種、約 8,000 個標籤），再混 0–40% 的開放詞彙（synth33d）。
為什麼：synth33d 的標籤是從資料庫欄位抽的，不像印在單據上的名稱（「客戶轉換機會」「Webhook」…），同一頁上的標籤彼此也沒有關係；真的單據是成套的。
多加的：勾選框（國內很常見；□ / ■ / ☑ 常被 OCR 讀成 口 / V / 回 …）、折成兩行的長值、整份大多空白的表單。
標註規則 = D:/p33/anno/RULES.md：勾選框 = 群組標籤 → 有勾的選項；沒有勾 / 沒有值 → 只有標籤。
沒有看驗收集。  python -I synth33e.py --n 5000 --out D:/p33/extra/synth_type/train.jsonl [--show 5]"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "webapp"))
import synth33 as S                                        # noqa: E402
import synth33c as C                                       # noqa: E402
import synth33d as D                                       # noqa: E402
import types33                                             # noqa: E402
import types33x as X33                                     # noqa: E402
from synth33 import dig, pick                              # noqa: E402

R, CJK, T = S.R, D.CJK, types33.load(more=True)
for g in X33.T:                                            # types33x 的語言：開放詞彙也用自己的標籤（照型態分）
    C.LOC[g], C.HEAD[g], C.THX[g], C.CAPS[g], D.TOT[g] = X33.LOC[g], X33.HEAD[g], X33.THX[g], X33.CAPS[g], X33.TOT[g]
    C.TITLE[g] = "|".join(t for d in T[g] for t in d["title"][:2]); D.X[g] = {"amount": [t for d in T[g] for t in d["fees"]]}
    for d in T[g]:
        for t, _, k, _ in d["fields"] + d["cols"]:
            D.X[g].setdefault(k, []).extend(t)
    D.X["_opt"][g], D.X["_bi"][g] = X33.TX[g].split("|"), [(t[0], e, k) for d in T[g] for t, e, k, _ in d["fields"] if e]
# 沒有選項的文字欄位印的內容（地名、銀行、方案、狀態…）
TX = {
    "tw": "第一銀行 中山分行|國泰世華銀行|臺灣銀行|玉山銀行 內湖分行|中華郵政|板橋|左營|臺北車站|市政府站|台中|高雄|花蓮|桃園機場|一般|正常|無|詳背面說明|如附件|自用|行政組|業務部|客服中心|總務處|資訊室|研發部|美國|日本|臺灣|辦公用品|電腦維修|文具|會議餐費|教育訓練費|內湖店|信義門市|忠孝停車場|B1停車場|標準方案|4G 599型|吃到飽方案|TOYOTA ALTIS|HONDA CR-V|光陽機車|冷氣不冷|更換機油|第2廳|A館|國際會議廳|普通|特別座|一樓大廳|線上付款|已繳清|待補件|台北市立美術館|玻璃纖維|不鏽鋼|白色|黑色|L號|常溫保存|每日三次飯後服用|頭痛|感冒|普拿疼錠500mg|維他命C|高級中學|碩士班二年級|資訊工程學系|英文初級班|鋼琴|游泳|本會專戶|社會福利|清寒助學|中山路一段|鋼筋混凝土造|商業區|住宅用",
    "en": "Main Branch|First National Bank|Central Station|Terminal 2|N/A|Standard|Online|As per attached|Good|Marketing|Human Resources|Downtown|Blue|Black|White|New York|London|Paris|Chicago|Singapore|Kuala Lumpur|Annual Meeting|Business|Basic Plan|Unlimited 5G|Toyota Corolla|Ford Focus|100% Cotton|Stainless Steel|Keep refrigerated|None|Economy|Hall B|North Stand|Zone 3|Physics|Computer Science|Grade 5|Amoxicillin 500mg|Take one tablet daily|Oil change|Brake noise|Office supplies|Client visit|Sea freight|Hong Kong|Rotterdam|Los Angeles|USA|Germany|China|Made to order|Conference room|The Lion King|Science Museum|General admission|West Wing|Hamilton|Residential|Commercial",
    "cn": "中国工商银行北京分行|招商银行|建设银行|北京南|上海虹桥|广州东|杭州|深圳|无|正常|普通|详见附件|办公用品|差旅费|会议费|销售部|财务部|人事部|技术部|居民用电|家庭套餐|白色|黑色|均码|棉100%|不锈钢|常温保存|内科|骨科|城镇职工|阿莫西林胶囊|感冒灵颗粒|二号厅|成人票|东门|一楼|微信|支付宝|自提|送货上门|食品|服装|货款|工资|房租|往来款|本科|计算机科学|汉族|中国|河北省",
    "ja": "みずほ銀行|三菱UFJ銀行 新宿支店|東京|新大阪|博多|京都|札幌|なし|普通|本店|渋谷店|営業部|総務部|一般|大ホール|第1会議室|文房具|交通費|会議費|出張|打合せ|内科|外来|食後|1日3回|白|黒|綿100%|ステンレス|直射日光を避け常温で保存|中国|日本|個人|家庭用|自家用|北口|南口|1階|自由席|当日|書籍|菓子|雑貨|別紙の通り|特になし|国立美術館|小麦粉、砂糖、食塩",
    "ko": "국민은행|신한은행 강남지점|서울|부산|대전|동대구|없음|일반|본점|강남점|영업부|총무부|인사팀|사무용품|출장비|회의비|식대|내과|외과|건강보험|흰색|검정|면 100%|스테인리스|실온보관|중국|대한민국|주택용|가정용|1층|제2전시실|대강당|현장구매|온라인|도서|의류|식품|서류|별첨 참조|정상",
    "de": "Sparkasse Berlin|Deutsche Bank|Berlin Hbf|München Hbf|Hamburg|Köln|Frankfurt|keine|Standard|Filiale Mitte|Vertrieb|Einkauf|Büromaterial|Geschäftsreise|Mittagessen|Erwachsene|Saal 3|Parkett|weiß|schwarz|Edelstahl|Baumwolle|DHL Paket|Haushalt|Strom Basis|Normaltarif|siehe Anlage|Deutschland|Österreich",
    "fr": "BNP Paribas|Crédit Agricole|Paris Gare de Lyon|Lyon Part-Dieu|Marseille|Bordeaux|Néant|Standard|Agence Centre|Service commercial|Fournitures|Déplacement|Déjeuner|Plein tarif|Salle 2|Orchestre|blanc|noir|Coton|Inox|Colissimo|Heures creuses|Tarif bleu|Voir annexe|France|Belgique|Appartement|Conférence",
    "es": "Banco Santander|BBVA|Madrid Atocha|Barcelona Sants|Sevilla|Valencia|Ciudad de México|Lima|Ninguna|Normal|Sucursal Centro|Ventas|Material de oficina|Viaje|Comida|Sala 4|Platea|blanco|negro|Algodón|Acero|Doméstica|Ver anexo|España|México|Colombia|Vivienda|Congreso",
    "it": "Intesa Sanpaolo|UniCredit|Roma Termini|Milano Centrale|Firenze S.M.N.|Napoli|Nessuna|Standard|Filiale Centro|Ufficio vendite|Cancelleria|Trasferta|Pranzo|Sala 1|Platea|bianco|nero|Cotone|Acciaio|Domestico residente|Vedi allegato|Italia|Svizzera|Vendita|Conto visione",
    "pt": "Banco do Brasil|Caixa Geral de Depósitos|Lisboa Oriente|Porto Campanhã|São Paulo|Rio de Janeiro|Coimbra|Nenhuma|Normal|Filial Centro|Vendas|Material de escritório|Viagem|Almoço|Sala 2|Plateia|branco|preto|Algodão|Aço|Residencial|Doméstico|Ver anexo|Portugal|Brasil|Venda de mercadoria",
}
UN = {"tw": "度|人|次|公斤|件|天|張|個|kg|m³|坪|點|公里| L|cc", "cn": "个|件|人|度|公斤|kg|张|吨|次|天|m³", "ja": "名|点|個|kg|m³|kWh|回|枚|日|泊|g", "ko": "명|개|매|kg|㎡|kWh|m³|일|회|박"}
TX |= X33.TX
# 勾選符號（有勾, 沒勾）；後半是 OCR 常見的誤讀
TICK = [("☑", "☐"), ("☑", "□"), ("■", "□"), ("■", "□"), ("V", "□"), ("✓", "□"), ("☒", "□"), ("●", "○"), ("(V)", "( )"), ("[X]", "[ ]"), ("✔", ""), ("√", "口"), ("回", "口"), ("V", "口"), ("凶", "口"), ("☑", "口"), ("X", "O"), ("V", "")]


class Doc(D.Doc):
    """同一種單據的欄位、費用、欄名排成佇列，照順序取用；用完或抽中 open 時退回開放詞彙。"""
    def __init__(s, lg, w, ty):
        super().__init__(lg, w)
        s.ty, s.q, s.fq, s.nxt = ty, R.sample(ty["fields"], len(ty["fields"])), R.sample(ty["fees"], len(ty["fees"])), []
        s.bi = R.random() < .6 if any(f[1] for f in ty["fields"]) and R.random() < .75 else None
        if lg in X33.T:
            s.dec = lg not in X33.NODEC; s.post = lg in X33.POST and bool(s.c.strip())
        s.blank, s.open, s.one, s.ing = pick(.03, .06, .06, .35), pick(0, 0, .1, .2, .4), False, False

    def alias(s, t, w):
        c = [x for x in t if x not in s.seen] or t; c = [x for x in c if s.p.w(x) <= w] or [min(c, key=len)]
        x = c[int(len(c) * R.random() ** 1.4)]; s.seen.add(x)
        return x.upper() if s.case and s.g not in CJK else x

    def kinds(s, n):
        s.nxt = [s.q.pop() if s.q and R.random() >= s.open else None for _ in range(n)]
        return [super(Doc, s).kinds(1)[0] if f is None else ("opt", f[3]) if f[3] else f[2] for f in s.nxt]

    def lab(s, k, w=1e9):
        f = s.nxt.pop(0) if s.nxt else None
        if f:
            return s.alias(f[0], w), f[1] if s.bi is not None else None
        if k == "amount" and s.fq and R.random() >= s.open:
            return s.alias([s.fq.pop()], w), None
        return super().lab(k, w)

    def nfee(s):
        return max(2, len(s.fq))

    def cols(s):
        c = s.ty["cols"]
        if not c or R.random() < .1:
            return super().cols()
        s.nxt = [c[j] for j in sorted(R.sample(range(len(c)), R.randint(min(3, len(c)), len(c))))]; s.ing = True
        return [("opt", f[3]) if f[3] else f[2] for f in s.nxt]

    def fit(s, k, w):
        if isinstance(k, tuple):
            return R.choice(k[1])
        v = super().fit(k, w)
        return v if k in ("text", "org", "person", "addr", "qty") or not v.isdigit() or len(v) > 3 else s.value(k)       # 日期、編號放不下時照印（後面的欄會往右推）

    def value(s, k):
        if isinstance(k, tuple):
            return R.choice(k[1])
        if k == "text" and R.random() < .85:
            return pick(*s.it) if s.ing and R.random() < .8 else R.choice(TX[s.g].split("|"))
        if k == "qty" and s.g in UN:
            return pick(str(R.randint(0, 99)), str(R.randint(0, 99)), f"{R.randint(100, 99999):,}", f"{R.uniform(0, 500):.{R.randint(1, 2)}f}") + (R.choice(UN[s.g].split("|")) if R.random() < .55 else "")
        v = super().value(k)
        return v + " " + super().value("time") if k == "date" and len(v) < 13 and R.random() < .15 else v

    def fields(s, n, cols, style):
        s.one = cols == 1 and style in ("inline", "tab"); super().fields(n, cols, style); s.one = False

    def put(s, x, k, e, v, h=None, gap=None, below=False):
        """一欄的版面：長的值有三成折成兩行（同一個值）"""
        if not (s.one and v and len(v) >= 8 and not v[0].isdigit() and R.random() < .3):
            return super().put(x, k, e, v, h, gap, below)
        m = v.rfind(" ", 2, 2 * len(v) // 3) if " " in v[2:2 * len(v) // 3] else int(len(v) * R.uniform(.4, .7))
        up, dn = super().put(x, k, e, v[:m].strip(), h, gap, below); b = s.p.links[-1][1]; q = up[-1]
        xv = q[0] if len(q[1]) == 1 else pick(x, x + s.p.w(q[1][0][0]))
        return up, dn + [(xv, [(v[m:].strip(), 3, b)])]

    def ticks(s):
        """勾選框：群組標籤 → 有勾的選項（一成沒有勾 → 只有標籤；少數沒有群組標籤 → 都不是配對）"""
        p, f = s.p, next((f for f in s.q if f[3]), None)
        if f:
            s.q.remove(f); k, o = s.alias(f[0], 1e9), list(f[3])
        else:
            k, o = pick(*C.CAPS[s.g]).split(":"); k, o = pick(*k.split("|")), o.split("|")
        on, off = pick(*TICK); t = R.randrange(len(o)) if R.random() < .9 else -1; has = R.random() < .92
        a = p.e(); x = p.x0; fr = []
        if has:
            q = k + pick(p.sep, "", ":", "："); fr = [(x, [(q, 2, a)])]; x += p.w(q) + p.h * R.uniform(.3, 2); s.seen.add(k)
        x00, gap, sp = x, R.uniform(.5, 3.5), pick("", "", " ")
        for j, w in enumerate(o):
            b = p.e(); z = (on if j == t else off) + sp; val = j == t and has
            if val:
                p.links.append([a, b])
            if x + p.w(z + w) > p.x1 and fr:               # 放不下 → 換行
                p.row(fr); p.nl(); fr, x = [], x00
            fr.append((x, ([(z, 0, p.e())] if z.strip() else []) + [(w, 3 if val else 0, b)])); x += p.w(z + w) + p.h * gap
        p.row(fr); p.nl()


def typedoc(lg):
    ty = R.choice(T[lg]); d = Doc(lg, pick(500, 720, 960, 1280, 1600, 2000), ty); p = d.p; p.h = p.W / (R.uniform(20, 42) if p.W <= 720 else R.uniform(30, 80)); tw = lg == "tw"
    if R.random() < .75:
        p.text(S.comp() if tw else d.comp(), 0, pick("c", "c", "l"), p.h * R.uniform(1, 1.7))
    if R.random() < .8:
        t = R.choice(ty["title"]); p.text(t, 0, pick("c", "c", "l", "r"), p.h * R.uniform(1.1, 1.7))
    if R.random() < .3:
        p.row([(R.uniform(p.x0, p.x1 - 12 * p.h), [(d.date(), 0, p.e())])]); p.nl()        # 沒有標籤的日期
    z = ["f"] + ["f"] * (R.random() < .55) + ["e"] * (bool(ty["fees"]) and R.random() < .6) + ["g"] * (bool(ty["cols"]) and R.random() < .65) + ["i"] * (not ty["cols"] and R.random() < .12) + ["t"] * (R.random() < .3) + ["s"] * (R.random() < .12) + ["x"] * (R.random() < .3)
    if R.random() < .4:
        R.shuffle(z)
    for c in z:
        if c == "f":
            if R.random() < .15:
                d.heading()
            d.fields(max(1, min(R.randint(2, 14), len(d.q) + 1)), min(pick(1, 1, 2, 2, 3, 4), max(1, int((p.x1 - p.x0) / (9 * p.h)))), pick("inline", "inline", "inline", "tab", "tab", "right", "below", "below"))
        elif c == "e":
            d.fees()
        elif c == "g":
            d.grid(); d.ing = False
        elif c == "s":
            d.side()
        elif c == "t":
            for _ in range(pick(1, 1, 2, 3)):
                d.ticks()
        elif c == "i":
            d.dec, y = lg not in ("ja", "ko", "tw"), d.dec; d.items(.2); d.dec = y
        else:
            for _ in range(R.randint(1, 3)):
                p.text(pick(*C.THX[lg].split("|")), 0, pick("c", "l"))
        p.nl(R.uniform(.1, 1.2))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000); ap.add_argument("--out", default="D:/p33/extra/synth_type/train.jsonl"); ap.add_argument("--seed", type=int, default=20261226); ap.add_argument("--show", type=int, default=0)
    ap.add_argument("--more", action="store_true", help="只產生 types33x 的 11 種語言")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8"); R.seed(a.seed); Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    from trad import to_trad                               # 讀字流程把簡體 / 日文新字體都轉成繁體字形（一個字換一個字，位置不變）→ 合成資料也要一樣
    LG = ["tw"] * 22 + ["en"] * 12 + ["cn"] * 3 + ["ja"] * 3 + ["ko"] * 2 + ["de", "de", "fr", "fr", "es", "it", "pt"]
    if a.more:
        LG = ["pl"] * 4 + ["nl"] * 3 + ["cs", "sv", "da", "nb", "fi", "hu", "tr", "tr", "id", "id", "ro"]
    n = n1 = n2 = 0; K = set()
    with open(a.out, "w", encoding="utf-8") as fo:
        for i in range(a.n):
            lg = R.choice(LG); p = typedoc(lg).p; p.noise = pick(0.0, 0.0, .005, .015, .03)
            r = p.out(f"type_{lg}_{i}"); r["ds"] = "synth_type"
            if not r["lines"]:
                continue
            for l in r["lines"]:
                l["text"] = to_trad(l["text"])
            Q = {}
            for q in r["spans"]:
                Q[q[5]] = (Q[q[5]] + " " if q[5] in Q else "") + r["lines"][q[0]]["text"][q[1]:q[2]]
            K |= {Q[x] for x, _ in r["links"]}; n += 1; n1 += len(r["lines"]); n2 += len(r["links"])
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
            if i < a.show:
                print("==", r["id"], r["W"], r["H"]); print([l["text"] for l in r["lines"]]); print([(Q[x], Q[y]) for x, y in r["links"]])
    print(n, "份，平均", round(n1 / n, 1), "行、", round(n2 / n, 1), "組配對、", len(K), "種標籤 →", a.out)


if __name__ == "__main__":
    main()
