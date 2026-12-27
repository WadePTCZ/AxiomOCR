"""Phase 33（192）：合成的台灣單據（只有文字行 ＋ 框 ＋ 標籤，不畫影像 → 給純文字 ＋ 版面的模型當輔助訓練資料）。
python -I synth33.py --n 3000 --out D:/p33/extra/synth_tw/train.jsonl [--seed 1]
版面來源：公開的格式知識（財政部電子發票證明聯格式、統一發票用紙、收據、車票、簽單的一般樣子）＋ 國內第一、二批（訓練資料）的標籤習慣；沒有看使用者的樣本，也沒有看第三、四批。
做法：每份隨機選一種單據 → 隨機的標籤同義詞、內容、字級、邊界、排法（同一行 / 分欄 / 上下 / 表格）→ 片段依水平空隙（< g 個字高，g 隨機）黏成 OCR 行
     → 雜訊（少冒號、形近字、掉字、漏行、框抖動），模擬 PP-OCR 在手機照片上的樣子。
標籤規則同國內 GT：印出來的標籤 → 值；沒有標籤的日期 / 發票號碼 / 品項行 = other；空欄位沒有連結；表格 = 欄名 → 每一列的值。"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
R = random.Random(1)
SUR = "陳林黃張李王吳劉蔡楊許鄭謝郭洪曾邱廖賴徐周葉蘇莊呂江何蕭羅高潘簡朱鍾彭游詹胡施沈余盧梁趙顏柯翁魏孫戴"
GIV = "怡君雅婷志明家豪淑芬俊宏美玲建宏佳穎宗翰欣怡冠宇詩涵承恩品妤柏翰宜庭子軒郁雯明哲惠如政勳雅雯文彥靜宜國華秀英信宏淑貞智偉麗華"
CO1 = "大新美華台中信東永豐金光福興昌隆泰順利達鼎盛宏遠富邦安和佳樂喜來香滿園禾日月星海山川石木春夏秋冬天地元亨正義仁德吉祥如意全聯統一康是屈臣"
CO2 = ["股份有限公司", "有限公司", "商行", "企業社", "餐飲有限公司", "實業股份有限公司", "便利商店", "超市", "書局", "藥局", "小吃店", "國際股份有限公司", "工程行", "汽車客運股份有限公司", "停車場", "牙醫診所", "醫院", "旅館", "飯店", "文具行", "五金行", "加油站"]
CITY = {"台北市": ["中正區", "大安區", "信義區", "士林區", "中山區", "松山區", "內湖區"], "新北市": ["板橋區", "三重區", "中和區", "新店區", "汐止區", "淡水區"], "桃園市": ["桃園區", "中壢區", "八德區"],
        "台中市": ["西屯區", "北屯區", "南區", "豐原區"], "台南市": ["東區", "永康區", "安平區"], "高雄市": ["左營區", "三民區", "苓雅區", "鳳山區"], "新竹市": ["東區", "北區"], "基隆市": ["仁愛區", "信義區"], "花蓮縣": ["花蓮市"], "宜蘭縣": ["羅東鎮", "宜蘭市"], "彰化縣": ["員林市", "彰化市"]}
ROAD = ["中正路", "中山路", "民生路", "民權東路", "忠孝東路", "和平西路", "復興南路", "光復路", "建國路", "文化路", "成功路", "自由路", "公園路", "三民路", "重慶南路", "南京東路", "信義路", "仁愛路", "博愛街", "北新路"]
ITEM = ["美式咖啡", "拿鐵(大)", "茶葉蛋", "御飯糰", "排骨便當", "雞腿飯", "鮮奶茶", "礦泉水600ml", "影印費", "A4影印紙", "原子筆", "資料夾", "停車費", "住宿費", "餐費", "油品 95無鉛", "車用液化石油氣", "清潔費", "運費", "檢驗費", "維修工資", "碳粉匣", "USB隨身碟 32G",
        "滑鼠", "垃圾袋(大)", "洗衣精", "面紙", "牛肉麵", "水餃", "小籠包", "紅茶", "綠豆湯", "雨傘", "電池AA", "延長線", "掛號費", "部分負擔", "藥品費", "診察費", "書籍", "門票(全票)", "門票(優待)", "會議場地費", "廣告設計", "名片印刷", "電腦耗材", "蛋糕", "生日禮盒", "麵包", "三明治"]
STN = ["南港", "台北", "板橋", "桃園", "新竹", "苗栗", "台中", "彰化", "雲林", "嘉義", "台南", "左營", "高雄", "花蓮", "宜蘭", "羅東", "基隆", "瑞芳", "屏東", "台東"]
ENG = {"南港": "Nangang", "台北": "Taipei", "板橋": "Banqiao", "桃園": "Taoyuan", "新竹": "Hsinchu", "苗栗": "Miaoli", "台中": "Taichung", "彰化": "Changhua", "雲林": "Yunlin", "嘉義": "Chiayi", "台南": "Tainan", "左營": "Zuoying",
       "高雄": "Kaohsiung", "花蓮": "Hualien", "宜蘭": "Yilan", "羅東": "Luodong", "基隆": "Keelung", "瑞芳": "Ruifang", "屏東": "Pingtung", "台東": "Taitung"}
BIG = "零壹貳參肆伍陸柒捌玖"
CONF = {"機": "機幾微", "隨": "隋隨", "證": "訓證登", "總": "總統", "計": "計訃", "額": "額頭", "應": "隨應", "稅": "稅說", "號": "號虢", "統": "統航", "編": "編騙", "員": "員貝", "0": "O08", "1": "I17l", "8": "B83", "5": "S56", "日": "目曰", "期": "期斯",
        "票": "票栗", "聯": "聯騰", "電": "電雷", "話": "話語", "費": "費黃", "國": "國圍", "請": "請諸", "銷": "銷鎖", "賣": "賣買", "收": "收牧", "找": "找我", "價": "價債", "座": "座痤", "車": "車軍", "時": "時峙", "間": "間問", "D": "O0", "6": "68", "9": "9g"}


def dig(n):
    return "".join(R.choice("0123456789") for _ in range(n))


def money(lo=1, hi=5000):
    v = R.randint(lo, hi) if R.random() < 0.7 else R.randint(lo, hi) * 10
    return v


def fm(v, st):
    """金額的寫法（同一份單據同一種）。"""
    s = f"{v:,}" if st["comma"] else str(v)
    return st["cur"] + s + st["suf"]


def mst():
    return {"comma": R.random() < 0.6, "cur": R.choice(["", "", "$", "$", "NT$", "NT$ ", "NT "]), "suf": R.choice(["", "", "", "元", ".00", " TX"])}


def ymd():
    y, m, d = R.randint(2008, 2026), R.randint(1, 12), R.randint(1, 28)
    return y, m, d


def date(roc=None):
    y, m, d = ymd()
    roc = R.random() < 0.35 if roc is None else roc
    yy = y - 1911 if roc else y
    return R.choice([f"{yy}/{m:02d}/{d:02d}", f"{yy}-{m:02d}-{d:02d}", f"{yy}.{m:02d}.{d:02d}", f"{yy}年{m:02d}月{d:02d}日", f"{yy}年{m}月{d}日", f"{yy}/{m}/{d}"])


def tm():
    s = f"{R.randint(0, 23):02d}:{R.randint(0, 59):02d}"
    return s + (f":{R.randint(0, 59):02d}" if R.random() < 0.6 else "")


def name():
    n = R.choice(SUR) + "".join(R.choice(GIV) for _ in range(2))
    return n[0] + R.choice("○*O") + n[2] if R.random() < 0.15 else n


def comp():
    return "".join(R.sample(CO1, R.choice([2, 2, 3, 4]))) + R.choice(CO2)


def addr():
    c = R.choice(list(CITY)); s = c + R.choice(CITY[c]) + R.choice(ROAD)
    if R.random() < 0.4:
        s += R.choice("一二三四五") + "段"
    s += f"{R.randint(1, 499)}號"
    return s + (f"{R.randint(1, 15)}樓" + (f"之{R.randint(1, 9)}" if R.random() < 0.3 else "") if R.random() < 0.5 else "")


def tel():
    a = R.choice(["02", "03", "04", "05", "06", "07", "08"])
    return R.choice([f"({a}){dig(4)}-{dig(4)}", f"{a}-{dig(8)}", f"{a}-{dig(4)}-{dig(4)}", f"{a}{dig(8)}", f"0800-{dig(3)}-{dig(3)}", f"09{dig(2)}-{dig(3)}-{dig(3)}"])


def big(v):
    u, s, out = ["", "拾", "佰", "仟", "萬", "拾", "佰", "仟"], str(v), ""
    for i, c in enumerate(s):
        out += BIG[int(c)] + u[len(s) - 1 - i]
    return out + R.choice(["元整", "圓整", "元"])


def cw(c):
    return 1.0 if ord(c) > 0x2e7f else 0.52


class Page:
    def __init__(s, w=None, h=None):
        s.W = w or R.choice([500, 720, 960, 1080, 1280, 1600])
        s.h = h or s.W / R.uniform(20, 42)
        s.y = s.h * R.uniform(1, 4)
        s.x0, s.x1 = s.W * R.uniform(0.03, 0.12), s.W * R.uniform(0.86, 0.98)
        s.g = R.uniform(0.7, 1.7)                          # 空隙 < g 個字高 → OCR 黏成一行
        s.lead = R.uniform(1.25, 2.1)
        s.sep = R.choice(["：", ":", ":", "：", " ", "", ": "])
        s.lines, s.links, s.n = [], [], 0
        s.m = mst()

    def e(s):
        s.n += 1
        return s.n - 1

    def w(s, t, h=None):
        return sum(map(cw, t)) * (h or s.h)

    def row(s, frags, h=None, dy=0.0):
        """frags = [(x, [(文字, 角色, 實體)…])]：同一個基線上的片段 → 依空隙黏成 OCR 行。"""
        h = h or s.h
        cur = None
        for x, parts in sorted(frags, key=lambda f: f[0]):
            t = "".join(p[0] for p in parts)
            if not t.strip():
                continue
            if cur and x - cur["x1"] < s.g * h:
                sp = " " if x - cur["x1"] > 0.35 * h and R.random() < 0.7 else ""
                cur["parts"] += [(sp, None, None)] + parts
                cur["x1"] = max(cur["x1"], x) + s.w(t, h)
            else:
                cur = {"x0": x, "x1": x + s.w(t, h), "parts": list(parts), "y": s.y + dy, "h": h}
                s.lines.append(cur)

    def nl(s, k=1.0, h=None):
        s.y += (h or s.h) * s.lead * k

    def text(s, t, role=0, align="c", h=None):
        h = h or s.h
        w = s.w(t, h)
        x = {"c": (s.x0 + s.x1 - w) / 2, "l": s.x0, "r": s.x1 - w}[align]
        s.row([(max(2, x), [(t, role, s.e())])], h); s.nl(h=h)

    def kv(s, k, v, sep=None):
        """→ 行內的片段：「key：值」（值空 = 只有 key）。"""
        a = s.e()
        sep = s.sep if sep is None else sep
        if v in (None, ""):
            return [(k + sep, 2, a)]
        b = s.e(); s.links.append([a, b])
        return [(k + sep, 2, a), (str(v), 3, b)]

    def kvs(s, items, cols=1, style=None):
        """一串 key → 值：inline（同一行）、tab（值對齊在右邊的欄）、right（值靠右）、below（值在下一行）。"""
        style = style or R.choice(["inline"] * 4 + ["tab", "tab", "right", "below"])
        cw_ = (s.x1 - s.x0) / cols
        for i in range(0, len(items), cols):
            fr, fr2 = [], []
            for c, (k, v) in enumerate(items[i:i + cols]):
                x = s.x0 + c * cw_
                if style == "inline" or v in (None, ""):
                    fr.append((x, s.kv(k, v)))
                else:
                    p = s.kv(k, v)
                    vx = x + cw_ * 0.42 if style == "tab" else x + cw_ * 0.96 - s.w(str(v))
                    if style == "below":
                        fr.append((x, [p[0]])); fr2.append((x + R.uniform(0, 0.6) * s.h, [p[1]]))
                    else:
                        fr.append((x, [p[0]])); fr.append((max(vx, x + s.w(p[0][0]) + 0.2 * s.h), [p[1]]))
            s.row(fr); s.nl()
            if fr2:
                s.row(fr2); s.nl(1.1)

    def table(s, heads, rows, xs=None):
        """欄名列 ＋ 內容列；空格子不輸出。欄名 → 每一列的值。"""
        n = len(heads)
        if xs is None:
            a = [0.0] + sorted(R.uniform(0.42, 0.62) + (0.95 - 0.55) * i / max(1, n - 1) for i in range(n - 1))
            xs = [s.x0 + (s.x1 - s.x0) * v for v in a]
        ids = [s.e() for _ in heads]
        s.row([(x, [(h, 2, i)]) for x, h, i in zip(xs, heads, ids)]); s.nl()
        for r in rows:
            fr = []
            for c, v in enumerate(r):
                if v in (None, ""):
                    continue
                b = s.e(); s.links.append([ids[c], b]); fr.append((xs[c], [(str(v), 3, b)]))
            s.row(fr, dy=R.uniform(-0.1, 0.1) * s.h); s.nl(R.uniform(0.9, 1.1))

    def out(s, did):
        lines, spans, seen = [], [], set()
        H = int(s.y + 3 * s.h)
        for q in sorted(s.lines, key=lambda q: (round(q["y"] / (0.6 * s.h)), q["x0"])):
            need = any(p[1] in (2, 3) for p in q["parts"])
            if R.random() < (0.01 if need else 0.04):      # 漏行
                continue
            t, own = "", []
            for txt, role, ent in q["parts"]:
                for ch in txt:
                    r = R.random()
                    if r < s.noise * 0.25 and len(txt) > 2:   # 掉字
                        continue
                    if r < s.noise and ch in CONF:
                        ch = R.choice(CONF[ch])
                    if ch in ":：" and R.random() < 0.06:
                        continue
                    t += ch; own.append((role, ent))
            if not t.strip():
                continue
            h = q["h"]
            j = lambda k: R.gauss(0, k) * h                # noqa: E731
            box = [max(0, q["x0"] + j(.08)), max(0, q["y"] + j(.06)), min(s.W, q["x1"] + j(.12)), min(H, q["y"] + h * 1.05 + j(.06))]
            if box[2] - box[0] < 3:
                continue
            li = len(lines)
            lines.append({"text": t, "box": [round(v, 1) for v in box]})
            k = 0
            while k < len(t):
                if own[k][1] is None or t[k].isspace():
                    k += 1
                    continue
                z = k
                while z < len(t) and own[z][1] == own[k][1]:
                    z += 1
                e = k + len(t[k:z].rstrip())
                spans.append([li, k, e, own[k][0], -100, own[k][1]]); seen.add(own[k][1])
                k = z
        return {"ds": "synth_tw", "split": "train", "id": did, "doc": did, "page": 0, "crop": None, "image": "", "W": int(s.W), "H": H, "lines": lines, "spans": spans,
                "links": [l for l in s.links if l[0] in seen and l[1] in seen], "ign": [], "has": {"role": True, "field": False, "link": True, "row": False}, "full": True}


def pick(*a):
    return R.choice(a)


def period():
    y, m = R.randint(100, 115), R.choice([1, 3, 5, 7, 9, 11])
    return pick(f"{y}年{m:02d}-{m + 1:02d}月", f"{y}年{m}-{m + 1}月份", f"中華民國{y}年{m}-{m + 1}月份", f"中華民國{y}年{m}、{m + 1}月份")


def inv():
    a = "".join(R.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(2))
    return a + pick("-", "", " ") + dig(8)


NOTE = ["退貨時請攜帶電子發票證明聯", "退換貨時請攜帶電子發票證明聯及交易明細資料辦理，謝謝您的合作", "謝謝光臨", "歡迎再度光臨", "以下空白", "本發票如有塗改視為無效", "請妥善保管", "營業時間 10:00~22:00", "統一發票專用章", "營業人蓋用統一發票專用章", "7日內憑發票退換貨",
        "檢舉不法逃漏稅，請寫真實姓名地址，寄營業人所在地稽徵機關。", "www." + "shop" + ".com.tw", "會員集點活動進行中", "本收據僅供參考"]


def machine(p):
    """店 / 機 / 序 / 員 / 頁 的一排短標籤。"""
    ks = [(pick("店", "店號", "門市", "店別", "店名"), pick(dig(3), dig(6), "".join(R.sample(CO1, 2)) + "店")), (pick("機", "機號", "机", "POS", "M", "機台"), pick(dig(2), dig(1), "V" + dig(5))),
          (pick("序", "序號", "交易序號", "單號", "NO", "SN"), pick(dig(4), dig(6), dig(8))), (pick("員", "收銀員", "OP", "營業員", "櫃員", "服務人員"), pick(dig(4), dig(6), name())), (pick("頁", "頁次", "桌號", "人數"), dig(1)), (pick("時間", "交易時間"), tm())]
    ks = R.sample(ks, R.randint(2, 5))
    if R.random() < 0.65:                                  # 全部擠在一兩行
        x, fr = p.x0, []
        for k, v in ks:
            f = p.kv(k, v)
            t = "".join(a[0] for a in f)
            if x + p.w(t) > p.x1:
                p.row(fr); p.nl(); x, fr = p.x0, []
            fr.append((x, f)); x += p.w(t) + p.h * R.uniform(0.2, 1.6)
        p.row(fr); p.nl()
    else:
        p.kvs(ks, cols=pick(1, 2), style="inline")


def items(p, heads=None, n=None):
    n = n or R.randint(1, 6)
    tot, rows = 0, []
    for _ in range(n):
        q, u = R.choice([1, 1, 1, 2, 3, 5, 10]), money(5, 900)
        tot += q * u; rows.append((R.choice(ITEM), q, u, q * u))
    if heads is None and R.random() < 0.55:                # 沒有欄名的品項行
        for nm, q, u, a in rows:
            r = R.random()
            if r < 0.5:
                p.row([(p.x0, [(nm, 0, p.e())]), (p.x1 - p.w(str(a) + " TX"), [(f"{a}" + pick("", "TX", " TX", "T"), 0, p.e())])]); p.nl()
            else:
                p.row([(p.x0, [(nm, 0, p.e())])]); p.nl()
                p.row([(p.x0 + 2 * p.h, [(f"{pick('$', '@', '')}{u}", 0, p.e())]), (p.x0 + (p.x1 - p.x0) * .5, [(f"{pick('x', '*', '×')}{q}", 0, p.e())]), (p.x1 - p.w(str(a) + "TX"), [(f"{a}TX", 0, p.e())])]); p.nl()
        return tot
    H = heads or [pick("品名", "品項", "商品名稱", "項目", "品名/規格", "摘要", "名稱", "Item 品名"), pick("數量", "數量", "Qty", "數"), pick("單價", "單價", "價格"), pick("金額", "小計", "總價", "金額", "Amount 金額")]
    ks = [0, 1, 2, 3] if R.random() < 0.7 else [0] + sorted(R.sample([1, 2, 3], R.choice([1, 2])))
    unit = pick("", "", "", "個", "份", "台")
    p.table([H[k] for k in ks], [[(r[0], f"{r[1]}{unit}", f"{r[2]:,}" if p.m["comma"] else r[2], fm(r[3], p.m) if R.random() < 0.3 else (f"{r[3]:,}" if p.m["comma"] else r[3]))[k] for k in ks] for r in rows])
    return tot


def totals(p, tot):
    m, ks = p.m, []
    if R.random() < 0.4:
        ks.append((pick("小計", "合計金額", "商品小計", "SUBTOTAL", "銷售額", "應稅銷售額"), fm(tot, m)))
    if R.random() < 0.35:
        ks.append((pick("折扣", "折讓", "優惠折抵"), fm(R.choice([0, 0, 5, 10, 50]), m)))
    if R.random() < 0.3:
        ks.append((pick("稅額", "營業稅", "TAX"), fm(round(tot * .05), m)))
    ks.append((pick("總計", "合計", "總額", "應收金額", "應收", "TOTAL", "發票金額", "消費金額", f"{R.randint(1, 9)}項合計", "金額合計", "實付金額"), fm(tot, m)))
    if R.random() < 0.3:
        ks.append((pick("共", "件數", "總數量", "品項數"), f"{R.randint(1, 9)}" + pick("項", " 項", "件", "")))
    pay = tot + R.choice([0, 10, 50, 100, 500])
    if R.random() < 0.7:
        ks += [(pick("現金", "付現", "收現", "CASH", "實收", "收款", "信用卡", "悠遊卡"), fm(pay, m)), (pick("找零", "找錢", "CHANGE", "找回"), fm(pay - tot, m))]
    if R.random() < 0.2:
        ks.append((pick("課稅別", "稅別"), pick("應稅", "TX", "應稅5%")))
    p.kvs(ks, cols=1, style=R.choice(["inline", "right", "right", "tab", "inline"]))


def notes(p, k=2):
    for _ in range(R.randint(0, k)):
        p.text(R.choice(NOTE), 0, pick("c", "l"), p.h * R.uniform(0.7, 1))


def einvoice():
    p = Page(R.choice([500, 500, 720, 960]))
    p.text(comp(), 1, h=p.h * R.uniform(1, 1.7))
    if R.random() < 0.85:
        p.text(pick("電子發票證明聯", "電子發票證明聯", "電子發票證明聯補印"), 1, h=p.h * R.uniform(1.1, 1.8))
    p.text(period(), 0, h=p.h * R.uniform(1.1, 1.8)); p.text(inv(), 0, h=p.h * R.uniform(1.1, 1.8))
    fr = [(p.x0, [(f"{R.randint(2013, 2026)}-{R.randint(1, 12):02d}-{R.randint(1, 28):02d} {tm()}", 0, p.e())])]
    if R.random() < 0.5:
        fr.append((p.x0 + p.w(fr[0][1][0][0]) + p.h * R.uniform(.3, 2), p.kv("格式", "25", pick(" ", ":", ""))))
    p.row(fr); p.nl()
    tot = money(10, 3000)
    a, b = (pick("隨機碼", "隨機碼"), dig(4)), (pick("總計", "總計", "總計"), fm(tot, p.m))
    c, d = (pick("賣方", "賣方", "賣方統編"), dig(8)), (pick("買方", "買方", "買方統編"), dig(8) if R.random() < 0.9 else None)
    seq = [a, b, c] + ([d] if R.random() < 0.4 else [])
    if R.random() < 0.7:
        p.kvs(seq, cols=2, style="inline")
    else:
        p.kvs(seq, cols=1, style="inline")
    if R.random() < 0.8:
        machine(p)
    notes(p)
    if R.random() < 0.6:                                   # 交易明細
        p.nl(R.uniform(.5, 2)); p.text(pick("交易明細", "銷貨明細", "消費明細", "交易明細表"), 1)
        if R.random() < 0.5:
            p.kvs(R.sample([(pick("日期", "交易日期"), date(False)), (pick("時間", "交易時間"), tm()), ("營業人統編", dig(8)), (pick("TEL", "電話", "Tel"), tel()), ("統編", dig(8)), (pick("地址", "店址"), addr())], R.randint(1, 4)), 1, "inline")
        t = items(p); totals(p, t)
        notes(p, 1)
    return p


def posinvoice():
    p = Page(R.choice([500, 720, 960, 1280]))
    if R.random() < 0.5:
        p.text(comp(), 1, h=p.h * R.uniform(1, 1.6))
    for t in R.sample([period(), pick("收銀機統一發票", "統一發票(收銀機)", "二聯式收銀機統一發票"), pick("(收執聯)", "收執聯"), inv()], R.randint(2, 4)):
        p.text(t, 1 if "發票" in t else 0)
    p.text(comp(), 0)
    ks = [(pick("統編", "NO.", "NO", "統一編號", "營業人統編", "No"), dig(8)), (pick("TEL", "電話", "Tel", "T"), tel())]
    if R.random() < 0.6:
        p.kvs(ks[:R.randint(1, 2)], pick(1, 2), "inline")
    else:
        p.text(dig(8), 0, "l"); p.text(tel(), 0, "l")
    p.text(addr(), 0, "l")
    if R.random() < 0.5:
        p.row([(p.x0, [(date(), 0, p.e())]), (p.x0 + (p.x1 - p.x0) * R.uniform(.4, .6), [(tm(), 0, p.e())])]); p.nl()
    else:
        p.kvs([(pick("日期", "發票日期", "交易日期"), date() + pick("", " " + tm()))], 1, "inline")
    machine(p)
    if R.random() < 0.3:
        p.kvs([(pick("統編", "買受人統編", "統一編號", "客戶統編"), None)], 1, "inline")
    t = items(p); totals(p, t)
    if R.random() < 0.4:
        p.kvs([("國稅局全國免費服務專線", "0800-000-321"), ("檢舉貪瀆不法信箱", f"{R.choice(list(CITY))[:2]}郵政{R.randint(1, 9)}-{R.randint(1, 99)}號信箱")], 1, "inline")
    notes(p)
    return p


def paper():
    """二聯 / 三聯式手開統一發票、免用統一發票收據。"""
    free = R.random() < 0.45
    p = Page(R.choice([960, 1280, 1600]))
    if free:
        p.text(pick("免用統一發票收據", "收據", "免用統一發票收據 (收執聯)", "估價單", "收 據"), 1, h=p.h * R.uniform(1.4, 2.2))
        if R.random() < 0.5:
            p.kvs([(pick("NO.", "編號", "No"), dig(6))], 1, "inline")
    else:
        p.text(inv(), 0, pick("l", "c", "r"), p.h * 1.3); p.text(pick("統一發票（三聯式）", "統一發票(二聯式)", "統一發票", "統 一 發 票"), 1, h=p.h * 1.6); p.text(period(), 0)
    y, m, d = ymd()
    ks = [(pick("買受人", "買 受 人", "客戶名稱", "寶號", "台照"), pick(comp(), comp(), name(), None)), (pick("統一編號", "統編", "買受人統一編號"), pick(dig(8), dig(8), None)), (pick("地址", "地 址", "住址"), pick(addr(), None, None))]
    dt = pick(f"中華民國 {y - 1911} 年 {m} 月 {d} 日", f"中華民國{y - 1911}年{m}月{d}日")
    if R.random() < 0.5:
        p.kvs(ks[:R.randint(1, 3)], 1, pick("inline", "tab")); p.text(dt, 0, pick("r", "c"))
    else:
        k = p.kv(*ks[0])
        p.row([(p.x0, k), (p.x1 - p.w(dt), [(dt, 0, p.e())])]); p.nl(); p.kvs(ks[1:R.randint(1, 3)], 1, "inline")
    t = items(p, [pick("品名", "品 名", "品名及規格", "摘要"), pick("數量", "數 量"), pick("單價", "單 價"), pick("金額", "金 額", "總價", "總 價")], R.randint(1, 4))
    if free:
        p.kvs([(pick("合計新台幣", "合計", "總計新台幣", "合計 NT$", "總 計"), pick(f"{t:,}", big(t), fm(t, p.m)))], 1, pick("inline", "tab"))
    else:
        tax = round(t * .05)
        p.kvs([(pick("銷售額合計", "銷售額"), f"{t:,}")], 1, "tab")
        x = p.x0; mk = R.choice(["應稅", "應稅", "應稅", "零稅率", "免稅"])
        fr = [(x, p.kv(pick("營業稅", "營 業 稅"), None, ""))]; x += p.h * 5
        for o in ("應稅", "零稅率", "免稅"):
            fr.append((x, p.kv(o, pick("V", "✓", "v") if o == mk and R.random() < .8 else None, "")))
            x += p.w(o) + p.h * R.uniform(1, 3)
        p.row(fr); p.nl()
        p.kvs([("總計", f"{t + tax:,}")], 1, "tab")
        p.kvs([(pick("總計新臺幣(中文大寫)", "總計新台幣（中文大寫）", "總計新臺幣"), big(t + tax))], 1, pick("inline", "tab", "below"))
    if R.random() < 0.7:                                   # 店章
        p.text(comp(), 0, "r")
        s = [("統一編號", dig(8)), (pick("負責人", "負責人", "經手人"), name()), (pick("電話", "TEL"), tel()), (pick("地址", "店址"), addr())]
        x = p.x0 + (p.x1 - p.x0) * R.uniform(.35, .6)
        for k, v in R.sample(s, R.randint(1, 4)):
            p.row([(x, p.kv(k, v, pick("：", ":", "")))]); p.nl(.9)
    notes(p, 1)
    return p


def ticket():
    p = Page(R.choice([500, 960, 1280, 1920]), None)
    p.h = p.W / R.uniform(22, 34)
    a, b = R.sample(STN, 2)
    bi = R.random() < 0.7
    sp = pick(" ", "", "/", " ")
    K = lambda z, e: z + sp + e if bi else z               # noqa: E731
    if R.random() < 0.7:
        p.text(pick("單程票", "搭乘證明", "購票證明", "去回票", "台灣高鐵", "臺灣鐵路局", "計程車乘車證明", "電子車票證明"), 1, pick("l", "c"))
    dt = date(False)
    if R.random() < 0.5:
        p.text(dt, 0, "l")
    else:
        p.kvs([(K(pick("日期", "乘車日期", "搭乘日期"), "Date"), dt)], 1, "inline")
    x2 = p.x0 + (p.x1 - p.x0) * R.uniform(.4, .6)
    ta, tb = tm()[:5], tm()[:5]
    p.row([(p.x0, [(a + pick("", " ") + ta, 0, p.e())]), (x2, [(b + pick("", " ") + tb, 0, p.e())])], p.h * 1.4); p.nl(1.3)
    if bi:
        p.row([(p.x0, [(ENG[a], 0, p.e())]), (x2, [(ENG[b], 0, p.e())])]); p.nl()
    car, seat = str(R.randint(1, 12)), f"{R.randint(1, 20)}{R.choice('ABCDE')}"
    ks = [(K(pick("車次", "車次"), "Train"), dig(3)), (K("車廂", "Car"), car), (K("座位", "Seat"), seat), (K(pick("票價", "金額"), "Fare"), fm(money(50, 2500), p.m)), (K("乘客", "PSGR"), str(R.randint(1, 5))),
          (K(pick("購票日期", "發售日期"), "Purchasing Date"), date(False)), (K("票號", "Ticket No."), f"{dig(2)}-{dig(1)}-{dig(2)}-{dig(1)}-{dig(3)}-{dig(4)}"), (pick("車號", "車牌號碼", "車牌"), pick("TDA", "AKL", "BBC") + "-" + dig(4)),
          (pick("上車時間", "進場時間", "起"), date(False) + " " + tm()), (pick("下車時間", "出場時間", "迄"), date(False) + " " + tm()), (pick("里程", "公里數"), f"{R.randint(1, 60)}.{dig(1)}" + pick("公里", "km", "")), ("司機", name())]
    R.shuffle(ks)
    p.kvs(ks[:R.randint(2, 7)], pick(1, 2, 3), pick("inline", "inline", "below", "tab"))
    if R.random() < 0.4:                                   # 值在前、標籤在後：2021/11/27發行
        i, j = p.e(), p.e(); p.links.append([j, i])
        p.row([(p.x0, [(date(False), 3, i), (pick("發行", "發行"), 2, j)])]); p.nl()
    if R.random() < 0.4:
        p.text(pick("限乘自由座車廂", "請於乘車前確認車次及座位", "本證明僅供報銷使用", "NT$ 1490 現金", "標準廂 Std. Car"), 0, "l")
    return p


LISTS = {
    "slip": (["簽帳單", "信用卡簽單", "刷卡簽單 (持卡人存根聯)", "交易明細表", "自動櫃員機交易明細表"],
             [("商店代號", lambda: dig(13)), ("端末機代號", lambda: dig(8)), ("卡別", lambda: pick("VISA", "MASTER", "JCB", "UCARD")), ("卡號", lambda: f"****-****-****-{dig(4)}"), ("有效期", lambda: "**/**"), ("交易類別", lambda: pick("銷售", "退貨", "一般交易")),
              ("批次號碼", lambda: dig(6)), ("調閱編號", lambda: dig(6)), ("授權碼", lambda: dig(6)), ("日期/時間", lambda: date(False) + " " + tm()), ("交易金額", lambda: f"NT$ {money():,}"), ("總計", lambda: f"${money():,}"), ("序號", lambda: dig(12)),
              ("機號 ATM No.", lambda: dig(4)), ("交易序號 TX No.", lambda: dig(6)), ("手續費 Fee", lambda: str(R.choice([0, 5, 15]))), ("帳戶餘額 Account Balance", lambda: f"{money(100, 99999):,}.00"), ("發卡行代號 Issue Bank ID", lambda: dig(3)), ("訊息代號 Msg Code", lambda: dig(4))]),
    "med": (["門診醫療費用收據", "醫療費用收據", "門診收據", "急診醫療費用收據"],
            [("姓名", name), ("病歷號碼", lambda: dig(7)), ("就醫日期", date), ("就診日期", date), ("科別", lambda: pick("內科", "家醫科", "牙科", "眼科", "骨科", "耳鼻喉科")), ("身份別", lambda: pick("健保", "自費", "健保 C10")), ("就醫序號", lambda: dig(4)), ("醫師", name), ("性別", lambda: pick("男", "女")),
             ("收據編號", lambda: "FH" + dig(8)), ("領藥號", lambda: dig(4)), ("應收金額", lambda: str(money())), ("實收金額", lambda: str(money())), ("掛號費", lambda: str(R.choice([50, 100, 150]))), ("部分負擔", lambda: str(R.choice([50, 80, 100, 210]))), ("列印日期", lambda: date() + " " + tm()), ("健保點數", lambda: str(money())), ("收費員", name)]),
    "bill": (["電費通知及收據", "水費通知單", "電信費用帳單", "瓦斯費收據", "繳費通知單", "管理費繳款單", "學雜費繳費收據"],
             [("用戶名稱", lambda: pick(name(), comp())), ("用戶編號", lambda: dig(11)), ("電號", lambda: f"{dig(2)}-{dig(2)}-{dig(4)}-{dig(2)}-{dig(1)}"), ("水號", lambda: f"{dig(2)}-{dig(5)}{dig(4)}-{dig(1)}"), ("計費期間", lambda: date(True) + "~" + date(True)), ("繳費期限", date), ("應繳總金額", lambda: f"{money():,}元"), ("本期度數", lambda: dig(3)),
              ("本期指數", lambda: dig(5)), ("上期指數", lambda: dig(5)), ("用電度數", lambda: dig(3)), ("用電地址", addr), ("用水地址", addr), ("帳單月份", lambda: f"{R.randint(100, 115)}年{R.randint(1, 12)}月"), ("流動電費", lambda: f"{money():,}.0"), ("營業稅", lambda: str(money(1, 90))), ("繳款人", name), ("學號", lambda: dig(9)), ("班級", lambda: f"資工{R.choice('一二三四')}{R.choice('甲乙')}"),
              ("代收機構", lambda: pick("統一超商", "全家", "郵局")), ("銷帳編號", lambda: dig(14)), ("戶名", lambda: pick(name(), comp())), ("下次抄表日", date)]),
    "gov": (["自行收納款項統一收據", "規費收據", "繳款書", "收據", "領據", "捐款收據", "郵政匯票收據", "掛號函件收據"],
            [("繳款人", lambda: pick(name(), comp())), ("繳納人", name), ("事由", lambda: pick("報名費", "場地使用費", "資料使用費", "影印費", "證照費", "罰鍰")), ("金額", lambda: f"新台幣{big(money())}"), ("收費項目", lambda: pick("謄本費", "規費", "停車費")), ("收據號碼", lambda: dig(8)), ("收入科目", lambda: pick("規費收入", "雜項收入")), ("經手人", name), ("主辦會計", name),
             ("機關首長", name), ("出納", name), ("備註", lambda: pick("現金", "匯款", "第1聯收據")), ("開立日期", date), ("統一編號", lambda: dig(8)), ("件數", lambda: str(R.randint(1, 9))), ("重量", lambda: f"{R.randint(10, 900)}公克"), ("郵資", lambda: str(money(5, 200))), ("寄件人", name), ("收件人", name), ("地址", addr), ("電話", tel), ("列印時間", lambda: date(True) + "/" + tm())]),
    "form": (["請購單", "出貨單", "訂購單", "報名表", "維修單", "估價單", "送貨單", "支出憑證黏存單", "差旅費報告表", "住宿收據", "租車契約"],
             [("客戶名稱", comp), ("公司名稱", comp), ("聯絡人", name), ("聯絡電話", tel), ("傳真", tel), ("統一編號", lambda: dig(8)), ("訂單編號", lambda: "PO" + dig(8)), ("單號", lambda: dig(10)), ("出貨日期", date), ("交貨日期", date), ("付款方式", lambda: pick("現金", "匯款", "月結30天", "信用卡")), ("送貨地址", addr), ("業務", name), ("備註", lambda: pick("急件", "請於上午送達", "含稅")),
              ("姓名", name), ("單位", lambda: pick("總務處", "人事室", "研發處", "資訊中心")), ("職稱", lambda: pick("助理", "組長", "教授", "專員")), ("用途說明", lambda: R.choice(ITEM)), ("預算科目", lambda: pick("業務費", "設備費", "材料費")), ("金額", lambda: f"{money():,}"), ("房號", lambda: dig(3)), ("入住日期", date), ("退房日期", date), ("E-mail", lambda: f"user{dig(3)}@example.com"), ("生日", date), ("製單", name), ("核准", name), ("規格", lambda: f"{dig(2)}x{dig(2)}cm")])}


def listdoc():
    kind = R.choice(list(LISTS))
    ti, ks = LISTS[kind]
    p = Page(R.choice([500, 720] if kind == "slip" else [960, 1280, 1600]))
    if R.random() < 0.7:
        p.text(comp() if kind != "gov" else pick("國立大學", "市政府", "地政事務所", "中華郵政公司", "監理站"), 1, h=p.h * 1.3)
    p.text(R.choice(ti), 1, h=p.h * R.uniform(1.1, 1.8))
    q = R.sample(ks, min(len(ks), R.randint(4, 14)))
    cols = 1 if kind == "slip" else pick(1, 2, 2, 3)
    if kind == "slip":
        p.kvs([(k, f()) for k, f in q], 1)
    else:
        i = 0
        while i < len(q):                                  # 一段一段換排法
            n = R.randint(2, 6)
            p.kvs([(k, f() if R.random() < 0.88 else None) for k, f in q[i:i + n]], cols if R.random() < .8 else 1); i += n
    if kind in ("form", "med", "gov") and R.random() < 0.6:
        t = items(p, [pick("品名", "項目名稱", "項目", "品名規格"), pick("數量", "健保點數"), pick("單價", "自付金額"), pick("金額", "小計")])
        if R.random() < 0.7:
            totals(p, t)
    notes(p)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000); ap.add_argument("--out", default="D:/p33/extra/synth_tw/train.jsonl"); ap.add_argument("--seed", type=int, default=20261223); ap.add_argument("--show", type=int, default=0)
    a = ap.parse_args()
    R.seed(a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    kinds = [einvoice] * 5 + [posinvoice] * 5 + [paper] * 4 + [ticket] * 4 + [listdoc] * 7
    ns = nl = 0
    with open(a.out, "w", encoding="utf-8") as fo:
        for i in range(a.n):
            f = R.choice(kinds)
            p = f(); p.noise = R.choice([0.0, 0.01, 0.03, 0.06])
            r = p.out(f"{f.__name__}_{i}")
            ns += len(r["lines"]); nl += len(r["links"])
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
            if i < a.show:
                T = {}
                for s in r["spans"]:
                    T[s[5]] = T.get(s[5], "") + r["lines"][s[0]]["text"][s[1]:s[2]]
                print("==", r["id"], r["W"], r["H"]); print([l["text"] for l in r["lines"]]); print([(T[x], T[y]) for x, y in r["links"]])
    print(a.n, "份，平均", round(ns / a.n, 1), "行、", round(nl / a.n, 1), "組配對 →", a.out)


if __name__ == "__main__":
    main()
