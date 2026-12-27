"""Phase 33（200）：固定版型的合成台灣單據（高鐵 / 台鐵 / 客運 / 收銀機發票 / ATM / 簽單）—— 第二階段微調用；只有文字行 ＋ 框 ＋ 標籤，不畫影像。
版型來源：公開的票面格式 ＋ 國內第一、二批（訓練資料）的座標與標註規則（車次 Train → 1210、2021/11/27發行 → 發行 → 日期、沒有標籤的站名 / 時間 / 票價不列）。
標籤規則 = D:/p33/anno/RULES.md。雙語標籤印成兩行時，兩段是同一個 key。
python -I synth33b.py --n 1500 --out D:/p33/extra/synth_fmt/train.jsonl [--show 5]"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synth33 as S                                        # noqa: E402
from synth33 import CITY, ENG, STN, Page, addr, comp, cw, date, dig, fm, inv, items, money, name, notes, period, pick, tel, tm   # noqa: E402

R = S.R


class Fix(Page):
    """用相對座標（0–100）擺片段的頁面；h = 字高（紙寬的比例）。"""
    def __init__(s, asp, w=None):
        super().__init__(w)
        s.cw, s.asp = s.W * R.uniform(.55, .95), asp
        s.ch = s.cw * asp
        s.ox, s.oy = R.uniform(0.02, .98) * (s.W - s.cw), R.uniform(.02, .3) * s.ch
        s.h = s.cw / 30
        s.shear = R.gauss(0, .012)                         # 拍歪：y 隨 x 變
        s.y = s.oy + s.ch

    def at(s, x, y, parts, h=3.4, squeeze=1.0):
        """parts = [(文字, 角色, 實體)…]；h = 紙寬的百分比"""
        t = "".join(str(p[0]) for p in parts)
        if not t.strip():
            return
        hh = h / 100 * s.cw
        x0 = s.ox + (x + R.gauss(0, .5)) / 100 * s.cw
        s.lines.append({"x0": x0, "x1": x0 + sum(map(cw, t)) * hh * squeeze, "parts": [(str(a), b, c) for a, b, c in parts],
                        "y": s.oy + (y + R.gauss(0, .5)) / 100 * s.ch + s.shear * (x0 - s.ox), "h": hh})

    def kvat(s, x, y, k, v, gap=None, h=3.4, vh=None, sep=" ", split=0.25):
        """key 與值在同一條基線：多半黏成一行，有時分成兩個 OCR 行"""
        a, b = s.e(), s.e()
        s.links.append([a, b])
        w = sum(map(cw, k)) * h
        if gap is not None or R.random() < split:
            s.at(x, y, [(k, 2, a)], h); s.at(x + w + (gap if gap is not None else R.uniform(.6, 2) * h), y - ((vh or h) - h) * .5, [(v, 3, b)], vh or h)
        else:
            s.at(x, y, [(k + (sep if R.random() < .75 else ""), 2, a), (v, 3, b)], h)

    def two(s, x, y, z, e, v, vx, h=2.6, vh=4.6, dy=None):
        """上下兩行的雙語標籤（車廂 / Car）＋ 右邊的大字值"""
        a, b = s.e(), s.e()
        s.links.append([a, b])
        dy = dy or h * 1.15 / s.asp
        s.at(x, y, [(z, 2, a)], h); s.at(x, y + dy, [(e, 2, a)], h * .85); s.at(x + vx, y + dy * .15, [(v, 3, b)], vh)

    def free(s, x, y, t, h=3.4):
        s.at(x, y, [(t, 0, s.e())], h)


def issue(p, x, y, d, h=2.8, sep=""):
    """2021/11/27發行 = 發行 → 日期（值在前）；有時「發行至 … 有效」"""
    a, b = p.e(), p.e(); p.links.append([a, b])
    fr = [(d + sep, 3, b), ("發行", 2, a)]
    if R.random() < .18:
        c, e = p.e(), p.e(); p.links.append([c, e])
        fr += [("至", 0, p.e()), (d, 3, e), ("有效", 2, c)]
    p.at(x, y, fr, h)


def thsr():
    a, b = R.sample([s for s in STN if s in ("南港", "台北", "板橋", "桃園", "新竹", "苗栗", "台中", "彰化", "雲林", "嘉義", "台南", "左營")], 2)
    d = date(False).replace("-", "/").replace(".", "/")
    if not d[:4].isdigit():
        d = f"20{R.randint(7, 26):02d}/{R.randint(1, 12):02d}/{R.randint(1, 28):02d}"
    ta, tb = tm()[:5], tm()[:5]
    free_seat = R.random() < .33
    typ = pick("單程票", "單程票", "單程票", "去程票", "回程票", "團體票")
    who = pick("成人", "成人", "孩童", "愛心", "敬老", "大學生", "團體")
    fare = pick("NT$ ", "NT$", "NTS ") + f"{R.randint(35, 2500)}" + pick(" 現金", " 信用卡", "", " 現金")
    ser = f"{dig(2)}-{dig(1)}-{dig(2)}-{dig(1)}-{dig(3)}-{dig(4)}"
    train, car, seat, ps = str(R.randint(100, 1700)), str(R.randint(1, 12)), f"{R.randint(1, 20)}{R.choice('ABCDE')}", str(R.choice([1, 1, 1, 2, 3, 5]))
    if R.random() < .5:                                    # 舊版橘色票：車次/Train 732
        p = Fix(R.uniform(.54, .62)); sp = pick("/", "/", " ", "")
        p.free(0, 0, typ, 4.6)
        p.free(0, 15, d, 4.2)
        for i, t in enumerate(pick(["背面朝上", "插入票口"], ["背面朝", "上", "插入票", "口"], [])):
            p.free(94, 4 + i * 28, t, 2.8)
        glue = R.random() < .6
        if glue:
            p.free(0, 27, a + pick("", " ") + ENG[a], 6); p.free(50, 26, b + pick("", " ") + ENG[b], 6)
        else:
            p.free(0, 26, a, 7); p.free(52, 26, b, 7); p.free(1, 38, ENG[a], 4); p.free(52, 38, ENG[b], 4)
        if free_seat:
            p.free(0, 55, pick("自由座車廂為第10至12節", "限乘自由座車廂", "自由座"), 4); p.free(0, 64, "Non-reserved", 3.6)
            if R.random() < .4:
                p.kvat(40, 15, f"車次{sp}Train", train, h=4)
        else:
            p.kvat(39, 14, f"車次{sp}Train", train, h=4)
            p.free(1, 42, ta, 4.6); p.free(51, 41, tb, 4.6)
            p.free(0, 55, pick("標準廂", "商務廂"), 3.6)
            p.kvat(40, 54, f"乘客{sp}PSGR", ps, h=3.5); p.kvat(1, 65, f"車廂{sp}car", car, h=4); p.kvat(40, 64, f"座位{sp}seat", seat, h=4)
        p.free(1, 77, fare, 3.6); p.free(40, 76, who, 3.6)
        if R.random() < .4:
            p.free(57, 77, pick("變更乙次", "雙色優惠", "早鳥優惠"), 3)
        p.free(1, 87, ser, 2.9)
        if R.random() < .7:
            p.free(1, 94, dig(8), 2.8)
        issue(p, 40, 93, d)
    else:                                                  # 新版：車次Train 144；標準廂 / Std. Car 上下兩行
        p = Fix(R.uniform(.44, .64))
        p.free(2, 0, d, 4); p.free(89, 0, typ, 3.4)
        x0 = pick(0, 0, 23)
        p.free(x0, 13, a, 7); p.free(52, 13, b, 7); p.free(x0 + 1, 28, ENG[a], 4); p.free(52, 27, ENG[b], 4)
        if free_seat:
            k, v = p.e(), p.e(); p.links.append([k, v])
            p.at(0, 53, [("自由座車廂", 2, k)], 5); p.at(1, 64, [("Non-reserved Cars", 2, k)], 2.9); p.at(33, 53, [(pick("10-12", "9-12", "10~12"), 3, v)], 6)
        else:
            cls = pick(("標準廂", "Std. Car"), ("標準廂", "Std. Car"), ("商務廂", "Biz Car"), ("車廂", "Car"))
            p.free(x0 + 18, 14, ta, 4); p.free(72, 14, tb, 4)
            if R.random() < .6:
                p.kvat(38, 0, "車次" + pick("", " ") + "Train", train, h=3.6)
            else:
                p.two(81, 13, "車次", "Train", train, 7.5)
            if R.random() < .7:
                p.two(0, 51, *cls, car, 19); p.two(38, 51, "座位", "Seat", seat, 9)
            else:
                p.two(81, 30, *cls, car, 11); p.two(81, 46, "座位", "Seat", seat, 7)
        p.free(0, 73, who, 3.6); p.free(1, 80, fare, 3.2)
        if R.random() < .6:
            p.free(38, 72, dig(8), 2.6)
        if R.random() < .6:
            p.kvat(38, 79, pick("乘客", "乘客", "乘客/PSGR"), ps, h=3, sep="", split=.1)
        p.free(1, 87, ser, 2.8); issue(p, 1, 94, d)
        if R.random() < .3:
            p.free(55, 88, pick("台灣高鐵", "TAIWAN HIGH SPEED RAIL"), 2.8)
        if R.random() < .15:
            p.kvat(40, 94, "台灣高鐵客服專線", "4066-3000", h=2.6)
    return p


def tra():
    a, b = R.sample(STN, 2)
    p = Fix(R.uniform(1.5, 1.95), R.choice([500, 640, 960, 1080])); p.cw = min(p.cw, p.W * .8); p.ch = p.cw * p.asp; p.h = p.cw / 14
    y, m, d = 2000 + R.randint(8, 26), R.randint(1, 12), R.randint(1, 28)
    co = pick("臺灣鐵路局", "臺灣鐵路局", "台灣鐵路局", "臺鐵公司")
    kind = pick("區間", "復興區間", "區間", "莒光", "自強", "普快")
    who = pick("全票", "孩童", "半價", "敬老", "")
    code = "".join(R.choice("ABCDEFGHJKLMNPRSTUVW0123456789") for _ in range(3)) + "-" + dig(3) + "-" + dig(4)
    if R.random() < .55:                                   # 名片式：票價：21元
        p.free(14, 0, co, 14); p.free(14, 11, f"{y}.{m:02d}.{d:02d}", 13); p.free(47, 21, tm()[:5], 8)
        p.free(5, 29, kind, 17)
        if who:
            p.free(76, 28, who, 11)
        p.free(12, 41, a, 19); p.free(30, 53, "↓", 14); p.free(12, 64, b, 19)
        p.kvat(0, 75, pick("票價", "票價", "票　價"), f"{R.randint(9, 900)}" + pick("元", "元", " 元"), h=10, sep=pick("：", ":", " ", "：  "), split=.35)
        p.free(10, 83, code, 11); p.free(2, 88, pick("勿折損", "勿折損 遠強磁", "勿折損遠強磁") + pick("", dig(3)), 8.5); p.free(1, 95, "限當日有效", 7)
        if R.random() < .3:
            p.free(70, 95, dig(3), 7)
    else:                                                  # 新式大張：NT$30（沒有標籤）
        p.free(20, 0, co, 9); p.free(2, 7, f"{y}.{m:02d}.{d:02d}", 9); p.free(2, 14, who or "全票", 8); p.free(66, 13, kind, 9); p.free(74, 20, "LOCAL", 6)
        p.free(28, 27, a, 14); p.free(30, 36, ENG.get(a, "Songshan"), 7); p.free(30, 43, pick("▼順行", "逆行", "順行"), 8); p.free(28, 50, b, 14); p.free(30, 59, ENG.get(b, "Hualien"), 7)
        p.free(58, 66, pick("NT $", "NT$", "NT$ ") + str(R.randint(15, 900)), 9); p.free(55, 74, "限當日有效", 7)
        p.free(20, 82, "A" + dig(10) + "-" + dig(4), 7); p.free(30, 87, f"{dig(4)}-{dig(4)}-{dig(4)} {tm()[:5]}", 6)
        if R.random() < .4:
            p.kvat(10, 94, "本次乘車碳排量", f"0.{dig(2)} kg", h=7, sep=pick("", " ", "："), split=.15)
    return p


def bus():
    a, b = [x + pick("站", "轉運站", "") for x in R.sample(STN, 2)]
    roc = f"{R.randint(98, 115)}/{R.randint(1, 12):02d}/{R.randint(1, 28):02d}"
    ad = f"20{R.randint(8, 26):02d}/{R.randint(1, 12)}/{R.randint(1, 28)}"
    if R.random() < .4:                                    # 雙語欄位在上、值在下 / 右（時刻 Time → 07:30）
        p = Fix(R.uniform(.55, .7))
        p.free(21, 2, pick("統聯客運", "Ubus 統聯客運", "國光客運", "和欣客運"), 6); p.free(67, 12, pick("購票證明聯", "購票證明"), 4.2)
        p.two(4, 19, "時刻", "Time", tm()[:5], 9, vh=6); p.two(34, 22, "購票日期", "Purchasing Date", roc, 14, vh=3.6); p.two(3, 36, "座位", "Seat", str(R.randint(1, 40)), 9, vh=5); p.two(33, 38, "乘車日期", "Riding Date", roc, 14, vh=4)
        p.free(2, 47, a, 5); p.free(31, 47, b, 5); p.free(37, 60, pick("優惠全票", "全票", "半票", "敬老票"), 4)
        p.two(2, 68, "票價", pick("Price (NT$)", "Fare"), str(R.randint(50, 700)), 13, vh=6)
        p.free(66, 88, dig(12), 3); p.free(10, 94, dig(12), 3)
        return p
    p = Page(R.choice([720, 960, 1280])); p.h = p.W / R.uniform(20, 30)
    p.text(pick("葛瑪蘭汽車客運(股)公司", "首都客運", "阿羅哈客運公司", "國光汽車客運股份有限公司", "新竹汽車客運", "豐原客運", "嘉義客運") + pick("", " 購票證明", ""), 1, h=p.h * 1.3)
    ks = [(pick("乘車日", "乘車日期", "日期"), ad), (pick("時間", "開車時間", "時刻"), tm()[:5]), (pick("座位", "座號"), str(R.randint(1, 44))), (pick("上車站", "起站", "起點"), a), (pick("下車站", "迄站", "終點"), b),
          (pick("票種", "票別"), pick("全票", "半票", "敬老", "學生票", a[:1] + b[:1] + "全票")), ("路線", a[:2] + "-" + b[:2]), (pick("票價", "金額", "票 價"), pick("NT$", "", "$") + str(R.randint(23, 800)) + pick("", "元")),
          (pick("票號", "No", "NO."), "S" + dig(12)), (pick("負責人"), name()), (pick("統編", "統一編號"), dig(8)), (pick("車號", "車次"), pick(dig(4), "KKA-" + dig(4)))]
    ks = [k for k in ks if R.random() < .62]
    p.kvs(ks, pick(1, 2, 3, 2), "inline")
    if R.random() < .4:
        p.text(a + "-" + b + pick("", str(R.randint(23, 800)) + "元"), 0, "l")
    if R.random() < .5:
        p.text(date(False) + " " + tm(), 0, "l")
    return p


FOOT = [("國稅局全國免費服務專線", "0800-000-321"), ("檢舉貪瀆不法信箱", None), ("免費服務專線", None), ("顧客服務專線", None), ("客服專線", None), ("服務電話", None), ("網址", None), ("消費者服務專線", None), ("免費申訴電話", None)]


def pos():
    """收銀機統一發票：機 / 序 / 頁那一行、「合計 1項 $120」、頁尾的專線與信箱。"""
    p = Page(R.choice([500, 500, 720, 960, 1280]))
    p.h = p.W / R.uniform(16, 30)
    p.text(comp(), pick(0, 1), h=p.h * R.uniform(1, 1.5))
    if R.random() < .7:
        p.text(pick("收銀機統一發票", "統一發票", "收銀機統一發票(收執聯)", "二聯式收銀機統一發票"), 1)
    if R.random() < .7:
        p.text(period() + pick("", " 收執聯", " (收執聯)"), 0)
    if R.random() < .8:
        p.text(inv(), 0)
    sep = pick("：", ":", ":", " ", "", "")
    hd = [(pick("NO", "NO.", "No.", "統編", "統一編號", "營業人統編"), dig(8)), (pick("TEL", "TEL", "Tel", "電話", "T"), tel())]
    p.row([(p.x0, p.kv(*hd[0], sep)), (p.x0 + (p.x1 - p.x0) * R.uniform(.45, .6), p.kv(*hd[1], sep))] if R.random() < .5 else [(p.x0, p.kv(*hd[0], sep))]); p.nl()
    if R.random() < .5:
        p.text(addr(), 0, "l")
    p.text(date() + pick(" ", "  ") + tm(), 0, "l")
    n = lambda k: dig(k)                                   # noqa: E731
    ks = [(pick("店", "店號", "門市", "店名", "S"), pick(n(3), "M" + n(3), n(6), "".join(R.sample(S.CO1, 2)) + "店")), (pick("机", "機", "機", "機號", "M", "櫃", "POS", "收銀台"), pick(n(3), n(2), n(1), n(6), "M" + n(3))),
          (pick("序", "序", "序號", "交易序號", "單號"), pick(n(4), n(6), n(3) + "-" + n(4))), (pick("員", "收銀員", "收銀員", "營業員"), pick(n(4), n(6), "J" + n(3), "X" + n(2), name())), (pick("頁", "頁", "頁次", "班"), "1")]
    ks = [k for k in ks if R.random() < .72] or ks[:2]
    if R.random() < .5:
        R.shuffle(ks)
    x, fr = p.x0, []
    for k, v in ks:                                        # 擠在一兩行、常常黏在一起
        f = p.kv(k, v, sep)
        w = p.w("".join(a[0] for a in f))
        if x + w > p.x1:
            p.row(fr); p.nl(); x, fr = p.x0, []
        fr.append((x, f)); x += w + p.h * R.uniform(.25, 1.4)
    p.row(fr); p.nl()
    if R.random() < .15:
        p.kvs([(pick("統編", "買受人統編", "買方"), pick(None, dig(8)))], 1, "inline")
    t = items(p, n=R.randint(1, 5)); m = p.m
    c = R.randint(1, 9)
    tk = pick(f"合計 {c}項", f"合計{c}項", f"{c}項合計", f"合計 {c} 項", f"{c}件小計", "合計", "總計", "小計", "發票金額", "銷售總額", "應收金額", "總額", "TOTAL")
    ks = [(tk, fm(t, m))]
    if R.random() < .35:
        ks.append((pick("應收", "應收金額", "實收金額", "發票金額", "發票合計", "應付金額"), fm(t, m)))
    if R.random() < .2:
        ks.insert(1, (pick("折扣", "折價", "優惠"), pick("$0", "-" + dig(2), "$-" + dig(2))))
    if R.random() < .2:
        ks.append((pick("共", "數量", "總數"), f"{c}" + pick(" 項", "項", "件")))
    pay = t + R.choice([0, 0, 20, 100, 500, 880])
    if R.random() < .85:
        ks += [(pick("現金", "現金", "付現", "CASH", "現金支付", "實收", "信用卡", "悠遊卡", "收您"), fm(pay, m)), (pick("找零", "找零", "找錢", "找回", "CHANGE"), fm(pay - t, m))]
    p.kvs(ks, 1, pick("inline", "right", "right", "tab"))
    if R.random() < .75:
        for k, v in R.sample(FOOT[:2], R.randint(1, 2)) + R.sample(FOOT[2:], R.randint(0, 1)):
            v = v or (f"{R.choice(list(CITY))[:2]}郵政{R.randint(1, 9)}-{R.randint(1, 99)}號信箱" if "信箱" in k else pick("www.", "http://www.") + pick("shop", "store", "cafe") + dig(2) + ".com.tw" if k == "網址" else f"0800-{dig(3)}-{dig(3)}")
            q = p.kv(k, v, pick("：", ":", "", ""))
            if p.w(k + v) > (p.x1 - p.x0) or R.random() < .3:
                p.row([(p.x0, [q[0]])]); p.nl(); p.row([(p.x0 + R.uniform(0, 3) * p.h, [q[1]])]); p.nl()
            else:
                p.row([(p.x0, q)]); p.nl()
    notes(p, 1)
    return p


def atm():
    """ATM / 簽單：標籤一排、值在下一排；或 標籤：值。"""
    p = Page(R.choice([500, 720, 960])); p.h = p.W / R.uniform(18, 28)
    p.text(pick("台新銀行", "國泰世華銀行", "中國信託", "玉山銀行", "台北富邦", "中華郵政", "第一銀行") + pick("自動櫃員機交易明細表", " 交易明細表", "", "信用卡簽帳單"), 1, h=p.h * 1.2)
    mask = lambda: dig(6) + "*" * R.randint(4, 6) + dig(4)       # noqa: E731
    ks = [(pick("交易日期", "日期", "日期 DATE"), date(False)), (pick("交易時間", "時間", "時間 TIME"), tm()), (pick("機號", "機台號碼", "端末機編號"), dig(3) + pick("", "-" + dig(2), dig(5))), (pick("交易序號", "序號", "調閱編號"), dig(6)),
          (pick("卡號", "帳號", "帳號 卡號", "卡號/帳號"), mask()), (pick("交易類別", "交易項目", "交易種類"), pick("提款", "轉帳", "購票交易", "銷售", "存款")), (pick("提款金額", "交易金額", "金額"), fm(money(100, 30000), p.m)), (pick("手續費", "手續費 FEE"), pick("0", "5", "$15", "15")),
          (pick("可用餘額", "帳戶餘額", "餘額"), fm(money(100, 90000), p.m)), (pick("訊息代號", "回應碼", "授權碼"), pick("0000 交易成功", "0000", dig(6))), (pick("商店代號", "特店代號"), dig(15)), (pick("批號", "EDC 批號"), dig(6)), ("仟元鈔", str(R.randint(0, 20))), ("佰元鈔", str(R.randint(0, 9)))]
    ks = [k for k in ks if R.random() < .6]
    i = 0
    while i < len(ks):
        n = R.choice([1, 2, 3])
        if n > 1 and R.random() < .5:                      # 標籤一排、值一排
            g = ks[i:i + n]; w = (p.x1 - p.x0) / n; a, b = [], []
            for c, (k, v) in enumerate(g):
                q = p.kv(k, v, ""); a.append((p.x0 + c * w, [q[0]])); b.append((p.x0 + c * w, [q[1]]))
            sv, p.g = p.g, .5
            p.row(a); p.nl(); p.row(b); p.nl(1.2); p.g = sv
        else:
            n = min(n, 2); p.kvs(ks[i:i + n], n, "inline")
        i += n
    if R.random() < .5:
        p.kvs([(pick("24小時客戶服務專線", "客服專線", "服務專線"), f"({dig(2)}){dig(4)}-{dig(4)}")], 1, pick("inline", "below"))
    notes(p, 1)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1500); ap.add_argument("--out", default="D:/p33/extra/synth_fmt/train.jsonl"); ap.add_argument("--seed", type=int, default=20261224); ap.add_argument("--show", type=int, default=0)
    a = ap.parse_args()
    R.seed(a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    kinds = [thsr] * 4 + [tra] * 2 + [bus] * 2 + [pos] * 5 + [atm] * 2
    ns = nl = 0
    shown = set()
    with open(a.out, "w", encoding="utf-8") as fo:
        for i in range(a.n):
            f = R.choice(kinds)
            p = f(); p.noise = R.choice([0.0, 0.0, 0.01, 0.03])
            r = p.out(f"{f.__name__}_{i}"); r["ds"] = "synth_fmt"
            ns += len(r["lines"]); nl += len(r["links"])
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
            if a.show and sum(x[0] == f.__name__ for x in shown) < a.show:
                shown.add((f.__name__, i)); T = {}
                for s in r["spans"]:
                    T[s[5]] = (T[s[5]] + " " if s[5] in T else "") + r["lines"][s[0]]["text"][s[1]:s[2]]
                print("==", r["id"], r["W"], r["H"], " | ".join(l["text"] for l in r["lines"])); print("    →", "；".join(f"{T[x]}→{T[y]}" for x, y in r["links"]))
    print(a.n, "份，平均", round(ns / a.n, 1), "行、", round(nl / a.n, 1), "組配對 →", a.out)


if __name__ == "__main__":
    main()
