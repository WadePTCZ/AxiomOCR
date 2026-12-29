"""Phase 33（323）：輸出端最後的補強。輸入 = 驗證器挑出來、已經接過續行的配對（每組有 kb、vb 框）與這一頁的行；只用版面與文字，不看模型。
A extend：買賣方、地址標籤的值只到區塊的第一行 → 接上下面左邊對齊、行距 0.5–2 倍行高的整行（最多 7 行）。遇到比較小的字（下一欄的欄名）、「標籤：」、字典裡的標籤、電話／統編／信箱／網址、項目符號、別組用掉的行就停；沒有冒號、被誤當成「標籤＋門牌」的地址行會收回來。
B create：整行就是買賣方標籤、卻沒有輸出 → 取右邊或正下方的第一行，加上 A 的續行；至少兩行才輸出（只有一行的，要像地址：≥ 3 個詞、有數字、緊接在標籤旁邊）。
D heads：兩個欄名被讀成同一行（Množ. DPH、未稅金額-稅額），底下同一列有左右兩個值 → 在空格、「-」「/」的地方把欄名切開，左右兩欄各用自己的名字。
E bilingual：中文標籤的正下方（或緊接在右邊）有一行沒被用掉的英文，而且裡面有欄位常用的英文字（no、date、amount…）→ 是同一個標籤的英文，接到標籤後面（兩種語言一個值 → 一個標籤）。
頁碼：「Page 1 of 1」這種不輸出（「Page 1/1」「Page: 1」照列；PROTOCOL10 §3b）。
C typed：值的第一行已經是完整的信箱、網址或電話，後面又接了下一行的字 → 只留第一行。"""
import re
from collections import Counter, defaultdict

import numpy as np

from party34 import BUL, INL, column, party
from metric33 import nk
from post33 import xs_of

STOP = re.compile(r"(i[čc]o?|i[čc] ?dph|di[čc]|nip|regon|krs|pesel|tel\w*|phone|fax|mob\w*|gsm|e-?mail|vat|tax|cif|nif|nie|p\.? ?iva|c\.? ?f|cod\w*|ust\S*|steuer\S*|siret|siren|tva|rcs|kvk|btw|iban|bic|swift|org|cui|reg|id|nr|no|č|web|www\S*|http\S*|zaps\S*|spis\S*|register\S*|eingetr\S*|hr[ab]|handelsreg\S*|bank\S*|datum|date|strana|page|seite)\b|.*(@|www\.|https?:|rejst[řr]|handelsregister|統一編號|統編|電話|傳真)", re.I)
MAIL, URL, TEL = re.compile(r"[\w.+-]+ ?@ ?[\w-]+(\.[\w-]+)+"), re.compile(r"(https?://|www\.)\S+", re.I), re.compile(r"[+(]?[\d][\d\s()/.+-]{5,}")
ZIP = re.compile(r"([A-Z]{1,2}-?)?\d{2,5}([ -]\d{2,4})?")
CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]")
WORDS = set("no number date time amount name code type total subtotal price quantity qty unit tax vat address tel telephone phone fax mobile email id description item items remark remarks note notes balance payment customer company invoice receipt order seat class from to station destination departure arrival fare card account bank branch payer payee buyer seller currency rate discount deposit fee due period valid validity signature passenger flight train coach platform gate room guest nights weight volume gross net sender receiver recipient consignee shipper reference serial voucher approval terminal batch cashier operator purchase transaction product goods size model specification brand contact person title department policy insured premium coverage insurance expiry issue effective".split())      # 欄位名稱常用的英文字
let = lambda t: len(re.findall(r"[^\W\d_]", t))                                      # noqa: E731


def spans(B, lines):
    """框 → [(行, 起, 迄)]（decode 的框都是從行框換算出來的，可以換算回去）"""
    S = []
    for b in B:
        l = min(range(len(lines)), key=lambda l: abs(lines[l]["box"][1] - b[1]) + abs(lines[l]["box"][3] - b[3]) + max(0, lines[l]["box"][0] - b[0]) + max(0, b[2] - lines[l]["box"][2])); xs = np.array(xs_of(lines[l]["text"], lines[l]["box"]))
        S.append((l, int(np.abs(xs - b[0]).argmin()), int(np.abs(xs - b[2]).argmin())))
    return S


def text(t, L):
    """這一行可以是名稱、地址區塊的一行"""
    return let(t) >= 2 and not (BUL.match(t) or INL.search(t) or party(t) or nk(t) in L or STOP.match(t.strip()))


def step(kb, vb):
    """值緊貼在標籤下面（≤ 1.2 倍行高）→ 往下接的時候，行距最多是「標籤到值」的 1.35 倍：表單常常是標籤、值、標籤、值往下排，值到下一個標籤比標籤到值遠。其他（值在右邊、隔得比較遠）→ 不限"""
    d, h = vb[1] - kb[1], vb[3] - vb[1]; return 1.35 * d if 0.5 * h < d <= 1.2 * h else 1e9


def grow(b, X, hk, P, use, lines, L, skip, at, g=None, lim=1e9):
    """從框 b（區塊目前最後一行）往下接：→ (行的編號, 收回來的配對)。hk = 標籤的字高：標籤明顯比值小的單據，字高比較接近標籤的行是下一欄的欄名。at = b 是第幾行；g = 框線（grid34.Grid）：在同一格裡，行距放寬到 3.2 倍（名稱與地址常常隔一行）"""
    R, gone, h0 = [], set(), b[3] - b[1]; low = (hk + h0) / 2 if hk < 0.85 * h0 else 0
    while len(R) < 6:
        h = max(4.0, b[3] - b[1]); C = [i for i, l in enumerate(lines) if i not in R and i not in skip and 0.5 * h < l["box"][1] - b[1] <= min(lim, (3.2 if g and g.same(at, i) else 2.0) * h) and any(abs(l["box"][0] - x) <= 1.5 * h for x in X)]
        if not C: break
        i = min(C, key=lambda i: lines[i]["box"][1]); q = lines[i]["box"]; J = [i]
        if ZIP.fullmatch(lines[i]["text"].strip()):        # 郵遞區號和城市被切成兩行 → 右邊那一行一起算
            D = [j for j, l in enumerate(lines) if j not in skip and 0 <= l["box"][0] - q[2] <= 4 * h and abs(l["box"][1] + l["box"][3] - q[1] - q[3]) < h]; J += [min(D, key=lambda j: lines[j]["box"][0])] if D else []
        if q[3] - q[1] < low or not text(" ".join(lines[j]["text"] for j in J), L) or not text(lines[J[-1]]["text"], L) or any(not house(P[n], j, use, L, lines[j]["text"]) for j in J for n in use.get(j, ())): break
        R += J; gone |= {n for j in J for n in use.get(j, ())}; b, at = q, i
    return R, gone


def house(p, i, use, L, t=""):
    """這一組其實是一行名稱或地址（「Koráb 131」被當成標籤 Koráb、值 131；「Partner 4 Office」被當成標籤 Partner）：標籤、值都只在這一行，標籤不是字典裡的詞。t = 整行的字：沒有冒號、驗證器也沒把握（q < 0.8）、很短 → 也算"""
    if len(use[i]) != 1 or sum(p["n"] in s for s in use.values()) != 1 or nk(p["key"]) in L or party(p["key"]) or re.search(r"[:：#º°]\s*$|\bn[ro]\.?$", p["key"], re.I): return False
    return len(p["key"].split()) <= 3 and bool(re.fullmatch(r"[1-9]\d{0,4}(\s?/\s?\d+)?\s?[A-Za-z]?", p["value"].strip())) or bool(t) and not re.search(r"[:：]", t) and p.get("q", 1) < 0.8 and len(p["key"].split()) <= 2 and len(p["value"].split()) <= 3 and let(p["value"]) >= 3


def bilingual(P, lines):
    """E：→ 改過標籤的配對"""
    n = Counter(l for p in P if p.get("kb") and p.get("vb") for S in (p["kb"], p["vb"]) for l in {s[0] for s in spans(S, lines)}); free = [l for i, l in enumerate(lines) if i not in n and not CJK.search(l["text"]) and not re.search(r"\d", l["text"]) and 1 <= len(w := re.findall(r"[a-z]+", l["text"].lower())) <= 6 and WORDS & set(w)]; out = []
    for p in P:
        if p.get("kb") and CJK.search(p["key"]) and let(re.sub(CJK, "", p["key"])) == 0:
            a = p["kb"][-1]; h = max(4.0, a[3] - a[1]); C = []
            for l in free:
                b = l["box"]; dy = b[1] - a[1]
                if 0.4 * h < dy < 1.9 * h and (abs(b[0] - a[0]) < 0.8 * h or abs(b[0] + b[2] - a[0] - a[2]) < 1.6 * h): C.append((dy, l))
                elif abs(b[1] + b[3] - a[1] - a[3]) < h and -0.3 * h < b[0] - a[2] < 1.2 * h and (not p.get("vb") or b[2] <= p["vb"][0][0] + 0.5 * h or p["vb"][0][1] > a[3] - 0.3 * h): C.append((0, l))
            if C: l = min(C, key=lambda c: c[0])[1]; p = {**p, "key": p["key"] + " " + re.sub(r"[\s:：.]+$", "", l["text"]), "kb": p["kb"] + [l["box"]], "add": "E"}
        out.append(p)
    return out


def heads(P, lines, L):
    """D：→ 改過標籤的配對"""
    G = defaultdict(list); out = {}
    for i, p in enumerate(P):
        if p.get("kb") and p.get("vb") and len(p["vb"]) == 1: G[p["key"], tuple(map(float, p["kb"][0]))].append(i)
    for I in G.values():
        K = spans(P[I[0]]["kb"], lines)
        if len(I) < 2 or len({k[0] for k in K}) != 1: continue
        l, a, b = K[0][0], min(k[1] for k in K), max(k[2] for k in K); t = lines[l]["text"]; xs = xs_of(t, lines[l]["box"]); y0, y1 = lines[l]["box"][1::2]; h = max(4.0, y1 - y0); box = {i: P[i]["vb"][0] for i in I}
        if any(q[1] < y1 - 0.5 * h or q[0] > xs[b] + h or q[2] < xs[a] - h for q in box.values()): continue       # 每個值都要在欄名的正下方
        W = [(box[i], box[j]) for i in I for j in I if box[i][2] <= box[j][0] + 2 and min(box[i][3], box[j][3]) - max(box[i][1], box[j][1]) > 0.5 * min(box[i][3] - box[i][1], box[j][3] - box[j][1])]
        if not W: continue
        lo, hi = max(x[2] for x, _ in W), min(y[0] for _, y in W); c = (lo + hi) / 2
        if lo > hi + 2 or any(q[0] < c - 0.3 * h and q[2] > c + 0.3 * h for q in box.values()): continue            # 有值跨在中間 → 不是兩欄
        S = [(m.start() + a, m.end() + a) for m in re.finditer(r"\s+|\s*[-/]\s*", t[a:b]) if t[a:b][m.end():] and t[a:b][m.end()] not in "(（[" and t[a:b][:m.start()].strip(" %-/") and not t[a:b][:m.start()].rstrip().endswith("%")]; S = [(t[a:s].strip(), t[e:b].strip(), abs((xs[s] + xs[e]) / 2 - c) / h) for s, e in S]; S = [(p, q, d) for p, q, d in S if min(let(p), let(q)) >= 2]
        if not S: continue
        p, q, _ = min(S, key=lambda s: s[2] - 1.5 * (nk(s[0]) in L) - 1.5 * (nk(s[1]) in L))
        for i in I: out[i] = p if (box[i][0] + box[i][2]) / 2 < c else q
    return [{**p, "key": out[i], "add": "D"} if i in out else p for i, p in enumerate(P)]


PAGE = re.compile(r"(page|pag\.?|p[áa]gina|strana|str\.?|seite|blatt|sida|side|sivu|strona|oldal|sayfa)\s*\d+\s*(of|de|z|ze|von|sur|di|av|van)\s*\d+\s*$", re.I)


def repair(P, lines, L, on="ABCDE", g=None):
    P = [p for p in P if not (p.get("kb") and re.fullmatch(r"[A-Za-zÀ-ž.]{3,7}", p["key"]) and any(PAGE.search(lines[l]["text"]) for l, _, _ in spans(p["kb"], lines)))]      # 「Page 1 of 1」不是標籤和值
    if "D" in on: P = heads(P, lines, L)
    if "E" in on: P = bilingual(P, lines)
    P = [{**p, "n": n} for n, p in enumerate(P)]; use = defaultdict(set); SP = {}
    for p in P:
        if p.get("vb") and p.get("kb"):
            SP[p["n"]] = spans(p["kb"], lines), spans(p["vb"], lines)
            for S in SP[p["n"]]: [use[l].add(p["n"]) for l, _, _ in S]
    gone, new, Q = set(), [], list(P)                      # Q = P ＋ 後來補的（use 裡的編號會指到補的那幾組）
    col = lambda kb, B, n: column(kb, B, [(q["key"], q["kb"][0], q["vb"]) for q in P if q["n"] != n and q.get("kb") and q.get("vb")])      # noqa: E731
    if "A" in on:
        for p in P:
            if p["n"] in gone or p["n"] not in SP or not party(p["key"]): continue
            K, V = SP[p["n"]]; l, a, b = V[-1]; t = lines[l]["text"]
            if lines[l]["text"][b:].strip() or use[l] - {p["n"]} or let(t[a:b]) < 2 or len(V) >= 7: continue
            x = [p["vb"][-1][0]] + ([p["kb"][0][0]] if K[0][0] == V[0][0] else []); R, G = grow(lines[l]["box"], x, p["kb"][-1][3] - p["kb"][-1][1], P, use, lines, L, {k for k, _, _ in K + V}, l, g, step(p["kb"][-1], p["vb"][0]))
            R = R[:7 - len(V)]; T = [lines[i]["text"].strip() for i in R]
            if not R or all(re.match(r"\d{3,6}\s?\D", z) for z in [p["value"], *T]) or col(p["kb"][0], p["vb"] + [lines[i]["box"] for i in R], p["n"]): continue
            p.update(value=" ".join([p["value"], *T]), vb=p["vb"] + [lines[i]["box"] for i in R], add="A"); gone |= G; [use[i].add(p["n"]) for i in R]
    if "B" in on:
        for i, l in enumerate(lines):
            t = re.sub(r"[\s:：]+$", "", l["text"]); kb = l["box"]; h = max(4.0, kb[3] - kb[1]); mid = (kb[1] + kb[3]) / 2
            if use.get(i) or not party(t) or h > kb[2] - kb[0]: continue      # 直排的標籤不補
            free = lambda j: j != i and all(house(Q[n], j, use, L, lines[j]["text"]) for n in use.get(j, ())) and text(lines[j]["text"], L)      # noqa: E731
            C = [j for j, q in enumerate(lines) if q["box"][0] >= kb[2] - 0.3 * h and q["box"][0] - kb[2] <= 8 * h and abs((q["box"][1] + q["box"][3]) / 2 - mid) < 0.6 * h]; j = min(C, key=lambda j: lines[j]["box"][0]) if C else None
            if j is None or not free(j):
                C = [j for j, q in enumerate(lines) if 0.5 * h < q["box"][1] - kb[1] <= 3.0 * h and kb[0] - 1.5 * h <= q["box"][0] <= kb[2]]; j = min(C, key=lambda j: lines[j]["box"][1]) if C else None
            if j is None or not free(j): continue
            R, G = grow(lines[j]["box"], [lines[j]["box"][0]], h, Q, use, lines, L, {i, j}, j, g, step(kb, lines[j]["box"])); R = [j, *R]; T = [lines[k]["text"].strip() for k in R]; G |= use.get(j, set())
            if len(R) < 2 and (len(T[0].split()) < 3 or let(T[0]) < 6 or lines[j]["box"][1] - kb[1] > 2.0 * h) or not any(map(str.isdigit, "".join(T))) or all(re.match(r"\d{3,6}\s?\D", z) for z in T) or col(kb, [lines[k]["box"] for k in R], -1): continue
            new.append({"key": t, "value": " ".join(T), "kb": [kb], "vb": [lines[k]["box"] for k in R], "page": P[0].get("page", 0) if P else 0, "p": 0.5, "q": 0.5, "n": len(P) + len(new), "add": "B"}); gone |= G; Q.append(new[-1]); [use[k].add(new[-1]["n"]) for k in [i, *R]]
    if "C" in on:
        for p in P:
            if p["n"] in gone or p["n"] not in SP or len(SP[p["n"]][1]) < 2 or p.get("add"): continue
            S = SP[p["n"]][1]; l, a, b = S[0]; f = lines[l]["text"][a:b].strip(); rest = " ".join(lines[l]["text"][a:b] for l, a, b in S[1:]).strip(); below = p["vb"][1][1] - p["vb"][0][1] > 0.5 * (p["vb"][0][3] - p["vb"][0][1])
            if below and (MAIL.fullmatch(f) and (URL.match(rest) or let(rest) >= 3) or URL.fullmatch(f) and let(rest) >= 3 and " " in rest or TEL.fullmatch(f) and sum(map(str.isdigit, f)) >= 6 and let(rest) >= 3): p.update(value=f, vb=p["vb"][:1], add="C")
    return [{k: v for k, v in p.items() if k != "n"} for p in P if p["n"] not in gone] + [{k: v for k, v in p.items() if k != "n"} for p in new]
