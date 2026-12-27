"""Phase 33（314）：買賣方、地址區塊（名稱＋街道＋城市好幾行）是一個值（PROTOCOL10 §3b），老師在網路 PDF 上常常一行標一個值 → 用標籤的詞與版面接回來。
fix(r)：訓練標籤（spans／links／soft）；join(P)：輸出的配對；python -I party34.py <輸入.jsonl> <輸出.jsonl>（續行只處理網路 PDF 的頁：照片與公開資料的列常常缺欄，會接錯）
cells：品項表的一格印成好幾行也是一個值。欄 = 同一個標籤底下的值；某一行和別欄的值同列 → 新的一列；沒有同列的值、緊接在上一行下面、有字母 → 上一行的續行。第一行就沒有同列的值（置中的表）、或行距和真正的列距一樣 → 分不清，不動；小寫字母或括號開頭、而且那一列沒有別的字的除外（訓練標籤抽看 20 個，18 個是續行）。
區塊 = 標籤底下（或右邊）第一個值那一行起，往下左邊對齊、行距 ≤ 2 倍行高、整行只有一段、不是標籤也不屬於別的標籤、沒有「標籤：」的行，最多 7 行。標籤的詞表是我寫的（20 種語言）。"""
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "webapp")]
_a, sys.argv = sys.argv, sys.argv[:1]
from accept33 import nk                                   # noqa: E402

fold = lambda t: "".join(c for c in unicodedata.normalize("NFD", t) if not unicodedata.combining(c))      # 去掉重音（重音常常讀錯：ODBÉRATEL）；日文濁點也會去掉，兩邊都做所以沒關係      # noqa: E731
LEX = {fold(nk(x).lower()) for x in """dodavatel|dodávateľ|odběratel|odberateľ|objednatel|objednávateľ|objednávatel|zákazník|příjemce|príjemca|plátce|platiteľ|kupující|kupujúci|prodávající|predávajúci|zhotovitel|zhotoviteľ|konečný příjemce|konečný príjemca|doručovací adresa|dodací adresa|dodacia adresa|adresa dodání|adresa dodania|adresa doručení|adresa doručenia|fakturační adresa|fakturačná adresa|adresa|adresa odběratele|adresa odberateľa|adresa dodavatele|sídlo|místo dodání|miesto dodania|poskytovatel|poskytovateľ|odesílatel|odosielateľ|pořadatel
sprzedawca|nabywca|odbiorca|płatnik|zamawiający|wykonawca|dostawca|kupujący|wystawca|adres|adres dostawy|adres do wysyłki|adres korespondencyjny|adres do korespondencji|zleceniodawca|zleceniobiorca|nadawca|klient|miejsce dostawy|dane do faktury
szállító|vevő|eladó|megrendelő|kedvezményezett|címzett|szállítási cím|számlázási cím|cím|számla címzettje|kiállító|kibocsátó|szolgáltató|befizető|feladó
furnizor|cumpărător|cumparator|client|beneficiar|prestator|sediul|vânzător|vanzator|destinatar|expeditor|adresa de livrare|adresa de facturare|achizitor
dobavitelj|kupec|naročnik|prejemnik|plačnik|naslov|naslov za dostavo|naslov dostave|izdajatelj|prodajalec|dobavljač|kupac|naručitelj|primatelj|prodavatelj|platitelj|naručilac|izvajalec|ponudnik|ponuditelj
lieferant|kunde|auftraggeber|auftragnehmer|empfänger|rechnungsempfänger|rechnungsadresse|rechnungsanschrift|lieferadresse|lieferanschrift|versandadresse|anschrift|adresse|verkäufer|käufer|besteller|absender|zahlungsempfänger|warenempfänger
fournisseur|acheteur|vendeur|destinataire|expéditeur|émetteur|bénéficiaire|adresse de facturation|adresse de livraison|adresse facturation|adresse livraison|facturé à|livré à|lieu de livraison|maître d'ouvrage|siège social|commanditaire
fornitore|cliente|destinatario|mittente|acquirente|venditore|committente|cedente|cessionario|spett.le|spett.|spettabile|intestatario|destinazione|luogo di destinazione|destinazione merce|indirizzo|indirizzo di fatturazione|indirizzo di consegna|indirizzo di spedizione|sede legale|beneficiario|luogo di consegna
proveedor|comprador|vendedor|remitente|dirección|dirección de entrega|dirección de facturación|dirección de envío|domicilio|domicilio fiscal|facturar a|enviar a|entregar en|lugar de entrega|consignatario|señores|señor(es)
fornecedor|destinatário|remetente|beneficiário|endereço|morada|endereço de entrega|local de entrega|sacado|pagador|emitente|tomador|prestador|contratante|contratada|morada de entrega|morada de faturação
leverancier|klant|afnemer|koper|verkoper|opdrachtgever|opdrachtnemer|ontvanger|afzender|afleveradres|leveradres|factuuradres|bezorgadres|begunstigde|geadresseerde|debiteur
leverantör|kund|köpare|säljare|mottagare|avsändare|adress|leveransadress|fakturaadress|faktureringsadress|beställare|betalare|leverandør|køber|sælger|modtager|afsender|leveringsadresse|faktureringsadresse|fakturaadresse|bestiller|kjøper|selger|mottaker|avsender
toimittaja|asiakas|tilaaja|ostaja|myyjä|saaja|vastaanottaja|lähettäjä|osoite|toimitusosoite|laskutusosoite|maksaja|maksajan nimi ja osoite|saajan nimi ja osoite|postiosoite
satıcı|alıcı|müşteri|tedarikçi|sayın|gönderen|gönderici|teslimat adresi|fatura adresi|teslim adresi
supplier|customer|vendor|buyer|seller|consignee|consignor|shipper|exporter|importer|notify party|bill to|billed to|sold to|ship to|shipped to|deliver to|delivered to|invoice to|invoiced to|remit to|to|from|payer|payee|beneficiary|address|billing address|delivery address|shipping address|invoice address|mailing address|postal address|registered office|registered address|head office|delivery point|contractor|name and address|name & address|recipient|manufacturer
客戶|買方|賣方|供應商|廠商|收件人|寄件人|地址|送貨地址|通訊地址|聯絡地址|公司地址|交貨地點|送貨地點|受款人|付款人|購買方|銷售方|收貨人|發貨人|買受人|收貨地址|發票地址|帳單地址
請求先|納品先|届け先|お届け先|ご依頼主|依頼主|発注者|受注者|送付先|住所|ご住所|所在地|宛先|配送先|注文者|発送先|請求書送付先|공급자|공급받는자|주소|배송지|받는사람|보내는사람|수신|거래처|사업장주소""".replace("\n", "|").split("|")}
NOT = re.compile(r"^e-|ičo|ič$|dič|vat|tel|mail|www|web|iban|swift|konto|účet|kód|kod$|code|number|číslo|numer|\bno\b|datum|date|podpis|signature|\bid\b|電話|統編|編號", re.I)
LIST = re.compile(r"\s*(?:[-–•·*★※■●◎○□☐☑+]|\(?[A-Za-z0-9]{1,2}[.)）、])")
INL = re.compile(r"^[^:：]{1,28}[:：]")
LOW = re.compile(r"[(（]|[^\W\d_]")                          # 括號或字母開頭；字母要是小寫（中日韓文字沒有小寫 → 不算）
BUL = re.compile(r"\s*[•·*★※■●◎○□☐☑@]")                 # 項目符號開頭的行不是名稱、地址的續行


def party(t):
    t = nk(re.sub(r"^[\s\d.)(•\-*■●]+", "", t)).lower(); P = [x for x in re.split(r"[/()（）\-–,|]", t) if x]
    return bool(t) and not t.startswith("e-") and (fold(t) in LEX or any(fold(x) in LEX for x in P) and all(fold(x) in LEX or len(x) <= 24 and not NOT.search(x) for x in P) and len(P) <= 4)      # 排除詞只看不在詞表裡的部分：dodaVATel、odběraTEL 剛好含有 vat、tel


def column(kb, rows, others):
    """買賣方標籤是不是表格的欄名（每列一家供應商）：同一列有別的（不是買賣方的）標籤，而且它在這幾行裡也有 ≥ 2 個同列的值。others = [(標籤文字, 標籤框, [值的框])]"""
    h, mid = max(4.0, kb[3] - kb[1]), lambda b: (b[1] + b[3]) / 2                     # noqa: E731
    return any(abs(mid(k) - mid(kb)) < 0.8 * h and k is not kb and not party(t) and sum(any(min(b[3], q[3]) - max(b[1], q[1]) > 0.4 * min(b[3] - b[1], q[3] - q[1]) for q in vs) for b in rows) >= 2 for t, k, vs in others)


def cells(K, V, L=()):
    """K：標籤 → 框；V：標籤 → [(框, 文字, 編號)]；L = 這一頁的行 → 要接起來的編號（由上到下）的清單"""
    alone = lambda b: sum(min(b[3], q["box"][3]) - max(b[1], q["box"][1]) > 0.4 * min(b[3] - b[1], q["box"][3] - q["box"][1]) for q in L) == 1      # 這一列沒有別的字      # noqa: E731
    out = []; C = {a: sorted(v, key=lambda z: z[0][1]) for a, v in V.items()}; mid = lambda b: (b[1] + b[3]) / 2      # noqa: E731
    for a, vs in C.items():
        kb = K[a]; hk = max(4.0, kb[3] - kb[1])
        if len(vs) < 2 or vs[0][0][1] < mid(kb): continue
        sib = [q for c, w in C.items() if c != a and abs(mid(K[c]) - mid(kb)) < 2.0 * hk for q, _, _ in w if q[1] > mid(K[c])]      # 同一列欄名的其他欄
        if not sib: continue
        st = [any(min(b[3], q[3]) - max(b[1], q[1]) > 0.4 * min(b[3] - b[1], q[3] - q[1]) for q in sib) for b, _, _ in vs]
        if not st[0]: continue
        step = [y[0][1] - x[0][1] for x, y, p, q in zip(vs, vs[1:], st, st[1:]) if p and q]; row = min(step) if step else 1e9; run = [vs[0]]
        for (x, y), s in zip(zip(vs, vs[1:]), st[1:]):
            h = max(4.0, x[0][3] - x[0][1]); d = y[0][1] - x[0][1]
            if not s and 0.5 * h < d <= 1.8 * h and (d < 0.9 * row or LOW.match(y[1]) and (y[1][0] in "(（" or y[1][0].islower()) and alone(y[0])) and abs(y[0][0] - x[0][0]) <= 1.5 * h and len(re.findall(r"[^\W\d_]", y[1])) >= 2 and len(re.findall(r"[^\W\d_]", x[1])) >= 2 and not LIST.match(y[1]): run.append(y)
            else:
                if 1 < len(run) <= 4: out.append([z[2] for z in run])
                run = [y]
        if 1 < len(run) <= 4: out.append([z[2] for z in run])
    return out


def fixcells(r, stat=None):
    """訓練標籤：把 cells 找到的續行接回上一行（只動整行只有一段的）"""
    S = defaultdict(list); L = r["lines"]; [S[s[5]].append(s) for s in r["spans"]]; by = Counter(s[0] for s in r["spans"]); soft = r.get("soft") or {}; V = defaultdict(list); box = lambda s: L[s[0]]["box"]      # noqa: E731
    own = Counter(b for _, b in r["links"])
    for a, b in r["links"]:
        if a in S and b in S and len(S[b]) == 1 and own[b] == 1 and by[S[b][0][0]] == 1: V[a].append((box(S[b][0]), L[S[b][0][0]]["text"], b))
    M = cells({a: box(S[a][-1]) for a in V}, V, L)
    for ids in M:
        e0, old = ids[0], set(ids[1:])
        for b in old: S[b][0][5] = e0
        r["links"] = [x for x in r["links"] if x[1] not in old]; [soft.pop(str(b), None) for b in ids]
        for d in soft.values():
            for k in ("p", "l"):
                if d.get(k):
                    h2 = defaultdict(float)
                    for i, p in d[k]: h2[e0 if i in old else i] += p
                    d[k] = [[i, round(p, 3)] for i, p in h2.items()]
        if stat is not None: stat.append((r["id"], "欄", [L[S[b][0][0]]["text"] for b in ids]))
    return len(M)


def fix(r, stat=None):
    """→ 改過幾個區塊；直接改 r"""
    S = defaultdict(list); n = 0; by = Counter(s[0] for s in r["spans"]); L = r["lines"]; soft = r.get("soft") or {}
    [S[s[5]].append(s) for s in r["spans"]]; txt = lambda e: " ".join(L[s[0]]["text"][s[1]:s[2]] for s in S[e]); own = {}      # noqa: E731
    for a, b in r["links"]: own.setdefault(b, a)
    whole = {s[0]: s for s in r["spans"] if by[s[0]] == 1 and s[2] - s[1] >= len(L[s[0]]["text"].strip()) - 1}      # 整行只有一段的行
    for a in dict.fromkeys(a for a, _ in r["links"]):
        if a not in S or not party(txt(a)): continue
        V = [s for b in {b for x, b in r["links"] if x == a} for s in S.get(b, ()) if s[3] == 3]
        if not V: continue
        B, s0 = [min(V, key=lambda s: L[s[0]]["box"][1])], None; bx = L[B[0][0]]["box"]; h = max(4.0, bx[3] - bx[1]); kb = L[S[a][0][0]]["box"]
        if B[0][0] not in whole and B[0][0] != S[a][0][0]: continue
        x0 = None if B[0][0] not in whole else bx[0]       # 第一行和標籤同一行（Dodavatel: ACME）→ 左邊界看下一行
        while len(B) < 7:
            p = L[B[-1][0]]["box"]; C = [s for i, s in whole.items() if 0.5 * h < L[i]["box"][1] - p[1] <= 2.0 * h and i not in {q[0] for q in B} and (abs(L[i]["box"][0] - x0) <= 1.5 * h if x0 is not None else kb[0] - 1.5 * h <= L[i]["box"][0] <= p[2])]
            if not C: break
            c = min(C, key=lambda s: L[s[0]]["box"][1]); e, t = c[5], L[c[0]]["text"]; mine = own.get(e) == a or e == B[0][5]
            if c[3] == 2 or BUL.match(t) or (not mine and (e in own or INL.search(t) or (soft.get(str(e)) or {"r": [0] * 4})["r"][2] >= 0.5)): break
            if x0 is None: x0 = L[c[0]]["box"][0]
            B.append(c)
        T = [L[s[0]]["text"][s[1]:s[2]].strip() for s in B]
        if len(B) < 2 or len({s[5] for s in B}) == 1 or sum(bool(re.match(r"\d{3,6}\s?\D", t)) for t in T) == len(T): continue      # 每一行都是郵遞區號開頭 → 好幾個地址
        if all(re.fullmatch(r"[\d\s.,/%€$-]+", t) for t in T): continue
        if column(kb, [L[s[0]]["box"] for s in B], [(txt(k), L[S[k][0][0]]["box"], [L[s[0]]["box"] for x, b in r["links"] if x == k for s in S.get(b, ())]) for k in {x for x, _ in r["links"]} - {a} if k in S]): continue
        e0 = B[0][5]; old = {s[5] for s in B} - {e0}; ids = {s[0] for s in B}; rest = {b for b in old if any(s[0] not in ids for s in S[b])}
        if rest: continue                                  # 有一段跨到區塊外面 → 不動
        for s in B: s[3], s[4], s[5] = 3, -100, e0
        r["links"] = [x for x in r["links"] if x[1] not in old]; [soft.pop(str(b), None) for b in old | {e0}]
        for d in soft.values():
            for k in ("p", "l"):
                if d.get(k):
                    h2 = defaultdict(float)
                    for i, p in d[k]: h2[e0 if i in old else i] += p
                    d[k] = [[i, round(p, 3)] for i, p in h2.items()]
        S[e0] = B; [S.pop(b, None) for b in old]; n += 1
        if stat is not None: stat.append((r["id"], txt(a), T))
    return n


def join(P):
    """系統（或老師）輸出的配對：同一個買賣方、地址標籤底下好幾個上下緊接、左邊對齊的值 → 接成一個。P 的每一組要有 kb、vb（框的清單）→ 新的清單"""
    G, out = defaultdict(list), []
    for i, p in enumerate(P):
        if p.get("vb") and p.get("kb") and party(p["key"]): G[p["key"], tuple(map(float, p["kb"][0]))].append(i)
    gone = set()
    for I in G.values():
        if len(I) < 2: continue
        I = sorted(I, key=lambda i: P[i]["vb"][0][1]); run = [I[0]]; R = []
        for i in I[1:]:
            a, b = P[run[-1]]["vb"][-1], P[i]["vb"][0]; h = max(4.0, a[3] - a[1])
            if 0.5 * h < b[1] - a[1] <= 2.0 * h and abs(b[0] - a[0]) <= 1.5 * h and not BUL.match(P[i]["value"]): run.append(i)
            else: R.append(run); run = [i]
        for run in [*R, run]:
            T = [P[i]["value"] for i in run]
            if len(run) < 2 or len(run) > 7 or all(re.match(r"\d{3,6}\s?\D", x) for x in T) or all(re.fullmatch(r"[\d\s.,/%€$-]+", x) for x in T): continue
            K0, O = P[run[0]]["kb"][0], defaultdict(list); [O[p["key"], tuple(map(float, p["kb"][0]))].extend(p["vb"]) for j, p in enumerate(P) if j not in I and p.get("kb") and p.get("vb")]
            if column(K0, [b for i in run for b in P[i]["vb"]], [(k, b, v) for (k, b), v in O.items()]): continue
            q = P[run[0]]; q = {**q, "value": " ".join(T), "vb": [b for i in run for b in P[i]["vb"]]}
            for k in ("p", "q"):
                if k in q: q[k] = min(P[i][k] for i in run)
            out.append((run[0], q)); gone |= set(run)
    return [q for _, q in sorted(out + [(i, p) for i, p in enumerate(P) if i not in gone], key=lambda x: x[0])]


def joincells(P, L=()):
    """輸出的配對：品項表同一格的續行接起來（cells 的規則）"""
    V, K = defaultdict(list), {}
    for i, p in enumerate(P):
        if p.get("vb") and p.get("kb") and len(p["vb"]) == 1: k = p["key"], tuple(map(float, p["kb"][-1])); K[k] = p["kb"][-1]; V[k].append((p["vb"][0], p["value"], i))
    gone, new = set(), {}
    for I in cells(K, V, L):
        q = {**P[I[0]], "value": " ".join(P[i]["value"] for i in I), "vb": [b for i in I for b in P[i]["vb"]]}; [q.update({k: min(P[i][k] for i in I)}) for k in ("p", "q") if k in q]; new[I[0]] = q; gone |= set(I)
    return [new.get(i, p) for i, p in enumerate(P) if i in new or i not in gone]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); st, m, k = [], 0, 0
    with open(_a[2], "w", encoding="utf-8") as fo:
        for l in open(_a[1], encoding="utf-8"):
            r = json.loads(l); q = fix(r, st) + (fixcells(r, st) if r["id"].startswith("web_") else 0); m += bool(q); k += 1; fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{_a[2]} {k} 份，改了 {m} 份、{len(st)} 個區塊")
    if len(_a) > 3:
        import random
        random.Random(5).shuffle(st); [print(i.split("_")[1], "｜", a, "｜", T) for i, a, T in st[:int(_a[3])]]
