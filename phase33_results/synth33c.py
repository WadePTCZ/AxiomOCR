"""Phase 33（200）：外文單據的合成資料（收據、車票 / 登機證 / 入場券、請款單、表單 / 標示；英德法西義葡日韓簡中），照我們自己的標註規則。
原因：公開資料集各有各的標法（「Date: 26-Aug-2019」整行當成值…），照我們規則標的外文訓練資料只有 64 份。
版型來源：一般常識裡這幾類單據的樣子；標籤用 lex33 同一套欄名。沒有看驗收集、也沒有看驗證頁的影像。
標註規則 = D:/p33/anno/RULES.md：印出來的標籤 → 值；稅率屬於標籤（VAT 7% → 1.23）；幣別跟著金額；沒有標籤的店名 / 品項 / 日期 = other；表格 = 欄名 → 每一格；雙語標籤兩段是同一個 key。
只有文字行 ＋ 框 ＋ 標籤，不畫影像。  python -I synth33c.py --n 2000 --out D:/p33/extra/synth_intl/train.jsonl [--show 3]"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synth33 as S                                        # noqa: E402
from synth33 import CITY, Page, cw, dig, pick               # noqa: E402,F401

R = S.R
S.CONF.update({"0": "0O", "1": "1l", "5": "5S", "8": "8B", "o": "o0", "l": "l1", "i": "il", "ü": "uü", "é": "eé", "ä": "aä", "ö": "oö", "ß": "ßB", "m": "mn"})
MON = {"en": "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()}
# 語言 → (幣別寫法, 小數逗號, 姓, 名, 公司字尾, 路名, 城市, 品項)
LOC = {
    "en": (["$", "£", "RM ", "USD ", "€", "S$", ""], False, "Smith Johnson Brown Tan Lee Wilson Clark Kumar Wong Miller".split(), "James Mary David Aisha Daniel Emma Ravi Grace Peter Linda".split(), ["Ltd", "Inc.", "Sdn Bhd", "LLC", "Co.", "Store", "Cafe"],
           ["High Street", "Main St", "Jalan Ampang", "Park Avenue", "Church Rd", "5th Ave"], ["London SW1A 1AA", "Springfield, IL 62701", "50450 Kuala Lumpur", "Singapore 238801", "Boston, MA 02110"],
           ["Coffee", "Latte L", "Chicken Rice", "Notebook A5", "Milk 1L", "Bagel", "T-Shirt", "Battery AA", "Fish & Chips", "USB Cable", "Green Tea", "Printer Paper", "Service fee", "Consulting", "Cheeseburger"]),
    "de": (["€", "EUR ", "CHF ", ""], True, "Müller Schmidt Weber Fischer Wagner Becker Hoffmann".split(), "Hans Anna Klaus Petra Jürgen Sabine Lukas".split(), ["GmbH", "AG", "e.K.", "KG", "Bäckerei", "Apotheke"],
           ["Hauptstraße", "Bahnhofstr.", "Schillerweg", "Am Markt"], ["10115 Berlin", "80331 München", "50667 Köln", "8001 Zürich"], ["Brötchen", "Kaffee groß", "Mineralwasser", "Bratwurst", "Vollmilch 1L", "Pfand", "Tageskarte", "Briefmarke", "Käsekuchen"]),
    "fr": (["€", "EUR ", ""], True, "Martin Bernard Dubois Moreau Laurent Lefèvre".split(), "Jean Marie Pierre Sophie Luc Camille".split(), ["SARL", "SAS", "SA", "Boulangerie", "Pharmacie"], ["rue de Rivoli", "avenue Foch", "place Bellecour", "bd Voltaire"],
           ["75001 Paris", "69002 Lyon", "13001 Marseille", "1000 Bruxelles"], ["Café crème", "Croissant", "Eau minérale", "Baguette", "Menu du jour", "Fromage", "Timbre", "Jus d'orange"]),
    "es": (["€", "$", "EUR ", "S/ ", ""], True, "García López Martínez Sánchez Pérez Gómez".split(), "José María Carlos Lucía Juan Ana".split(), ["S.A.", "S.L.", "S.A. de C.V.", "Farmacia", "Restaurante"], ["Calle Mayor", "Av. Libertad", "C/ Alcalá", "Paseo del Prado"],
           ["28013 Madrid", "08002 Barcelona", "Lima 15001", "06000 Ciudad de México"], ["Café solo", "Tortilla", "Agua 50cl", "Bocadillo", "Pan", "Cerveza", "Zumo naranja", "Menú del día"]),
    "it": (["€", "EUR ", ""], True, "Rossi Russo Ferrari Esposito Bianchi Romano".split(), "Marco Giulia Luca Anna Paolo Chiara".split(), ["S.r.l.", "S.p.A.", "S.n.c.", "Trattoria", "Farmacia"], ["Via Roma", "Corso Italia", "Piazza Garibaldi", "Viale Europa"],
           ["00184 Roma", "20121 Milano", "50123 Firenze"], ["Caffè", "Cappuccino", "Pizza Margherita", "Acqua naturale", "Panino", "Gelato", "Coperto", "Birra media"]),
    "pt": (["€", "R$ ", "EUR ", ""], True, "Silva Santos Oliveira Souza Pereira Costa".split(), "João Maria Pedro Ana Rui Beatriz".split(), ["Lda", "S.A.", "Ltda", "ME", "Padaria", "Farmácia"], ["Rua Augusta", "Av. da Liberdade", "Rua XV de Novembro"],
           ["1100-053 Lisboa", "4000-322 Porto", "01310-100 São Paulo"], ["Café", "Pastel de nata", "Água 33cl", "Sandes mista", "Bifana", "Sumo laranja", "Pão"]),
    "ja": (["¥", "￥", ""], False, list("佐鈴高田渡伊山中小加"), "太郎 花子 一郎 美咲 健太 陽子".split(), ["株式会社", "有限会社", "商店", "食堂"], ["中央1丁目", "本町2-3", "駅前通4-5"], ["東京都千代田区", "大阪市北区", "京都市下京区", "札幌市中央区"],
           ["ホットコーヒー", "おにぎり鮭", "緑茶500ml", "ラーメン", "餃子", "食パン", "牛乳", "レジ袋", "弁当", "切手"]),
    "ko": (["₩", "", ""], False, list("김이박최정강조윤"), "민수 지영 서준 하은 도윤 수빈".split(), ["(주)", "상사", "마트", "식당", "카페"], ["세종대로 110", "강남대로 396", "해운대로 570"], ["서울특별시 중구", "부산광역시 해운대구", "경기도 성남시"],
           ["아메리카노", "김치찌개", "비빔밥", "우유 1L", "생수 500ml", "라면", "삼각김밥", "종이컵", "불고기"]),
    "cn": (["¥", "￥", ""], False, list("王李張劉陳楊黃趙"), "偉 芳 娜 秀英 敏 靜 磊 強".split(), ["有限公司", "超市", "餐飲店", "藥房"], ["人民路88號", "建設大道120號", "中山北路5號"], ["北京市朝陽區", "上海市徐匯區", "廣州市天河區"],
           ["礦泉水", "拿鐵咖啡", "牛肉麵", "麵包", "酸奶", "文件袋", "感冒靈", "水餃"]),
}
# 欄位 → 各語言的標籤同義詞
F = {
    "date": {"en": "Date|Invoice Date|Date|Issue Date|Transaction Date|DATE", "de": "Datum|Datum|Rechnungsdatum|Belegdatum", "fr": "Date|Date|Émis le|Date de facture", "es": "Fecha|Fecha|Fecha de emisión", "it": "Data|Data|Data di emissione", "pt": "Data|Data|Data de emissão", "ja": "日付|取引日|発行日|日時", "ko": "날짜|일자|거래일시|판매일시|발행일", "cn": "日期|交易日期|開票日期|消費時間"},
    "time": {"en": "Time|TIME|Trans Time", "de": "Uhrzeit|Zeit", "fr": "Heure|Heure", "es": "Hora|Hora", "it": "Ora|Ora", "pt": "Hora|Hora", "ja": "時刻|時間", "ko": "시간|시각", "cn": "時間|交易時間"},
    "no": {"en": "Receipt No.|Invoice No|Receipt #|Bill No.|Check #|Trans No.|Order No|Ticket No.|Ref No|Document No", "de": "Bon-Nr.|Beleg-Nr.|Rechnungs-Nr.|Rechnungsnummer|Bestell-Nr.", "fr": "Facture N°|N° ticket|Reçu N°|N° de facture", "es": "Factura Nº|Nº Ticket|Recibo N°|Nº de factura", "it": "Fattura N.|Documento N.|N. fattura|Scontrino", "pt": "Fatura Nº|Recibo Nº|Nº da fatura", "ja": "伝票番号|レシート番号|取引番号|請求書番号", "ko": "영수증번호|전표번호|거래번호|주문번호", "cn": "單號|流水單號|訂單號|發票號碼"},
    "tel": {"en": "Tel|TEL|Phone|Tel No.|Telephone", "de": "Tel.|Telefon|Tel", "fr": "Tél|Tél.|Téléphone", "es": "Tel.|Teléfono|Telf.", "it": "Tel.|Telefono|Tel", "pt": "Tel.|Telefone|Telef.", "ja": "TEL|電話|電話番号", "ko": "전화|전화번호|TEL", "cn": "電話|聯繫電話|Tel"},
    "fax": {"en": "Fax|FAX", "de": "Fax|Telefax", "fr": "Fax|Télécopie", "es": "Fax", "it": "Fax", "pt": "Fax", "ja": "FAX", "ko": "팩스|FAX", "cn": "傳真"},
    "tax_id": {"en": "GST No|VAT No.|VAT Reg No|GST Reg. No.|Tax ID|ABN|EIN|Co. Reg. No.", "de": "USt-IdNr.|Steuernummer|St.-Nr.|UID-Nr.", "fr": "SIRET|N° TVA|RCS|TVA intracommunautaire", "es": "NIF|CIF|RUC|RFC|C.I.F.", "it": "P. IVA|Partita IVA|P.IVA|C.F.", "pt": "NIF|CNPJ|Contribuinte|CPF", "ja": "登録番号", "ko": "사업자번호|사업자등록번호", "cn": "納稅人識別號|稅號"},
    "cashier": {"en": "Cashier|Server|Served By|Clerk|Operator", "de": "Kassierer|Bediener|Es bediente Sie", "fr": "Caissier|Serveur|Servi par|Vendeur", "es": "Cajero|Le atendió|Vendedor|Atendido por", "it": "Operatore|Cassiere", "pt": "Operador|Vendedor|Atendido por", "ja": "担当|担当者|責任者", "ko": "계산원|담당자|담당", "cn": "收銀員|操作員|收款員"},
    "till": {"en": "Register|Till|Terminal|POS|Store #|Table|Reg", "de": "Kasse|Filiale|Tisch|Kassen-Nr.", "fr": "Caisse|Table|Magasin", "es": "Caja|Mesa|Tienda", "it": "Cassa|Tavolo", "pt": "Caixa|Mesa|Loja", "ja": "レジ|レジNo|テーブル|店舗", "ko": "POS|테이블|매장", "cn": "收銀台|桌號|門店|台號"},
    "sub": {"en": "Subtotal|Sub Total|SUBTOTAL|Sub-Total|Net Total", "de": "Zwischensumme|Netto|Nettobetrag", "fr": "Sous-total|Total HT|Montant HT", "es": "Subtotal|Base imponible", "it": "Subtotale|Imponibile", "pt": "Subtotal|Base de cálculo", "ja": "小計|税抜金額", "ko": "소계|공급가액|과세금액", "cn": "小計|合計"},
    "tax": {"en": "Tax|Sales Tax|VAT|GST|Service Charge", "de": "MwSt|MwSt.|USt.", "fr": "TVA", "es": "IVA|I.V.A.", "it": "IVA|di cui IVA", "pt": "IVA|ICMS", "ja": "消費税|内消費税|内税", "ko": "부가세|부가가치세|세액", "cn": "稅額|增值稅"},
    "total": {"en": "Total|TOTAL|Grand Total|Total Amount|Amount Due|Total Due|BALANCE DUE", "de": "Summe|Gesamt|Gesamtbetrag|SUMME|Zu zahlen|Total", "fr": "Total|TOTAL TTC|Net à payer|Total à payer|Montant TTC", "es": "Total|TOTAL|Total a pagar|Importe total", "it": "Totale|TOTALE COMPLESSIVO|TOTALE EURO|Totale da pagare", "pt": "Total|TOTAL|Total a pagar|Valor total", "ja": "合計|合計金額|お買上計|総合計", "ko": "합계|합계금액|총액|결제금액|받을금액", "cn": "合計|應收款|總計|應付金額"},
    "cash": {"en": "Cash|CASH|Cash Tendered|Amount Paid|Tendered", "de": "Bar|Gegeben|Geg. Bar", "fr": "Espèces|ESPECES", "es": "Efectivo|Entregado", "it": "Contanti|Contante|Pagamento contante", "pt": "Dinheiro|Numerário|Entregue", "ja": "お預り|お預かり|現金|お預り金額", "ko": "현금|받은금액|받은돈", "cn": "現金|實收款|支付寶|微信"},
    "change": {"en": "Change|CHANGE|Change Due", "de": "Rückgeld|Zurück", "fr": "Rendu|Rendu monnaie", "es": "Cambio|Su cambio|Vuelto", "it": "Resto", "pt": "Troco", "ja": "お釣り|おつり|お釣", "ko": "거스름돈|거스름", "cn": "找零"},
    "card": {"en": "Card No|Card Number|Card|Acct", "de": "Karte|Kartennummer|Kartennr.", "fr": "Carte|N° carte", "es": "Tarjeta|Nº tarjeta", "it": "Carta|N. carta", "pt": "Cartão|Nº cartão", "ja": "カード番号|会員番号", "ko": "카드번호|회원번호", "cn": "卡號|會員卡號"},
    "auth": {"en": "Auth Code|Approval Code|Auth No|Trace No|Batch No", "de": "Genehmigungs-Nr.|TA-Nr.|Terminal-ID", "fr": "N° autorisation|N° terminal", "es": "Autorización|Nº operación", "it": "Autorizzazione|N. operazione|TML", "pt": "Autorização|Nº terminal", "ja": "承認番号|端末番号", "ko": "승인번호|단말기번호|가맹점번호", "cn": "授權碼|終端號|批次號"},
    "count": {"en": "Items|No. of Items|Item Count|Total Items|Guests", "de": "Anzahl Artikel|Artikel|Gäste", "fr": "Nombre d'articles|Couverts", "es": "Artículos|Comensales", "it": "N. pezzi|Coperti", "pt": "Nº artigos|Itens", "ja": "点数|お買上点数|人数", "ko": "수량합계|인원", "cn": "數量合計|人數|件數"},
    # 票
    "from": {"en": "From|FROM|Origin|Depart", "de": "Von|VON", "fr": "De|Départ", "es": "Origen|Desde|Salida", "it": "Da|Partenza", "pt": "Origem|De|Partida", "ja": "出発地|発駅|乗車駅", "ko": "출발|출발역|출발지", "cn": "始發站|出發地"},
    "to": {"en": "To|TO|Destination", "de": "Nach|NACH", "fr": "À|Arrivée|Destination", "es": "Destino|Hasta|Llegada", "it": "A|Arrivo", "pt": "Destino|Para|Chegada", "ja": "到着地|着駅|降車駅", "ko": "도착|도착역|도착지", "cn": "到達站|目的地"},
    "dep": {"en": "Departure|Departure Time|Departs|Dep", "de": "Abfahrt|Ab", "fr": "Départ|Heure de départ", "es": "Salida|Hora de salida", "it": "Partenza|Ora partenza", "pt": "Partida|Hora de partida", "ja": "出発時刻|発車時刻", "ko": "출발시각|출발시간", "cn": "開車時間|起飛時間"},
    "arr": {"en": "Arrival|Arrival Time|Arrives", "de": "Ankunft|An", "fr": "Arrivée|Heure d'arrivée", "es": "Llegada|Hora de llegada", "it": "Arrivo|Ora arrivo", "pt": "Chegada|Hora de chegada", "ja": "到着時刻", "ko": "도착시각|도착시간", "cn": "到達時間"},
    "vehicle": {"en": "Train|Flight|Flight No|Train No.|Bus No|Service", "de": "Zug|Zug-Nr.|Flug", "fr": "Train|Vol|Train N°", "es": "Tren|Vuelo", "it": "Treno|Volo", "pt": "Comboio|Voo|Trem", "ja": "列車名|便名|列車番号", "ko": "열차|열차번호|편명", "cn": "車次|航班|航班號"},
    "coach": {"en": "Coach|Car|Carriage|Gate|Section", "de": "Wagen|Block", "fr": "Voiture|Porte", "es": "Coche|Puerta|Vagón", "it": "Carrozza|Settore", "pt": "Carruagem|Portão|Setor", "ja": "号車|搭乗口", "ko": "호차|게이트|탑승구", "cn": "車廂|登機口|檢票口"},
    "seat": {"en": "Seat|Seat No|SEAT|Seat No.", "de": "Platz|Sitzplatz|Sitz", "fr": "Place|Siège", "es": "Asiento|Plaza|Butaca", "it": "Posto|Posti", "pt": "Lugar|Assento|Poltrona", "ja": "座席|席番|座席番号", "ko": "좌석|좌석번호", "cn": "座位|座位號"},
    "row": {"en": "Row|Aisle", "de": "Reihe", "fr": "Rang|Rangée", "es": "Fila", "it": "Fila", "pt": "Fila", "ja": "列", "ko": "열", "cn": "排號"},
    "class": {"en": "Class|Class|Ticket Type|Category", "de": "Klasse|Kategorie", "fr": "Classe|Catégorie", "es": "Clase|Tarifa", "it": "Classe|Tariffa", "pt": "Classe|Tarifa", "ja": "クラス|券種", "ko": "등급|권종", "cn": "席別|艙位|票種"},
    "price": {"en": "Price|Fare|Ticket Price|Amount", "de": "Preis|Fahrpreis|Betrag", "fr": "Prix|Tarif|Montant", "es": "Precio|Importe", "it": "Prezzo|Importo", "pt": "Preço|Valor", "ja": "運賃|料金|金額", "ko": "운임|요금|금액", "cn": "票價|金額"},
    "pax": {"en": "Passenger|Passenger Name|Name|Name of Passenger", "de": "Reisende|Name|Fahrgast", "fr": "Passager|Nom du passager|Voyageur", "es": "Pasajero|Nombre del pasajero|Nombre", "it": "Passeggero|Nome del passeggero", "pt": "Passageiro|Nome do passageiro", "ja": "お名前|氏名|搭乗者名", "ko": "승객명|성명|이름", "cn": "乘客姓名|姓名|旅客姓名"},
    "ref": {"en": "Booking Ref|PNR|Booking Reference|Confirmation No|Record Locator|Seq No", "de": "Auftragsnummer|Buchungsnummer", "fr": "Dossier|Réservation|N° de réservation", "es": "Localizador|Reserva", "it": "PNR|Codice prenotazione", "pt": "Reserva|Código de reserva", "ja": "予約番号|確認番号", "ko": "예약번호|승차권번호", "cn": "訂單號|票號"},
    "valid": {"en": "Valid Until|Valid|Valid From|Expires", "de": "Gültig bis|Gültig ab|Gültig am", "fr": "Valable jusqu'au|Valable le", "es": "Válido hasta|Válido", "it": "Valido fino al|Valido il", "pt": "Válido até|Validade", "ja": "有効期限|有効期間", "ko": "유효기간", "cn": "有效期|有效期至"},
    # 請款單 / 表單
    "cust": {"en": "Customer|Customer Name|Client|Name|Company", "de": "Kunde|Name|Firma", "fr": "Client|Nom|Société", "es": "Cliente|Nombre|Razón social", "it": "Cliente|Nome e cognome|Ragione sociale", "pt": "Cliente|Nome|Razão social", "ja": "お客様名|会社名|氏名", "ko": "고객명|상호|성명", "cn": "客戶名稱|購買方|公司名稱"},
    "cust_no": {"en": "Customer ID|Customer No.|Account No|Account Number|Client ID", "de": "Kunden-Nr.|Kundennummer", "fr": "N° client|Code client", "es": "Nº Cliente|Código cliente", "it": "Codice cliente", "pt": "Nº cliente", "ja": "お客様番号|会員番号", "ko": "고객번호|회원번호", "cn": "客戶編號|戶號"},
    "addr": {"en": "Address|Delivery Address|Ship To|Bill To|Location", "de": "Anschrift|Adresse|Lieferadresse", "fr": "Adresse|Adresse de livraison", "es": "Dirección|Domicilio", "it": "Indirizzo|Residenza", "pt": "Endereço|Morada", "ja": "住所|所在地", "ko": "주소", "cn": "地址|單位地址"},
    "due": {"en": "Due Date|Payment Due|Terms", "de": "Fällig am|Zahlbar bis", "fr": "Échéance|Date d'échéance", "es": "Vencimiento|Fecha de vencimiento", "it": "Scadenza", "pt": "Vencimento|Data de vencimento", "ja": "支払期限|お支払期限", "ko": "납부기한|결제기한", "cn": "付款期限|到期日"},
    "email": {"en": "Email|E-mail|Email Address", "de": "E-Mail", "fr": "Courriel|E-mail", "es": "Correo electrónico|Email", "it": "E-mail", "pt": "E-mail", "ja": "メール|E-mail", "ko": "이메일|E-mail", "cn": "郵箱|電子郵件"},
    "bank": {"en": "IBAN|Account No.|Swift Code|Sort Code", "de": "IBAN|BIC|Konto-Nr.", "fr": "IBAN|BIC", "es": "IBAN|Nº de cuenta", "it": "IBAN|Conto", "pt": "IBAN|Conta", "ja": "口座番号", "ko": "계좌번호", "cn": "銀行賬號|開戶行及賬號"},
    "dob": {"en": "Date of Birth|DOB|Birth Date", "de": "Geburtsdatum|geb. am", "fr": "Date de naissance|Né(e) le", "es": "Fecha de nacimiento", "it": "Data di nascita|Nato il", "pt": "Data de nascimento", "ja": "生年月日", "ko": "생년월일", "cn": "出生日期"},
    "job": {"en": "Position|Title|Department|Occupation", "de": "Beruf|Abteilung", "fr": "Profession|Service", "es": "Profesión|Departamento", "it": "Professione|Reparto", "pt": "Profissão|Departamento", "ja": "職業|部署名|役職", "ko": "직업|부서|직위", "cn": "職業|部門|職務"},
    "note": {"en": "Remarks|Notes|Subject|Purpose|Comments", "de": "Bemerkung|Betreff|Verwendungszweck", "fr": "Objet|Remarques|Observations", "es": "Observaciones|Asunto|Concepto", "it": "Oggetto|Note|Causale", "pt": "Observações|Assunto", "ja": "備考|件名|摘要", "ko": "비고|적요", "cn": "備註|摘要|用途"},
    "model": {"en": "Model|Model No.|Part No.|Serial No.|S/N|Product Code|Lot No.", "de": "Modell|Typ|Serien-Nr.|Art.-Nr.", "fr": "Modèle|Référence|N° de série|N° de lot", "es": "Modelo|Nº de serie|Lote|Referencia", "it": "Modello|Matricola|Lotto", "pt": "Modelo|Nº de série|Lote", "ja": "型番|製造番号|品番", "ko": "모델명|제조번호|품번", "cn": "型號|產品編號|批號"},
    "weight": {"en": "Net Weight|Weight|Gross Weight|Net Wt.|Volume", "de": "Gewicht|Nettogewicht|Inhalt", "fr": "Poids|Poids net|Contenance", "es": "Peso|Peso neto|Contenido neto", "it": "Peso|Peso netto", "pt": "Peso|Peso líquido", "ja": "内容量|重量", "ko": "내용량|중량", "cn": "淨重|淨含量|重量"},
    "exp": {"en": "Expiry Date|Best Before|EXP|Use By|Mfg Date", "de": "Mindestens haltbar bis|Verwendbar bis|Haltbar bis", "fr": "À consommer avant le|DLC", "es": "Caducidad|Fecha de caducidad|Consumir antes de", "it": "Da consumarsi entro|Scadenza", "pt": "Validade|Consumir até", "ja": "賞味期限|消費期限", "ko": "유통기한|제조일자", "cn": "生產日期|保質期|有效期至"},
    "origin": {"en": "Made In|Country of Origin|Origin|Manufacturer", "de": "Hergestellt in|Hersteller|Herkunft", "fr": "Origine|Fabriqué en|Fabricant", "es": "Origen|Fabricado en|Fabricante", "it": "Origine|Prodotto in|Produttore", "pt": "Origem|Fabricado em", "ja": "原産国名|製造者|販売者", "ko": "원산지|제조원", "cn": "產地|製造商|生產廠家"},
}
HEAD = {"en": ["Description|Item|Product|Particulars|Description of Goods|Service", "Qty|Quantity|QTY|Units|Hours", "Unit Price|Price|Rate|U/Price|Price Each", "Amount|Total|Line Total|AMOUNT|Ext. Price"],
        "de": ["Bezeichnung|Artikel|Beschreibung", "Menge|Anzahl", "Einzelpreis|E-Preis|Preis", "Betrag|Gesamt|Gesamtpreis"], "fr": ["Désignation|Description|Article|Libellé", "Qté|Quantité", "P.U.|Prix unitaire|PU HT", "Montant|Total HT|Prix"],
        "es": ["Descripción|Artículo|Concepto|Producto", "Cant.|Cantidad|Uds", "Precio|P. Unit.|Precio unitario", "Importe|Total"], "it": ["Descrizione|Articolo", "Q.tà|Quantità|Qta", "Prezzo|Prezzo unitario", "Importo|Totale"],
        "pt": ["Descrição|Artigo|Produto", "Qtd|Quantidade|Qtd.", "Preço|P. Unit.|Valor unitário", "Total|Valor|Valor total"], "ja": ["品名|商品名|内容|品目", "数量|個数", "単価", "金額|価格|小計"], "ko": ["상품명|품명|품목|메뉴명", "수량", "단가", "금액|합계금액"],
        "cn": ["品名|商品名稱|貨物或應稅勞務名稱|項目", "數量", "單價", "金額|小計"]}
TITLE = {"en": "RECEIPT|INVOICE|TAX INVOICE|BOARDING PASS|TICKET|APPLICATION FORM|PURCHASE ORDER|Sales Receipt", "de": "RECHNUNG|QUITTUNG|KASSENBON|Fahrkarte|EINTRITTSKARTE|Antrag", "fr": "FACTURE|REÇU|TICKET DE CAISSE|BILLET|Demande", "es": "FACTURA|RECIBO|FACTURA SIMPLIFICADA|BILLETE|Solicitud",
         "it": "FATTURA|RICEVUTA|DOCUMENTO COMMERCIALE|BIGLIETTO|Domanda", "pt": "FATURA|RECIBO|FATURA SIMPLIFICADA|BILHETE|Requerimento", "ja": "領収書|領収証|レシート|請求書|乗車券|申込書|特急券", "ko": "영수증|신용카드 매출전표|승차권|입장권|신청서|거래명세서", "cn": "收據|銷售小票|增值稅普通發票|車票|登機牌|申請表"}
THX = {"en": "Thank you, please come again!|Goods sold are not refundable|Customer Copy|www.shop.com|All prices in local currency", "de": "Vielen Dank für Ihren Einkauf!|Es gelten unsere AGB|Kundenbeleg", "fr": "Merci de votre visite|A bientôt|Ticket à conserver", "es": "Gracias por su visita|Conserve su ticket", "it": "Grazie e arrivederci|Conservare lo scontrino",
       "pt": "Obrigado pela sua visita|Volte sempre", "ja": "ありがとうございました|またのご来店をお待ちしております|上記正に領収いたしました", "ko": "감사합니다|교환 및 환불은 7일 이내|이용해 주셔서 감사합니다", "cn": "謝謝惠顧|歡迎下次光臨|請妥善保管小票"}
# 勾選：群組標籤 → 選項
CAPS = {"en": ["Sex|Gender:Male|Female", "US Citizen|Smoker|Member:Yes|No", "Marital Status:Single|Married|Other", "Payment Method|Payment|Pay by:Cash|Credit Card|Cheque", "Type|Application Type:New|Renewal|Change"],
        "de": ["Geschlecht:männlich|weiblich", "Mitglied|Raucher:Ja|Nein", "Zahlungsart:Bar|Karte|Überweisung"], "fr": ["Sexe:Masculin|Féminin", "Assuré|Membre:Oui|Non", "Mode de paiement:Espèces|Chèque|Carte"], "es": ["Sexo:Masculino|Femenino", "Afiliado|Socio:Sí|No", "Forma de pago:Efectivo|Tarjeta"],
        "it": ["Sesso:Maschio|Femmina", "Socio:Sì|No", "Pagamento:Contanti|Carta"], "pt": ["Sexo:Masculino|Feminino", "Sócio:Sim|Não", "Pagamento:Dinheiro|Cartão"], "ja": ["性別:男|女", "会員:有|無", "お支払方法:現金|カード|振込"], "ko": ["성별:남|여", "회원여부:예|아니오", "결제방법:현금|카드"], "cn": ["性別:男|女", "是否會員:是|否", "付款方式:現金|轉賬|支票"]}
TAXT = {"en": ["GST Summary|Tax Code|VAT Rate|Tax Summary", "Amount|Net|Amt(RM)|Net Amt", "Tax|VAT|Tax(RM)|GST", "Gross|Total"], "de": ["MwSt|Satz|MwSt-Satz", "Netto", "Steuer|MwSt", "Brutto"], "fr": ["Taux|TVA|Code TVA", "HT|Base HT", "TVA|Montant TVA", "TTC"], "es": ["% IVA|Tipo", "Base|Base Imp.", "Cuota|IVA", "Total"], "it": ["Aliquota|% IVA", "Imponibile", "Imposta", "Totale"], "pt": ["Taxa|% IVA", "Base|Incidência", "IVA", "Total"]}


class Sheet(Page):
    def row(s, frags, h=None, dy=0.0):
        """欄寬不夠時把後面的片段往右推（真的單據不會重疊）；之後照 Page 依空隙黏成 OCR 行。"""
        hh, end, out = h or s.h, None, []
        for x, parts in sorted(frags, key=lambda f: f[0]):
            if end is not None and x < end + .5 * hh:
                x = end + R.uniform(.6, 2.2) * hh
            end = x + s.w("".join(q[0] for q in parts), hh); out.append((x, parts))
        super().row(out, h, dy)


class Doc:
    def __init__(s, lg, w=None):
        s.g, s.p = lg, Sheet(w)
        s.cur, s.comma, s.sn, s.gn, s.co, s.rd, s.ct, s.it = LOC[lg]
        s.c = pick(*s.cur); s.post = s.comma and s.c.strip() in ("€", "EUR", "CHF") and R.random() < .5; s.dec = lg not in ("ja", "ko")
        s.df = R.randrange(6); s.sfx = pick(":", ":", ": ", "", " ", " :", "：" if lg in ("ja", "cn", "ko") else ":")
        s.p.sep = s.sfx; s.case = lg not in ("ja", "ko", "cn") and R.random() < .3

    def k(s, f):
        t = pick(*F[f][s.g].split("|"))
        return t.upper() if s.case else t

    def num(s, v):
        if not s.dec:
            return f"{int(v):,}"
        t = f"{v:,.2f}" if v >= 1000 and R.random() < .8 else f"{v:.2f}"
        return t.translate(str.maketrans(",.", ".,")) if s.comma else t

    def amt(s, v):
        n = s.num(v)
        return n + " " + s.c.strip() if s.post else s.c + n + ("원" if s.g == "ko" and not s.c and R.random() < .4 else "円" if s.g == "ja" and not s.c and R.random() < .5 else "")

    def date(s):
        y, m, d = R.randint(2003, 2026), R.randint(1, 12), R.randint(1, 28)
        if s.g in ("ja", "ko", "cn"):
            u = {"ja": "年月日", "cn": "年月日", "ko": "년월일"}[s.g]
            return [f"{y}年{m}月{d}日" if s.g != "ko" else f"{y}{u[0]} {m}{u[1]} {d}{u[2]}", f"{y}/{m:02d}/{d:02d}", f"{y}-{m:02d}-{d:02d}", f"{y}.{m:02d}.{d:02d}", f"{y}/{m}/{d}", f"{y}-{m:02d}-{d:02d}"][s.df]
        if s.g == "en":
            return [f"{d:02d}/{m:02d}/{y}", f"{MON['en'][m - 1]} {d}, {y}", f"{d:02d}-{MON['en'][m - 1]}-{y}", f"{m:02d}/{d:02d}/{y % 100:02d}", f"{y}-{m:02d}-{d:02d}", f"{d} {MON['en'][m - 1].upper()} {y}"][s.df]
        return [f"{d:02d}.{m:02d}.{y}", f"{d:02d}/{m:02d}/{y}", f"{d:02d}.{m:02d}.{y % 100:02d}", f"{d:02d}-{m:02d}-{y}", f"{d:02d}/{m:02d}/{y % 100:02d}", f"{y}-{m:02d}-{d:02d}"][s.df]

    def tm(s):
        h, m = R.randint(0, 23), R.randint(0, 59)
        if s.g == "en" and R.random() < .35:
            return f"{h % 12 or 12}:{m:02d}" + pick(" PM", "PM", " AM", "pm")
        return f"{h:02d}:{m:02d}" + (f":{R.randint(0, 59):02d}" if R.random() < .4 else " Uhr" if s.g == "de" and R.random() < .3 else "")

    def name(s):
        a, b = pick(*s.sn), pick(*s.gn)
        return a + pick("", " ") + b if s.g in ("ja", "ko", "cn") else pick(f"{b} {a}", f"{a}, {b}", f"{b[0]}. {a}", f"{a}/{b} MR".upper(), b, f"{b} {a}".upper())

    def comp(s):
        a = pick(*s.sn)
        w = pick("Star", "Nova", "Central", "Royal", "City", "Alpha", "Sun") if s.g not in ("ja", "ko", "cn") else {"ja": pick("さくら", "東和", "大丸"), "ko": pick("한빛", "대성", "미래"), "cn": pick("華聯", "永輝", "佳樂")}[s.g]
        return (s.co[0] + w + a) if s.g == "ko" and R.random() < .4 else f"{w} {a} {pick(*s.co)}" if s.g not in ("ja", "ko", "cn") else w + pick(*s.co)

    def addr(s):
        if s.g in ("ja", "ko", "cn"):
            return pick(*s.ct) + (" " if s.g == "ko" else "") + pick(*s.rd)
        r = pick(*s.rd)
        return (f"{R.randint(1, 299)} {r}" if s.g in ("en", "fr") else f"{r} {R.randint(1, 199)}") + pick(", ", ", ", " ") + pick(*s.ct)

    def tel(s):
        return pick(f"{dig(2)}-{dig(4)} {dig(4)}", f"({dig(3)}) {dig(3)}-{dig(4)}", f"+{dig(2)} {dig(2)} {dig(7)}", f"0{dig(2)}-{dig(3)}-{dig(4)}", f"0{dig(1)} {dig(2)} {dig(2)} {dig(2)} {dig(2)}", f"0{dig(9)}")

    def id(s, n=None):
        a = "".join(R.choice("ABCDEFGHKLMNPRSTUVWXYZ") for _ in range(R.choice([0, 0, 1, 2, 3])))
        return a + (pick("", "", "-", " ") if a else "") + dig(n or R.randint(3, 10)) + pick("", "", "", f"-{dig(2)}", f"/{dig(2)}")

    def val(s, f):
        """欄位 → 值"""
        g = s.g
        if f in ("date", "dob", "due", "exp"):
            return s.date()
        if f == "valid":
            return s.date() + (pick(" - ", " ~ ", "–") + s.date() if R.random() < .2 else "")
        if f in ("time", "dep", "arr"):
            return s.tm()
        if f in ("tel", "fax"):
            return s.tel()
        if f in ("cashier", "pax"):
            return pick(s.name(), s.name(), dig(R.randint(1, 5))) if f == "cashier" else s.name()
        if f in ("till", "coach", "row", "count"):
            return pick(dig(1), dig(2), dig(2), R.choice("ABCDEFG") + dig(1), dig(3))
        if f == "seat":
            return pick(f"{R.randint(1, 40)}{R.choice('ABCDEF')}", dig(2), f"{R.randint(1, 20)}-{R.choice('ABCD')}", dig(1))
        if f == "class":
            return pick("2", "1", "2.", "Economy", "Y", "Adult", "Standard") if g not in ("ja", "ko", "cn") else {"ja": pick("普通車指定席", "大人", "自由席"), "ko": pick("일반실", "특실", "어른"), "cn": pick("二等座", "經濟艙", "全票")}[g]
        if f in ("from", "to"):
            return pick(*s.ct).split(" ", 1)[-1] if g not in ("ja", "ko", "cn") else {"ja": pick("東京", "新大阪", "博多"), "ko": pick("서울", "부산", "대전"), "cn": pick("上海虹橋", "北京南", "廣州")}[g]
        if f == "vehicle":
            return pick(f"{pick('ICE', 'TGV', 'IC', 'BA', 'LH', 'KTX', 'G', 'NH')} {dig(3)}", dig(4), f"{pick('AK', 'SQ', 'JL', 'AF')}{dig(3)}")
        if f == "price":
            return s.amt(R.uniform(2, 300) if s.dec else R.randint(5, 900) * 100)
        if f in ("cust", "origin"):
            return pick(s.comp(), s.comp(), s.name()) if f == "cust" else pick(s.comp(), pick("China", "Germany", "Japan", "Malaysia", "Italia", "France") if g not in ("ja", "ko", "cn") else pick("中國", "日本", "臺灣") if g != "ko" else "대한민국")
        if f == "addr":
            return s.addr()
        if f == "email":
            return pick("info", "sales", "contact", "service") + "@" + pick("shop", "example", "mail") + pick(".com", ".de", ".org", ".net")
        if f == "bank":
            return pick("DE", "FR", "IT", "ES") + dig(2) + " " + " ".join(dig(4) for _ in range(4)) if R.random() < .6 else dig(R.randint(8, 12))
        if f == "job":
            return pick("Manager", "Engineer", "Sales", "Teacher", "Nurse") if g not in ("ja", "ko", "cn") else {"ja": pick("営業部", "会社員"), "ko": pick("영업부", "회사원"), "cn": pick("銷售部", "經理")}[g]
        if f == "note":
            return pick("Urgent", "Paid in full", "Sample only", "Business trip", "Order " + dig(4)) if g not in ("ja", "ko", "cn") else {"ja": pick("お品代として", "交通費"), "ko": pick("출장비", "식대"), "cn": pick("差旅費", "辦公用品")}[g]
        if f == "weight":
            return pick(f"{R.randint(1, 900)} g", f"{R.randint(1, 60)}.{dig(1)} kg", f"{R.randint(50, 990)}ml", f"{R.randint(1, 5)}L")
        if f == "card":
            return pick("**** **** **** " + dig(4), "XXXXXXXXXXXX" + dig(4), "************" + dig(4))
        return s.id()

    def kv(s, *fs):
        return [(s.k(f), s.val(f)) for f in fs]

    def head(s, n=3):
        """店名 / 地址…（沒有標籤的 = other；電話、稅號有時有標籤）"""
        p = s.p
        p.text(s.comp(), 1, h=p.h * R.uniform(1, 1.7))
        if R.random() < .7:
            p.text(s.addr(), 0)
        for f in R.sample(["tel", "fax", "tax_id", "email"], R.randint(0, n)):
            k, v = s.k(f), s.val(f)
            f2 = p.kv(k, v); w = p.w("".join(a[0] for a in f2))
            p.row([(max(2, (p.x0 + p.x1 - w) / 2) if R.random() < .7 else p.x0, f2)]); p.nl()

    def items(s, hd=.45):
        p, n, tot, rows = s.p, R.randint(1, 7), 0, []
        for _ in range(n):
            q = R.choice([1, 1, 1, 2, 3, 5]); u = round(R.uniform(.5, 90), 2) if s.dec else R.randint(1, 300) * 100
            tot += q * u; rows.append((pick(*s.it) + (" " + dig(2) if R.random() < .1 else ""), q, u, q * u))
        if R.random() < hd:
            H = [pick(*h.split("|")) for h in HEAD[s.g]]
            ks = [0, 1, 2, 3] if R.random() < .6 else [0] + sorted(R.sample([1, 2, 3], R.choice([1, 2])))
            p.table([H[k] for k in ks], [[(a, str(b), s.num(c), s.amt(d) if R.random() < .3 else s.num(d))[k] for k in ks] for a, b, c, d in rows])
        else:
            for a, b, c, d in rows:
                t = s.num(d) + pick("", "", " A", " T")
                x1 = p.x1 - p.w(t)
                if R.random() < .75:
                    p.row([(p.x0, [((f"{b} " if R.random() < .5 else "") + a, 0, p.e())]), (x1, [(t, 0, p.e())])])
                else:
                    p.row([(p.x0, [(a, 0, p.e())])]); p.nl(); p.row([(p.x0 + 2 * p.h, [(f"{b} {pick('x', '@', '×')} {s.num(c)}", 0, p.e())]), (x1, [(t, 0, p.e())])])
                p.nl()
        return tot

    def totals(s, tot):
        rate = pick(5, 6, 7, 10, 19, 20, 21, 8, 13)
        tax, ks = tot * rate / 100, []
        if R.random() < .6:
            ks.append((s.k("sub"), s.amt(tot)))
        if R.random() < .65:
            k = s.k("tax")
            r = pick(f"{rate}%", f"{rate},00%" if s.comma else f"{rate}.0%", f"({rate}%)", f"@ {rate}%")
            ks.append((pick(k, f"{k} {r}", f"{k} {r}", f"{r} {k}"), s.amt(tax)))
        ks.append((s.k("total"), s.amt(tot + tax)))
        if R.random() < .55:
            pay = tot + tax + pick(0, 5, 10, 20) * (1 if s.dec else 500)
            ks += [(s.k("cash"), s.amt(pay)), (s.k("change"), s.amt(pay - tot - tax))]
        if R.random() < .2 and s.c.strip():                # 幣別印在標籤裡：Total (RM)
            c = s.c.strip(); ks = [(f"{k} ({c})" if R.random() < .7 else k, v.replace(c, "").strip()) for k, v in ks]
        if R.random() < .25:
            ks.append((s.k("count"), s.val("count")))
        cur = s.c.strip()
        if cur and not s.post and R.random() < .2:         # 幣別自成一欄（Total    RM      12.00）→ OCR 會讀成兩行，同一個值
            p, xc = s.p, s.p.x0 + (s.p.x1 - s.p.x0) * R.uniform(.45, .7)
            for k, v in ks:
                n = v.replace(cur, "", 1).strip(); a, b = p.e(), p.e(); p.links.append([a, b])
                p.row([(p.x0, [(k + pick(p.sep, ""), 2, a)])] + ([(xc, [(cur, 3, b)])] if v.startswith(cur) else []) + [(p.x1 - p.w(n), [(n, 3, b)])]); p.nl()
        else:
            s.p.kvs(ks, 1, pick("right", "right", "tab", "inline"))
        if R.random() < .15 and s.g in TAXT:               # 稅額彙總表
            n = R.choice([3, 3, 4]); p = s.p; rows = []
            for r in R.sample([0, 5, 6, 7, 10, 19, 20, 21], R.randint(1, 3)):
                b = R.uniform(1, tot + 2); rows.append([pick(f"{r}%", f"SR @ {r}%", f"{'ABCZ'[r % 4]} {r}%", f"{r},00" if s.comma else f"{r}.00"), s.num(b), s.num(b * r / 100), s.num(b * (1 + r / 100))][:n])
            p.table([pick(*h.split("|")) for h in TAXT[s.g][:n]], rows, [p.x0 + (p.x1 - p.x0) * i / n for i in range(n)])

    def foot(s):
        for _ in range(R.randint(0, 2)):
            s.p.text(pick(*THX[s.g].split("|")), 0, pick("c", "l"))


def receipt(lg):
    d = Doc(lg, pick(450, 500, 720, 960)); p = d.p
    d.head()
    if R.random() < .5:
        p.text(pick(*TITLE[lg].split("|")[:3]), 1)
    if R.random() < .2:
        p.row([(p.x0, [(d.date() + " " + d.tm(), 0, p.e())])]); p.nl()       # 沒有標籤的日期時間
    fs = R.sample(["date", "time", "no", "cashier", "till", "card", "count", "ref"], R.randint(2, 6))
    it = d.kv(*fs)
    if R.random() < .3 and "date" in fs:                   # 日期 ＋ 時間共用一個標籤
        i = fs.index("date"); it[i] = (it[i][0], it[i][1] + " " + d.tm())
    r = R.random()
    if r < .15 and len(it) >= 3:                           # 欄名一列、值一列（Date  Time  Num）
        it = it[:R.choice([2, 3, 3, 4])]; p.table([k for k, _ in it], [[v for _, v in it]], [p.x0 + (p.x1 - p.x0) * i / len(it) for i in range(len(it))])
    else:
        p.kvs(it, pick(1, 1, 2), pick("inline", "inline", "inline", "tab"))
    d.totals(d.items(.35))
    if R.random() < .4:
        p.kvs(d.kv(*R.sample(["auth", "card", "tax_id", "tel", "no", "valid"], R.randint(1, 4))), 1, "inline")
    d.foot()
    return d


def ticket(lg):
    d = Doc(lg, pick(500, 960, 1280, 1920)); p = d.p; p.h = p.W / R.uniform(22, 40)
    if R.random() < .7:
        p.text(d.comp(), 1, pick("l", "c")); p.text(pick(*TITLE[lg].split("|")), 1, pick("l", "c"), p.h * 1.3)
    if R.random() < .4:                                    # 沒有標籤的起訖站
        p.row([(p.x0, [(d.val("from"), 0, p.e())]), (p.x0 + (p.x1 - p.x0) * .5, [(d.val("to"), 0, p.e())])], p.h * 1.5); p.nl(1.4)
    fs = R.sample(["from", "to", "date", "dep", "arr", "vehicle", "coach", "seat", "row", "class", "price", "pax", "ref", "valid", "no", "time"], R.randint(4, 12))
    it = d.kv(*fs)
    if lg != "en" and R.random() < .4:                     # 雙語標籤：同一行，或上下兩行（同一個 key）
        E = {f: pick(*F[f]["en"].split("|")) for f in fs}
        if R.random() < .5:
            it = [(k + pick("/", " ", " / ") + E[f], v) for f, (k, v) in zip(fs, it)]
        else:
            for i in range(0, len(it), 2):
                for j, (f, (k, v)) in enumerate(list(zip(fs, it))[i:i + 2]):
                    x = p.x0 + j * (p.x1 - p.x0) * .5; a, b = p.e(), p.e(); p.links.append([a, b])
                    p.row([(x, [(k, 2, a)]), (x + max(p.w(k), p.w(E[f])) + p.h * R.uniform(1.8, 3), [(v, 3, b)])]); p.row([(x, [(E[f], 2, a)])], p.h * .7, dy=p.h * 1.15)
                p.nl(1.9)
            d.foot()
            return d
    c = pick(1, 2, 3, 4) if R.random() < .8 else 2
    if R.random() < .45:                                   # 標籤在上、值在下的一格一格
        for i in range(0, len(it), c):
            q = it[i:i + c]; xs = [p.x0 + (p.x1 - p.x0) * j / c for j in range(c)]; fr, fr2 = [], []
            for x, (k, v) in zip(xs, q):
                a, b = p.e(), p.e(); p.links.append([a, b]); fr.append((x, [(k, 2, a)])); fr2.append((x, [(v, 3, b)]))
            p.row(fr, p.h * .75); p.nl(.85); p.row(fr2, p.h * R.uniform(1, 1.3)); p.nl(1.3)
    else:
        p.kvs(it, c, pick("inline", "inline", "tab", "below"))
    d.foot()
    return d


def invoice(lg):
    d = Doc(lg, pick(960, 1280, 1600, 2000)); p = d.p; p.h = p.W / R.uniform(48, 80)
    if R.random() < .7:
        d.head(4)
    p.text(pick(*TITLE[lg].split("|")[:3]), 1, pick("l", "c", "r"), p.h * 1.6)
    fs = R.sample(["no", "date", "due", "cust_no", "ref", "tel", "email", "tax_id", "cust", "addr", "cashier", "note"], R.randint(4, 10))
    it = d.kv(*fs)
    if R.random() < .5:                                    # 右上角的資訊欄 ＋ 左邊的收件人（標籤在上、值兩三行）
        a, b = p.e(), p.e(); y0 = p.y
        p.links.append([a, b]); k = d.k("addr")
        p.row([(p.x0, [(k + pick(":", ""), 2, a)])]); p.nl()
        for t in (d.comp(), *d.addr().split(", ")):
            p.row([(p.x0, [(t, 3, b)])]); p.nl()
        y1, p.y = p.y, y0
        x = p.x0 + (p.x1 - p.x0) * R.uniform(.52, .62); w = (p.x1 - x) * R.uniform(.4, .6)
        for k, v in it[:6]:
            f = p.kv(k, v); p.row([(x, [f[0]]), (max(x + w, x + p.w(f[0][0]) + .3 * p.h), [f[1]])]); p.nl()
        p.y = max(p.y, y1); p.nl()
    else:
        p.kvs(it, pick(1, 2, 2, 3), pick("inline", "inline", "tab", "below"))
    p.nl(.6); d.totals(d.items(1.0))
    if R.random() < .5:
        p.kvs(d.kv(*R.sample(["bank", "bank", "note", "email", "tel", "due"], R.randint(1, 3))), pick(1, 2), "inline")
    d.foot()
    return d


def form(lg):
    d = Doc(lg, pick(960, 1280, 1600)); p = d.p; p.h = p.W / R.uniform(36, 66)
    label = R.random() < .35                               # 商品標示
    p.text(d.comp() if label else pick(*TITLE[lg].split("|")), 1, h=p.h * 1.5)
    pool = ["model", "weight", "exp", "origin", "no", "tel", "addr", "price", "model", "date"] if label else ["cust", "addr", "tel", "email", "dob", "job", "date", "no", "cust_no", "note", "fax", "tax_id", "valid", "model", "price", "bank"]
    it, c = d.kv(*R.sample(pool, R.randint(4, min(12, len(pool))))), pick(1, 1, 2, 2, 3)
    it = [(k, v if R.random() < .85 else None) for k, v in it]
    i = 0
    while i < len(it):
        n = R.randint(2, 5); p.kvs(it[i:i + n], c if R.random() < .75 else 1, pick("inline", "inline", "tab", "below")); i += n
        if R.random() < .35 and not label:                 # 勾選：群組標籤 → 有勾的選項
            gk, o = pick(*CAPS[lg]).split(":"); o = o.split("|"); t = R.randrange(len(o)); a = p.e(); fr = [(p.x0, [(pick(*gk.split("|")) + p.sep, 2, a)])]; x = p.x0 + p.w(fr[0][1][0][0]) + p.h * 1.5
            on, off = pick(("☑", "☐"), ("■", "□"), ("X", "O"), ("✓", ""), ("V", "□"), ("[X]", "[ ]"))
            for j, w in enumerate(o):
                b = p.e()
                if j == t:
                    p.links.append([a, b])
                fr.append((x, [((on if j == t else off) + pick("", " "), 0, p.e()), (w, 3 if j == t else 0, b)])); x += p.w(w) + p.h * R.uniform(2.2, 5)
            p.row(fr); p.nl()
    if R.random() < .3:
        d.items(1.0)
    if R.random() < .4:
        p.kvs([(pick(*{"en": ["Signature", "Signed"], "de": ["Unterschrift"], "fr": ["Signature"], "es": ["Firma"], "it": ["Firma"], "pt": ["Assinatura"], "ja": ["署名", "印"], "ko": ["서명"], "cn": ["簽名"]}[lg]), None), (d.k("date"), d.date())], 2, "inline")
    d.foot()
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000); ap.add_argument("--out", default="D:/p33/extra/synth_intl/train.jsonl"); ap.add_argument("--seed", type=int, default=20261224); ap.add_argument("--show", type=int, default=0)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8"); R.seed(a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    LG = ["en"] * 6 + ["de", "de", "fr", "fr", "es", "it", "pt", "ja", "ja", "ko", "ko", "cn"]
    K = [receipt] * 7 + [ticket] * 7 + [invoice] * 5 + [form] * 5
    n1 = n2 = 0
    with open(a.out, "w", encoding="utf-8") as fo:
        for i in range(a.n):
            f, lg = R.choice(K), R.choice(LG)
            p = f(lg).p; p.noise = pick(0.0, 0.0, .005, .015, .03)
            r = p.out(f"{f.__name__}_{lg}_{i}"); r["ds"] = "synth_intl"
            n1 += len(r["lines"]); n2 += len(r["links"])
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
            if i < a.show:
                T = {}
                for q in r["spans"]:
                    T[q[5]] = (T[q[5]] + " " if q[5] in T else "") + r["lines"][q[0]]["text"][q[1]:q[2]]
                print("==", r["id"], r["W"], r["H"]); print([l["text"] for l in r["lines"]]); print([(T[x], T[y]) for x, y in r["links"]])
    print(a.n, "份，平均", round(n1 / a.n, 1), "行、", round(n2 / a.n, 1), "組配對 →", a.out)


if __name__ == "__main__":
    main()
