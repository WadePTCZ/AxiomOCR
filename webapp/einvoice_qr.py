"""電子發票證明聯 QR Code → 確定性的真值（不需要模型、沒有幻覺）（Phase 14）。
依財政部「電子發票證明聯一維及二維條碼規格說明」1.9 版（民國 111 年 5 月 10 日）：
左方 QR（前 77 碼固定長度）：發票字軌號碼(10) 開立日期(7，民國 yyyMMdd) 隨機碼(4) 銷售額(8，16 進位；不能分離稅額時 00000000)
  總計額(8，16 進位) 買方統編(8；一般消費者 00000000) 賣方統編(8) 加密驗證資訊(24，AES + Base64)；
  之後以「:」分隔：營業人自行使用區(10) : 二維條碼記載品目筆數 : 交易品目總筆數 : 中文編碼參數(0 Big5 / 1 UTF-8 / 2 Base64 / 3 境外電商)
  : 品名 : 數量 : 單價 : …（左方記不下的接到右方）
右方 QR：以「**」開頭，接續品目。境外電商（編碼參數 3）：銷售額 / 總計額為 00000000，另以 10 碼（8 碼整數 ＋ 2 碼小數，各自 16 進位）記載。
加密驗證資訊需要賣方的 AES 金鑰才能驗證，這裡只讀出、不驗證。"""
import base64
import re
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

LEFT = re.compile(r"^([A-Z]{2}\d{8})(\d{7})(\d{4}|\s{4})([0-9A-Fa-f]{8})([0-9A-Fa-f]{8})(\d{8})(\d{8})(.{24})")


def decode_qr_strings(bgr: np.ndarray) -> List[str]:
    """頁面上所有 QR Code 的內容（OpenCV；原圖、放大 2 倍、二值化各試一次，去重）。"""
    out: List[str] = []
    det = cv2.QRCodeDetector()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    tries = [gray]
    if max(gray.shape) < 2600:
        tries.append(cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
    tries.append(cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10))
    for im in tries:
        try:
            ok, texts, _, _ = det.detectAndDecodeMulti(im)
        except cv2.error:
            ok, texts = False, []
        for t in (texts if ok else []):
            if t and t not in out:
                out.append(t)
        if any(LEFT.match(t or "") for t in out):
            break
    return out


def _decode_names(tokens: List[str], enc: str) -> List[str]:
    if enc == "2":                                   # Base64：整段（含後續品目）是 base64，先解碼再切
        try:
            return base64.b64decode("".join(tokens)).decode("utf-8").split(":")
        except Exception:                            # noqa: BLE001
            return []
    return tokens


def parse(strings: List[str]) -> Optional[Dict[str, Any]]:
    left = next((s for s in strings if LEFT.match(s)), None)
    if left is None:
        return None
    m = LEFT.match(left)
    inv, d, rnd, sales_h, total_h, buyer, seller, enc_info = m.groups()
    y, mo, dd = int(d[:3]) + 1911, int(d[3:5]), int(d[5:7])
    rest = left[77:]
    right = next((s for s in strings if s.startswith("**")), None)
    fields = rest.lstrip(":").split(":") if rest else []
    info = {"invoice_no": inv, "date": f"{y:04d}-{mo:02d}-{dd:02d}", "date_roc": f"{int(d[:3])}/{mo:02d}/{dd:02d}",
            "random": rnd.strip() or None, "sales": int(sales_h, 16) or None, "total": int(total_h, 16),
            "buyer_tax_id": None if buyer == "00000000" else buyer, "seller_tax_id": seller, "verify": enc_info,
            "items": [], "raw_left": left, "raw_right": right}
    if info["sales"] is not None and info["total"] >= info["sales"]:
        info["tax"] = info["total"] - info["sales"]
    if len(fields) >= 4:
        enc = fields[3]
        info["encoding"] = {"0": "Big5", "1": "UTF-8", "2": "Base64", "3": "UTF-8（境外電商）"}.get(enc, enc)
        toks = fields[4:] + ((right[2:].split(":") if enc != "2" else [right[2:]]) if right else [])
        toks = _decode_names(toks, enc) if enc == "2" else toks
        toks = [t for t in toks if t != ""]
        if enc == "3" and len(toks) >= 2:            # 境外電商：先兩個 10 碼金額
            def amt10(x):
                return int(x[:8], 16) + int(x[8:], 16) / 100 if re.fullmatch(r"[0-9A-Fa-f]{10}", x) else None
            info["sales"], info["total"] = amt10(toks[0]), amt10(toks[1])
            toks = toks[2:]
        for i in range(0, len(toks) - 2, 3):
            name, qty, price = toks[i], toks[i + 1], toks[i + 2]
            if re.fullmatch(r"-?\d+(\.\d+)?", qty or "") and re.fullmatch(r"-?\d+(\.\d+)?", price or ""):
                info["items"].append({"desc": name, "qty": qty, "price": price})
    return info


def read_einvoice(bgr: np.ndarray) -> Optional[Dict[str, Any]]:
    s = decode_qr_strings(bgr)
    return parse(s) if s else None


def _selftest():
    """規格書範例（左方：AB11223344…；右方：**口罩:1:210:牛奶:1:25）→ 解析後的值要與規格一致；再編成 QR 圖、讀回來。"""
    L = "AB112233441020523999900000144000001540000000001234567ydXZt4LAN1UHN/j1juVcRA==:**********:3:3:1:乾電池:1:105"
    R = "**口罩:1:210:牛奶:1:25"
    p = parse([L, R])
    assert p["invoice_no"] == "AB11223344" and p["date"] == "2013-05-23" and p["random"] == "9999", p
    assert p["sales"] == 0x144 == 324 and p["total"] == 0x154 == 340 and p["tax"] == 16, p
    assert p["buyer_tax_id"] is None and p["seller_tax_id"] == "01234567", p
    assert [i["desc"] for i in p["items"]] == ["乾電池", "口罩", "牛奶"], p["items"]
    enc = cv2.QRCodeEncoder.create()
    page = np.full((900, 1300, 3), 255, np.uint8)
    for k, s in enumerate((L, R)):
        q = enc.encode(s)
        q = cv2.resize(q, (300, 300), interpolation=cv2.INTER_NEAREST)
        page[100:400, 150 + 500 * k:450 + 500 * k] = cv2.cvtColor(q, cv2.COLOR_GRAY2BGR) if q.ndim == 2 else q
    got = read_einvoice(page)
    assert got and got["invoice_no"] == "AB11223344" and got["total"] == 340, got
    return p, got


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    p, got = _selftest()
    print("規格範例解析 OK：", {k: p[k] for k in ("invoice_no", "date", "random", "sales", "tax", "total", "seller_tax_id")})
    print("QR 圖讀回 OK：", {k: got[k] for k in ("invoice_no", "date", "total")}, "品目", [i["desc"] for i in got["items"]])
