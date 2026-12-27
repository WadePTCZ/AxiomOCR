"""Phase 33（200）：大模型直接看整張圖抄「標籤 → 值」（本機的 llama.cpp 伺服器，資料不出這台電腦）。
提示 = 我們的標註規則 ＋ 從訓練資料找版面最像的 n 份當範例（只給 OCR 文字行與答案，不給圖）＋ 這一份的影像與 OCR 文字行。
用途：(1) 第二套系統（與 kvllm33 互相核對）；(2) 老師：替沒有標註的訓練影像產生照我們規則的標籤。
python -I vlm33.py run --data <records.jsonl[,…]> --out <pred.json> [--bank b1v6,b2v6,intl_train] [--shots 3] [--ocr 1] [--px 1600] [--port 8091] [--workers 2]
python -I vlm33.py score --pred <pred.json> --sets b3o,intl_val"""
import argparse
import base64
import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "webapp"))
sys.stdout.reconfigure(encoding="utf-8")

TW = Path("D:/p33/tw")
RULES = """你是單據抄寫員。看圖，把單據上每一組「標籤 → 值」照印抄出來。

什麼是一組：紙面上看得到的標籤（欄位名稱，印刷或手寫）＋ 屬於它的值。
- 標籤照印抄寫，去掉結尾的冒號與外圍括號；同一個標籤印兩種語言就都抄、中間一個空格（車次 Train、座位/seat）。
- 值照印抄寫，包含貼在一起的幣別 / 單位（NT$1,330、130元、12 kg）。值有好幾行就接起來。
- 表格：每一欄的欄名 → 該欄每一列的值，每一格一組，一列一列照順序列（品名 → 美式咖啡、數量 → 2、單價 → 45、金額 → 90…）。
- 勾選框 / 圈選：群組標籤 → 有勾的選項（付款方式 → 現金）。沒勾的選項不列。
- 標籤後面是空的 → 不列。
- 沒有印標籤的東西不列：店名、標題（電子發票證明聯、INVOICE）、旁邊沒有標籤的日期 / 時間 / 金額、起站與迄站、票種、條碼號碼、標語。
- 沒有欄名的品項行（紅茶 25）不列；但是 小計 / 合計 / 稅 / 現金 / 找零 / Subtotal / Tax / Total / Cash / Change 是標籤 → 要列。
- 數量放在標籤位置的照印：「合計 1項 $120」→ 標籤「合計 1項」、值「$120」；「共 1 項」→ 標籤「共」、值「1 項」；「合計 2項」後面另外印了標籤「金額 $168」→ 兩組：「合計」值「2項」、「金額」值「$168」。
- 不要改正原文的錯字，不要翻譯，不要把簡體改成繁體，不要自己補標籤。

輸出格式：一行一組「標籤 → 值」，照閱讀順序，不要編號、不要其他說明。沒有任何一組就輸出「無」。"""
RULES_T = RULES.replace("你是單據抄寫員。看圖，把單據上每一組「標籤 → 值」照印抄出來。",                       # --px 0：只給 OCR 文字行
                        "你是單據抄寫員。題目是一份單據的 OCR 文字行（照紙面由上到下；同一列的文字由左到右，用「 | 」隔開），把每一組「標籤 → 值」照原文逐字抄出來。\n值可能在標籤的右邊、同一行的後半，或下一列對齊的位置。")


def rows(r):
    """OCR 文字行排成視覺上的列：同一列用「 | 」隔開。"""
    L = sorted(((l["box"], l["text"]) for l in r["lines"] if l["text"].strip()), key=lambda x: (x[0][1] + x[0][3]) / 2)
    out = []
    for b, t in L:
        c, h = (b[1] + b[3]) / 2, b[3] - b[1]
        if out and abs(c - out[-1]["c"]) < 0.5 * min(h, out[-1]["h"]):
            out[-1]["x"].append((b[0], t))
        else:
            out.append({"c": c, "h": h, "x": [(b[0], t)]})
    return "\n".join(" | ".join(t for _, t in sorted(o["x"])) for o in out)


def answers():
    """訓練資料（第一、二批、國外訓練頁；--final 時加上驗證集）的答案：{記錄 id: [(key, 值)]}"""
    G = {}
    for pre, f in (("b1", "phase21_results/commons_test/gt.json"), ("b2", "phase22_results/commons_test2/gt.json"), ("b3", "phase23_results/unseen/commons3/gt.json")):
        for did, x in json.loads((HERE.parent / f).read_text(encoding="utf-8"))["docs"].items():
            G[f"{pre}_{did}"] = x["pairs"]
    for s in ("train", "val"):
        for did, x in json.loads((TW / f"intl_{s}.gt.json").read_text(encoding="utf-8"))["docs"].items():
            G[did] = x["pairs"]
    return {k: [(p["key"], p["value"]) for p in v if p.get("key") and p.get("value")] for k, v in G.items()}


class Bank:
    """範例庫：用 OCR 文字的字元 n-gram（數字都換成 0）找版面最像的文件。"""
    def __init__(s, names, G):
        from sklearn.feature_extraction.text import TfidfVectorizer
        s.R = [r for n in names for r in (json.loads(l) for l in open(TW / f"{n}.jsonl", encoding="utf-8")) if G.get(re.sub(r"#p\d+$", "", r["id"]))]
        s.G = G
        s.v = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True, min_df=1)
        s.M = s.v.fit_transform([s.key(r) for r in s.R])

    @staticmethod
    def key(r):
        return re.sub(r"\d", "0", " ".join(l["text"] for l in r["lines"]))

    def near(s, r, n, cap=3500):
        q = (s.M @ s.v.transform([s.key(r)]).T).toarray()[:, 0]
        out = []
        for i in q.argsort()[::-1]:
            e = s.R[i]
            if e["id"] == r["id"]:
                continue
            t = f"【範例】OCR 文字行：\n{rows(e)}\n\n答案：\n" + "\n".join(f"{k} → {v}" for k, v in s.G[re.sub(r'#p\d+$', '', e['id'])])
            if len(t) <= cap:
                out.append(t)
            if len(out) == n:
                break
        return out[::-1]                                   # 最像的放最後（離問題最近）


def jpg(r, px):
    import cv2
    from rerec33 import page_image
    im = page_image(r)
    s = px / max(im.shape[:2])
    if s < 1 or s > 1.5:                                   # 太小的圖放大，讓小字有足夠的視覺 token
        s = min(s, 2.0)
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    return base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92])[1]).decode()


def ask(r, bank, a):
    ex = bank.near(r, a.shots, a.cap) if a.shots else []
    t = "\n\n".join(ex) + ("\n\n" if ex else "") + ("【這一份】看下面的圖。" if a.px else "【這一份】")
    if a.px:
        c = [{"type": "text", "text": t}, {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + jpg(r, a.px)}}]
        c.append({"type": "text", "text": (f"OCR 文字行（可能有錯字、漏字，以圖為準）：\n{rows(r)}\n\n" if a.ocr else "") + "答案："})
    else:                                                  # --px 0：不附影像，只看 OCR 文字行（CPU 上快很多）
        c = f"{t}OCR 文字行：\n{rows(r)}\n\n答案："
    body = {"messages": [{"role": "system", "content": RULES if a.px else RULES_T}, {"role": "user", "content": c}], "temperature": 0, "max_tokens": a.max_tokens,
            "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": True}
    q = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(q, timeout=900) as x:
        o = json.loads(x.read())
    return o["choices"][0]["message"]["content"], o["usage"], round(time.time() - t0, 1), o["choices"][0]["finish_reason"]


def parse(t):
    out = []
    for l in t.splitlines():
        l = re.sub(r"^\s*(?:[-*•]|\d+[.)、])\s+(?=.*→)", "", l).strip()
        if "→" in l:
            k, v = (x.strip() for x in l.split("→", 1))
            if k and v and v not in ("null", "無", "（空）"):
                out.append({"key": k, "value": v})
    return out


def run(a):
    G = answers()
    bank = Bank([b for b in a.bank.split(",") if b], G) if a.shots else None
    R = [json.loads(l) for f in a.data.split(",") for l in open(f, encoding="utf-8")]
    if a.limit:
        R = R[:a.limit]
    out = Path(a.out); raw = out.with_suffix(".raw.json")
    done = json.loads(raw.read_text(encoding="utf-8")) if raw.exists() else {}
    t0 = time.time()

    def one(r):
        k = f"{r['ds']}|{r['id']}"
        if k in done:
            return
        try:
            t, u, sec, fin = ask(r, bank, a)
        except Exception as e:                             # 伺服器斷線或這一頁太長 → 記下來，不影響其他頁
            print("失敗", k, repr(e)[:200], flush=True); return
        done[k] = {"text": t, "usage": u, "sec": sec, "fin": fin}
        raw.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
        print(len(done), k[:50], u["prompt_tokens"], u["completion_tokens"], sec, "秒", fin, flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, R))
    out.write_text(json.dumps({k: parse(x["text"]) for k, x in done.items()}, ensure_ascii=False), encoding="utf-8")
    print("完成", len(done), "/", len(R), round(time.time() - t0), "秒")


def score(a):
    from accept33 import doc, score as sc
    from metric33 import prf
    G = answers()
    G = {k: [{"key": x, "value": y} for x, y in v] for k, v in G.items()}
    for f in a.pred.split(","):
        P = json.loads(Path(f).read_text(encoding="utf-8")); P = {re.sub(r"#p\d+$", "", k.split("|", 1)[1]): v for k, v in P.items()}
        for s in a.sets.split(","):
            z, n = [0] * 5, 0
            for l in open(TW / f"{s}.jsonl", encoding="utf-8"):  # s 也可以是完整路徑（去掉 .jsonl）
                r = json.loads(l); i = re.sub(r"#p\d+$", "", r["id"])
                if i not in P:
                    continue
                n += 1; q = sc(doc(G[i], r["lines"]), P[i]); z = [x + y for x, y in zip(z, q[:5])]
            p, r, f1 = (100 * x for x in prf(*z[:3]))
            print(f"{Path(f).stem[:26]:26s} {s[-22:]:22s} {n} 份、{z[2]} 組：召回 {r:.1f} 精確 {p:.1f} F1 {f1:.1f}；讀得到時配對 {100 * z[4] / max(1, z[3]):.1f}；OCR 讀不到但它對的 {z[0] - z[4]} / {z[2] - z[3]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "score"])
    ap.add_argument("--data", default=""); ap.add_argument("--out", default=""); ap.add_argument("--bank", default="b1v6,b2v6,intl_train"); ap.add_argument("--shots", type=int, default=3); ap.add_argument("--cap", type=int, default=3500)
    ap.add_argument("--ocr", type=int, default=1); ap.add_argument("--px", type=int, default=1600); ap.add_argument("--port", type=int, default=8091); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--max_tokens", type=int, default=4096); ap.add_argument("--pred", default=""); ap.add_argument("--sets", default="b3o,b3v6,intl_val")
    a = ap.parse_args(); sys.argv = sys.argv[:1]
    {"run": run, "score": score}[a.cmd](a)
