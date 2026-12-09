"""使用者收集的公開資料集：用我們的管線（E4 ＋ 知識層，零 VLM / 零 LLM）跑樣本，量資料集標註的關鍵值有沒有被抓到（不漏抓）。
python eval_datasets.py <project_dir> <out_dir> [每個資料集的張數，預設 8]
資料集（只讀，不執行裡面的任何東西）：SROIE（task2 KIE 4 欄）、CORD（test：總計 / 小計 / 稅 / 現金 / 找零 / 品項價格與名稱）、
WildReceipt（test：店名 / 地址 / 電話 / 日期 / 時間 / 品項 / 價格 / 小計 / 稅 / 總計的 value 類）、FATURA（策略二的 10 個未見版型各 1 張：
號碼 / 日期 / 到期日 / 總計 / 賣方名稱）、增值税发票（val：answer 類，簡體轉繁體後比對）。
評分與師大相同（phase11_results/score_ntnu.py）：exact = 值完整出現（數字前後不接數字）、cover = 近似子字串字元準確率 ≥ 0.5、char = 平均字元準確率。"""
import glob
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.stdout.reconfigure(encoding="utf-8")
PROJ, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
N = int(sys.argv[3]) if len(sys.argv) > 3 else 8
DS = PROJ / "dataset"
sys.path.insert(0, str(PROJ / "webapp")); sys.path.insert(0, str(PROJ / "phase11_results"))
from runner import Pipeline, load_document          # noqa: E402
from trad import to_trad                             # noqa: E402
import score_ntnu as SN                              # noqa: E402

AMT = re.compile(r"\d[\d,]*\.\d{2}")
DOT_THOUSANDS = re.compile(r"(?<![\d.])(\d{1,3})((?:\.\d{3})+)(?![\d.])")


def dots(s: str) -> str:
    """印尼 / 歐洲的千分位點「36.000」→「36000」（兩邊都做；只處理 3 位一組，2 位小數的「9.00」不動）。"""
    return DOT_THOUSANDS.sub(lambda m: m.group(1) + m.group(2).replace(".", ""), s or "")
DATE = re.compile(r"\d{1,2}[-/ .][A-Za-z]{3,9}[-/ .,]*\d{2,4}|\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}|[A-Za-z]{3,9}\.? \d{1,2},? \d{4}")


def sroie():
    d = glob.glob(str(DS / "SROIE (ICDAR 2019)" / "*" / "0325updated.task2train(626p)"))[0]
    out = []
    for t in sorted(glob.glob(d + "/*.txt"))[:N]:
        img = t[:-4] + ".jpg"
        if not os.path.exists(img):
            continue
        g = json.loads(Path(t).read_text(encoding="utf-8", errors="ignore"))
        out.append((img, [(k, g[k]) for k in ("company", "date", "address", "total") if g.get(k)]))
    return out


def cord():
    d = DS / "CORD A Consolidated Receipt Dataset for Post-OCR Parsing" / "CORD-1k-001" / "CORD" / "test"
    keep = ("total.total_price", "sub_total.subtotal_price", "sub_total.tax_price", "total.cashprice", "total.changeprice",
            "menu.price", "menu.nm")
    out = []
    for j in sorted(glob.glob(str(d / "json" / "*.json"))):
        img = str(d / "image" / (Path(j).stem + ".png"))
        if not os.path.exists(img):
            continue
        g = json.loads(Path(j).read_text(encoding="utf-8"))
        fs = []
        for ln in g.get("valid_line", []):                   # 只取值的字（is_key = 0）；「TOTAL」「SUB_TOTAL」這類標籤字不算進值
            v = " ".join(w["text"] for w in ln["words"] if not w.get("is_key"))
            if ln["category"] in keep and v.strip():
                fs.append((ln["category"], v))
        out.append((img, fs))
        if len(out) >= N:
            break
    return out


def wildreceipt():
    d = DS / "Wildreceipt" / "wildreceipt"
    lab = {1: "store_name", 3: "store_addr", 5: "tel", 7: "date", 9: "time", 11: "item", 13: "qty", 15: "price", 17: "subtotal",
           19: "tax", 23: "total"}
    out = []
    for line in (d / "test.txt").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        img = str(d / r["file_name"])
        if not os.path.exists(img):
            continue
        fs = [(lab[a["label"]], a["text"]) for a in r["annotations"] if a["label"] in lab and a["text"].strip()]
        out.append((img, fs))
        if len(out) >= N:
            break
    return out


def fatura():
    d = DS / "FATURA Dataset" / "FATURA" / "invoices_dataset_final"
    out = []
    for k in [50, 7, 32, 39, 2, 12, 4, 49, 10, 25][:N]:           # 策略二的測試版型（訓練時沒看過的版面）
        img, ann = d / "images" / f"Template{k}_Instance0.jpg", d / "Annotations" / "Original_Format" / f"Template{k}_Instance0.json"
        if not img.exists() or not ann.exists():
            continue
        g = json.loads(ann.read_text(encoding="utf-8"))
        fs = []
        for key in ("NUMBER", "DATE", "DUE_DATE", "TOTAL", "SELLER_NAME"):
            t = (g.get(key) or {}).get("text") if isinstance(g.get(key), dict) else None
            if not t:
                continue
            if key == "TOTAL":
                m = AMT.findall(t); v = m[-1] if m else None
            elif key in ("DATE", "DUE_DATE"):
                m = DATE.search(t); v = m.group(0) if m else None
            elif key == "NUMBER":
                v = t.split()[-1]
            else:
                v = t.strip()
            if v:
                fs.append((key, v))
        out.append((str(img), fs))
    return out


def vat():
    d = DS / "增值税发票数据集" / "zzsfp"
    out = []
    for line in (d / "val.json").read_text(encoding="utf-8").splitlines():
        if "\t" not in line:
            continue
        name, js = line.split("\t", 1)
        img = d / "imgs" / name
        if not img.exists():
            continue
        anns = json.loads(js)
        q = {a["id"]: a["transcription"] for a in anns if a.get("label", "").lower() == "question"}
        fs = []
        for a in anns:
            if a.get("label", "").lower() != "answer" or not a["transcription"].strip():
                continue
            key = next((q[i] for pair in a.get("linking", []) for i in pair if i in q), "answer")
            fs.append((to_trad(key), to_trad(a["transcription"])))
        out.append((str(img), fs))
        if len(out) >= N:
            break
    return out


def main():
    pipe = Pipeline()
    sets = {"SROIE": sroie, "CORD": cord, "WildReceipt": wildreceipt, "FATURA": fatura, "VAT": vat}
    only = os.environ.get("DS_ONLY")
    rp = OUT / "datasets_report.json"                      # 只重跑某幾個資料集時，保留其他資料集的結果
    report = json.loads(rp.read_text(encoding="utf-8")) if (only and rp.exists()) else {}
    for name, fn in sets.items():
        if only and name not in only.split(","):
            continue
        rows, times = [], []
        for img, fs in fn():
            t = time.perf_counter()
            units = []
            for page in load_document(Path(img)):
                res, _ = pipe.process_page(page, False, lambda m: None)
                units += [f["values"]["E4"] for f in res["fields"] if f["values"].get("E4")]
            times.append(round(time.perf_counter() - t, 1))
            units = [dots(u) for u in units]
            gt = [{"k": k, "v": dots(v), "src": "P"} for k, v in fs]
            for r in SN.score_doc(gt, units):
                r["img"] = Path(img).name
                rows.append(r)
            print(name, Path(img).name, f"{times[-1]} s", f"{sum(r['exact'] for r in rows[-len(gt):])}/{len(gt)}" if gt else "0/0", flush=True)
        by = {}
        for r in rows:
            by.setdefault(r["k"], []).append(r)
        agg = lambda rs: {"n": len(rs), "exact": sum(r["exact"] for r in rs) / len(rs), "cover": sum(r["char"] >= 0.5 for r in rs) / len(rs),
                          "char": sum(r["char"] for r in rs) / len(rs)} if rs else {"n": 0}
        report[name] = {"overall": agg(rows), "by_field": {k: agg(v) for k, v in by.items()}, "n_images": len(times),
                        "sec_per_image": round(sum(times) / max(1, len(times)), 1), "rows": rows}
        (OUT / "datasets_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        o = report[name]["overall"]
        print(f"== {name}: {len(times)} 張，{o.get('n', 0)} 個值；exact {o.get('exact', 0):.1%} cover {o.get('cover', 0):.1%} char {o.get('char', 0):.1%}", flush=True)


if __name__ == "__main__":
    main()
