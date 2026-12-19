"""Phase 32：全部資料集的 train / val / test 切分清單（固定種子 20261219；訓練任何模型之前產生、之後不改）。
python -I manifest32.py → D:/p32/manifest.json ＋ D:/p32/ocr_lists/{trainval,test}.json ＋ 印出每個資料集 / 切分的份數
規則（官方切分優先；val 從官方 train 切）：
  XFUND <7 語>：官方 train → train / val（zh 的 val = Phase 30R 的 dev 20 份〔p30r_lilt.dev_split〕，其他語言各 15 份）；官方 val（50）→ test
  FUNSD：training_data（149）→ train / val 15；testing_data（50）→ test
  CORD：官方 train 800 / dev 100（= val）/ test 100（兩個壓縮檔的資料夾合併，依檔名）
  WildReceipt：官方 train 1,267 → train / val 10%；官方 test 472 → test
  SROIE：只有 task2train（626 份，去掉「(1)」重複檔）有 KIE → test 150 份（從 Phase 15 / 17 沒訓練過的文件抽：避開排序器訓練用的 files[50:210]）、
         val 50、其餘 train
  FATURA：官方策略二 —— 10 個測試版型（每版型 Instance 0–49 = 500 份）→ test；40 個訓練版型 → 5 個版型當 val（每版型 0–19）、35 個 train（每版型 0–39）
  增值税发票：官方 train.json 30 → train 26 / val 4；官方 val.json 8 → test
去重（只拿掉真的重複的影像，不拿掉同一版型的不同文件）：dHash（64 位元）漢明距離 ≤ 5 的當候選 → 再比寬 512 px 的灰階影像：
  差 > 48 灰階的像素 < 1.0% 且長寬比差 < 3% 才算重複（實測：真的重複 0.00–0.17%；同版型的不同文件 FATURA 1.2–4.4%、SROIE 同一家店 2.6–4.1%、
  XFUND 2.1–13%；WildReceipt 有幾組 0.4–1.0% 的也當重複，寧可多拿掉）。train / val 與任何 test 重複 → 從 train / val 拿掉；
  train / val 內部重複只留一張（都記錄）。
使用者的樣本（師大、台灣、Phase 30 發票）不在這裡：不訓練、不選模型。"""
import glob
import json
import random
import re
import sys
from pathlib import Path

import cv2
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
PROJ = Path(__file__).resolve().parent.parent
DS = PROJ / "dataset"
P30 = Path("D:/p30r/data")
P32 = Path("D:/p32")
SEED = 20261219
LANGS = ["zh", "ja", "es", "fr", "it", "de", "pt"]
FATURA_TEST = [50, 7, 32, 39, 2, 12, 4, 49, 10, 25]


def rng(tag):
    return random.Random(f"{SEED}-{tag}")


def xfund():
    out = []
    for lang in LANGS:
        tr_json = P30 / "XFUND" / f"{lang}.train.json"
        tr_img = (P30 / "XFUND" / "zh_img") if lang == "zh" else (P32 / "data" / "XFUND" / f"{lang}_img")
        if lang in ("es", "de"):
            va_json, va_img = P32 / "data" / "XFUND" / f"{lang}.val.json", P32 / "data" / "XFUND" / f"{lang}_img"
        else:
            va_json, va_img = DS / f"xfund_{lang}" / f"{lang}.val.json", DS / f"xfund_{lang}" / "val_img"
        tr = json.loads(tr_json.read_text(encoding="utf-8"))["documents"]
        if lang == "zh":                                      # Phase 30R 的 dev（p30r_lilt.dev_split：range(149) 用種子 20261218 洗牌，前 20）
            idx = list(range(len(tr)))
            random.Random(20261218).shuffle(idx)
            val_idx = set(idx[:20])
        else:
            val_idx = set(rng(f"xfund-{lang}").sample(range(len(tr)), 15))
        for k, d in enumerate(tr):
            out.append({"ds": f"xfund_{lang}", "split": "val" if k in val_idx else "train", "id": d["id"],
                        "image": str(tr_img / d["img"]["fname"]), "ann": {"file": str(tr_json), "doc_id": d["id"]}})
        for d in json.loads(va_json.read_text(encoding="utf-8"))["documents"]:
            out.append({"ds": f"xfund_{lang}", "split": "test", "id": d["id"], "image": str(va_img / d["img"]["fname"]),
                        "ann": {"file": str(va_json), "doc_id": d["id"]}})
    return out


def funsd():
    out = []
    base = P30 / "FUNSD" / "dataset"
    tr = sorted((base / "training_data" / "annotations").glob("*.json"))
    val = set(rng("funsd").sample(range(len(tr)), 15))
    for k, a in enumerate(tr):
        out.append({"ds": "funsd", "split": "val" if k in val else "train", "id": a.stem,
                    "image": str(base / "training_data" / "images" / f"{a.stem}.png"), "ann": {"file": str(a)}})
    for a in sorted((base / "testing_data" / "annotations").glob("*.json")):
        out.append({"ds": "funsd", "split": "test", "id": a.stem, "image": str(base / "testing_data" / "images" / f"{a.stem}.png"),
                    "ann": {"file": str(a)}})
    return out


def cord():
    root = DS / "CORD A Consolidated Receipt Dataset for Post-OCR Parsing"
    out = []
    for split, ours in (("train", "train"), ("dev", "val"), ("test", "test")):
        imgs, anns = {}, {}
        for d in glob.glob(str(root / "*" / "CORD" / split)) + glob.glob(str(root / "CORD-1k-002" / split)):
            for p in glob.glob(d + "/image/*.png"):
                imgs.setdefault(Path(p).stem, p)
            for p in glob.glob(d + "/json/*.json"):
                anns.setdefault(Path(p).stem, p)
        for stem in sorted(set(imgs) & set(anns)):
            out.append({"ds": "cord", "split": ours, "id": f"{split}_{stem}", "image": imgs[stem], "ann": {"file": anns[stem]}})   # 三個切分各自從 00000 編號
    return out


def wildreceipt():
    d = DS / "Wildreceipt" / "wildreceipt"
    out = []
    for split in ("train", "test"):
        lines = (d / f"{split}.txt").read_text(encoding="utf-8").splitlines()
        val = set(rng("wildreceipt").sample(range(len(lines)), round(len(lines) * 0.1))) if split == "train" else set()
        for k, line in enumerate(lines):
            r = json.loads(line)
            img = d / r["file_name"]
            did = Path(r["file_name"]).parent.name + "_" + img.stem
            out.append({"ds": "wildreceipt", "split": "test" if split == "test" else ("val" if k in val else "train"), "id": did,
                        "image": str(img), "ann": {"file": str(d / f"{split}.txt"), "line": k}})
    return out


def sroie():
    root = glob.glob(str(DS / "SROIE (ICDAR 2019)" / "*"))[0]
    t2 = Path(root) / "0325updated.task2train(626p)"
    t1 = Path(root) / "0325updated.task1train(626p)"
    files = sorted(glob.glob(str(t2) + "/*.txt"))                      # 同 phase17_results/datasets17.sroie()
    base = lambda p: re.sub(r"\(\d+\)$", "", Path(p).stem)            # noqa: E731
    trained = {base(p) for p in files[50:210]}                        # Phase 15 排序器的訓練文件
    uniq = {}
    for t in files:
        b = base(t)
        if b in uniq:
            continue
        img = t2 / f"{b}.jpg"
        if not img.exists():
            img = Path(t[:-4] + ".jpg")
        lines = t1 / f"{b}.txt"
        if img.exists() and lines.exists():
            uniq[b] = {"image": str(img), "ann": {"kie": str(t2 / f"{b}.txt") if (t2 / f"{b}.txt").exists() else t, "lines": str(lines)}}
    ids = sorted(uniq)
    test = set(rng("sroie-test").sample(sorted(set(ids) - trained), 150))
    val = set(rng("sroie-val").sample(sorted(set(ids) - test), 50))
    return [{"ds": "sroie", "split": "test" if b in test else ("val" if b in val else "train"), "id": b, **uniq[b]} for b in ids]


def fatura():
    d = DS / "FATURA Dataset" / "FATURA" / "invoices_dataset_final"
    txt = (d / "Strat2_Split.txt").read_text(encoding="utf-8")
    train_t = json.loads(re.search(r"train_inds\s*=\s*(\[[^\]]*\])", txt).group(1))
    assert sorted(json.loads(re.search(r"dev_inds\s*=\s*(\[[^\]]*\])", txt).group(1))) == sorted(FATURA_TEST)
    val_t = set(rng("fatura").sample(sorted(train_t), 5))
    out = []
    for t in sorted(set(train_t) | set(FATURA_TEST)):
        split, n = ("test", 50) if t in FATURA_TEST else (("val", 20) if t in val_t else ("train", 40))
        for i in range(n):
            img, ann = d / "images" / f"Template{t}_Instance{i}.jpg", d / "Annotations" / "Original_Format" / f"Template{t}_Instance{i}.json"
            if img.exists() and ann.exists():
                out.append({"ds": "fatura", "split": split, "id": f"T{t}_I{i}", "image": str(img), "ann": {"file": str(ann)},
                            "cluster": f"T{t}"})
    return out


def vat():
    d = DS / "增值税发票数据集" / "zzsfp"
    out = []
    for fname in ("train.json", "val.json"):
        lines = [l for l in (d / fname).read_text(encoding="utf-8").splitlines() if "\t" in l]
        val = set(rng("vat").sample(range(len(lines)), 4)) if fname == "train.json" else set()
        for k, line in enumerate(lines):
            name = line.split("\t", 1)[0]
            out.append({"ds": "vat", "split": "test" if fname == "val.json" else ("val" if k in val else "train"), "id": Path(name).stem,
                        "image": str(d / "imgs" / name), "ann": {"file": str(d / fname), "line": k}})
    return out


BIG = {}


def dhash(path):
    im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
    if im is None:
        return None
    s = cv2.resize(im, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (s[:, 1:] > s[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def _big(path):
    if path not in BIG:
        im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
        BIG[path] = (cv2.resize(im, (512, round(im.shape[0] * 512 / im.shape[1])), interpolation=cv2.INTER_AREA).astype(np.int16),
                     im.shape[1] / im.shape[0])
    return BIG[path]


def same_image(a, b):
    """候選（dHash 近）→ 寬 512 px：差 > 48 灰階的像素 < 1.0% 且長寬比差 < 3% 才算同一張影像。"""
    (A, ra), (B, rb) = _big(a), _big(b)
    if abs(ra - rb) / max(ra, rb) >= 0.03:
        return False
    h = min(A.shape[0], B.shape[0])
    return float((np.abs(A[:h] - B[:h]) > 48).mean()) < 0.01


def main():
    items = xfund() + funsd() + cord() + wildreceipt() + sroie() + fatura() + vat()
    missing = [it for it in items if not Path(it["image"]).exists()]
    assert not missing, f"找不到影像：{len(missing)}，例如 {missing[:3]}"
    for it in items:
        it["dhash"] = dhash(it["image"])
    tests = [(it["dhash"], it["ds"], it["id"], it["image"]) for it in items if it["split"] == "test" and it["dhash"] is not None]
    dropped, seen, keep = [], [], []
    for it in items:
        h = it["dhash"]
        if it["split"] != "test" and h is not None:
            hit = next((t for t in tests if bin(h ^ t[0]).count("1") <= 5 and same_image(it["image"], t[3])), None)
            if hit:
                dropped.append({"ds": it["ds"], "id": it["id"], "split": it["split"], "reason": f"近似 test {hit[1]}/{hit[2]}"})
                continue
            dup = next((s for s in seen if bin(h ^ s[0]).count("1") <= 5 and same_image(it["image"], s[3])), None)
            if dup:
                dropped.append({"ds": it["ds"], "id": it["id"], "split": it["split"], "reason": f"重複 {dup[1]}/{dup[2]}"})
                continue
            seen.append((h, it["ds"], it["id"], it["image"]))
        keep.append(it)
    P32.mkdir(parents=True, exist_ok=True)
    (P32 / "manifest.json").write_text(json.dumps({"seed": SEED, "items": keep, "dropped": dropped}, ensure_ascii=False, indent=0),
                                       encoding="utf-8")
    lists = P32 / "ocr_lists"
    lists.mkdir(exist_ok=True)
    for name, sp in (("trainval", ("train", "val")), ("test", ("test",))):
        sel = [{"id": f"{it['ds']}__{it['id']}", "image": it["image"]} for it in keep if it["split"] in sp]
        (lists / f"{name}.json").write_text(json.dumps(sel, ensure_ascii=False), encoding="utf-8")
    cnt = {}
    for it in keep:
        cnt.setdefault(it["ds"], {}).setdefault(it["split"], 0)
        cnt[it["ds"]][it["split"]] += 1
    for ds, c in cnt.items():
        print(f"{ds:14s} train {c.get('train', 0):5d}  val {c.get('val', 0):4d}  test {c.get('test', 0):4d}")
    tot = {s: sum(c.get(s, 0) for c in cnt.values()) for s in ("train", "val", "test")}
    print(f"{'合計':12s} train {tot['train']:5d}  val {tot['val']:4d}  test {tot['test']:4d}；拿掉 {len(dropped)}")
    by = {}
    for d in dropped:
        k = (d["ds"], d["split"], "近似 test" if d["reason"].startswith("近似") else "內部重複")
        by[k] = by.get(k, 0) + 1
    for k, v in sorted(by.items()):
        print(f"   {k[0]:12s} {k[1]:5s} {k[2]}：{v}")
    ids = [(it["ds"], it["id"]) for it in keep]
    assert len(ids) == len(set(ids)), "id 重複"


if __name__ == "__main__":
    main()
