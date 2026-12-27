"""Phase 33（192 / 193）：用目前最好的模型幫沒有標註的國內照片標弱標籤 → 訓練資料（只當訓練；不當 val / test）。
python -I pseudo33.py lines --ocr D:/p33/pool/ocr --img D:/p33/pool/img --man D:/p33/pool/manifest.json --out D:/p33/pool/lines.jsonl     OCR 行 → 沒有標籤的紀錄
python -I pseudo33.py label --lines D:/p33/pool/lines.jsonl --raw r.pt --out D:/p33/pool/train.jsonl [--pr 0.9] [--pl 0.9]              機率 → 弱標籤
python -I pseudo33.py strong --lines D:/p33/x/pool_tw/pages.jsonl --raw r.pt --out … --pl 0.95 --pr 0.95    模型 ＋ 規則（post33）的配對 → 弱標籤，沒把握的都不監督（之後給 swap33 換標籤）
規則（label）：段落的角色機率 ≥ pr 才監督角色（否則 −100）；值的「最好的 key」機率 ≥ pl、而且 key 與值的角色都 ≥ pr → 監督連結；其他的值列進 nolink（不監督）。
有信心的連結 < 2 組的文件不用（多半不是單據）。"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "webapp"))
sys.stdout.reconfigure(encoding="utf-8")
KEY, VAL = 2, 3


def lines(a):
    from kv_neural import reading_order
    man = {x["file"]: x for v in json.loads(Path(a.man).read_text(encoding="utf-8")).values() for x in v if x.get("file")}
    n = 0
    with open(a.out, "w", encoding="utf-8") as fo:
        for f in sorted(Path(a.ocr).glob("*.json")):
            o = json.loads(f.read_text(encoding="utf-8"))
            img = Path(o["image"]).name
            if img not in man or man[img].get("dup") or len(o["pages"]) != 1:
                continue
            pg = o["pages"][0]
            ls = [{"text": l["text"], "box": [round(float(v), 1) for v in l["box"]]} for l in pg["lines"] if (l.get("text") or "").strip()]
            if len(ls) < 5:
                continue
            fo.write(json.dumps({"ds": "pool", "split": "train", "id": f.stem, "doc": f.stem, "page": 0, "crop": None, "image": str(Path(a.img) / img), "W": pg["width"], "H": pg["height"],
                                 "lines": [ls[i] for i in reading_order(ls)], "spans": [], "links": [], "ign": [], "has": {"role": True, "field": False, "link": True, "row": False}}, ensure_ascii=False) + "\n")
            n += 1
    print(a.out, n, "份")


def label(a):
    import torch
    R = torch.load(a.raw, weights_only=False)
    n = nl = 0
    with open(a.out, "w", encoding="utf-8") as fo:
        for line in open(a.lines, encoding="utf-8"):
            r = json.loads(line)
            o = R.get(f"{r['ds']}|{r['id']}")
            if o is None:
                continue
            ro, pv, lk = o["role"].float(), o["prev"].float(), o["link"].float()
            N = len(o["segs"])
            lab, conf = ro.argmax(1).tolist(), ro.max(1).values.tolist()
            ent = list(range(N))                           # prev ≥ 0.9、同角色 → 併成同一個實體
            for j in range(N):
                i = int(pv[j].argmax())
                if i < j and float(pv[j, i]) >= a.pr and lab[i] == lab[j]:
                    ent[j] = ent[i]
            r["spans"] = [[*o["segs"][j], lab[j] if conf[j] >= a.pr else -100, -100, ent[j]] for j in range(N)]
            links, no = set(), set()
            for j in range(N):
                if lab[j] != VAL:
                    continue
                k = lk[j, :N].clone()
                g = {}
                for i in range(N):
                    g[ent[i]] = g.get(ent[i], 0.0) + float(k[i])
                e, p = max(g.items(), key=lambda x: x[1])
                if p >= a.pl and conf[j] >= a.pr and lab[e] == KEY and conf[e] >= a.pr:
                    links.add((e, ent[j]))
                else:
                    no.add(ent[j])
            r["links"], r["nolink"] = sorted(links), sorted(no - {v for _, v in links})
            if len(links) >= 2:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n"); n += 1; nl += len(links)
    print(a.out, n, "份、連結", nl)


def strong(a):
    """模型 ＋ 規則的配對 → 弱標籤：p ≥ pl 的配對照標（驗證頁上這種配對 94% 結構正確）；其他配對的段、以及「看起來像標籤」或模型沒把握的一般文字 → 不監督（−100）。
    沒看過的標籤最常見的錯法就是整組被判成一般文字，所以一般文字要模型很有把握、又不在字典裡、也沒有冒號，才當反例。"""
    import torch
    import post33 as P
    from align_tw33 import align_doc, label as spans_of
    L, R, n, c = P.labels(), torch.load(a.raw, weights_only=False), 0, [0] * 4
    with open(a.out, "w", encoding="utf-8") as fo:
        for line in open(a.lines, encoding="utf-8"):
            r = json.loads(line); o = R.get(f"{r['ds']}|{r['id']}")
            if o is None or len(r["lines"]) < 6:
                continue
            ps = [dict(p, p=max(a.pl, 0.9) if p["p"] == 0.9 else p["p"]) for p in P.decode(r, o, 0.0, P.ALL, L)]      # 0.9 = 規則 1–3 切出來的（驗證頁上 91% 結構正確）→ 一起教給模型
            if sum(p["p"] >= a.pl for p in ps) < 3:
                continue
            res, _ = align_doc(ps, r["lines"]); r["spans"], links, _ = spans_of(ps, r["lines"], res, 1)
            for l in r["lines"]:
                l.pop("_c", None)
            kid, e, conf = {}, 0, {}                       # 實體編號 → 那一組的機率（編號的順序和 align_tw33.label 相同）
            for pi, kk, _ in res:
                if kk not in kid:
                    kid[kk] = e; e += 1
                conf[kid[kk]] = max(conf.get(kid[kk], 0), ps[pi]["p"]); conf[e] = ps[pi]["p"]; e += 1
            sg = {}
            for j, (li, x, y) in enumerate(o["segs"]):
                sg.setdefault(li, []).append((x, y, float(o["role"][j][:2].sum())))
            for q in r["spans"]:
                t = r["lines"][q[0]]["text"][q[1]:q[2]]
                if q[5] >= 0 and conf[q[5]] < a.pl:
                    q[3] = -100; c[1] += 1
                elif q[5] < 0 and (P.nk(t) in L or ":" in t or "：" in t or min([z for x, y, z in sg.get(q[0], []) if x < q[2] and y > q[1]] or [0]) < a.pr):
                    q[3] = -100; c[2] += 1
                else:
                    c[0 if q[5] >= 0 else 3] += 1
            r["links"] = [x for x in links if conf[x[0]] >= a.pl and conf[x[1]] >= a.pl]; r["split"] = "train"
            r["has"] = {"role": True, "field": False, "link": True, "row": False}
            if len(r["links"]) >= 3:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n"); n += 1
    print(f"{a.out} {n} 份；有把握的標籤 / 值 {c[0]} 段、沒把握的配對 {c[1]} 段、不監督的一般文字 {c[2]} 段、當反例的一般文字 {c[3]} 段")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["lines", "label", "strong"])
    for x in ("--ocr", "--img", "--man", "--lines", "--raw", "--out"):
        ap.add_argument(x)
    ap.add_argument("--pr", type=float, default=0.9); ap.add_argument("--pl", type=float, default=0.9)
    a = ap.parse_args()
    {"lines": lines, "label": label, "strong": strong}[a.cmd](a)
