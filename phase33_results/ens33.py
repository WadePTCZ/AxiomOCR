"""Phase 33（193）：kvllm33 的集成 —— 每個模型先算好 token 特徵存起來，再用共同的切分平均各頭的機率。
python -I ens33.py feats --ckpt D:/p33/runs/A1 --split val --out D:/p33/feat/A1_val.pt [--data …] [--extra …]    （要 GPU；每份文件存 token 特徵 z、切分機率）
python -I ens33.py decode --feats A1=…pt,B1=…pt --pred out.json [--tau 0.5] [--cut 0.5]                          （CPU / GPU 都可以，幾十秒）
平均：切分 = 各模型 σ(切分) 的平均 ≥ cut；段落固定後 role / prev / link 各取機率的平均（link 是「一個值選哪個 key」的分布）。
骨幹的分詞器不同時（Qwen3-VL ＋ EuroBERT）：切分機率對到（行、字元位置），只在每個模型都有 token 開頭的位置切。
--aff sx,sy,tx,ty（feats）：整頁縮放 / 平移後再算一次（測試時擾動），當成另一個模型一起平均。"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
_a, sys.argv = sys.argv, sys.argv[:1]
import torch                                              # noqa: E402
import kvllm33 as K                                       # noqa: E402
VAL_EXTRA = {"val": ["D:/p33/extra/sibr/aligned/val.jsonl", "D:/p33/tw/b3.jsonl"], "test": ["D:/p33/extra/sibr/aligned/test.jsonl"]}


def records(split, data, extra):
    recs = K.load(split, data)
    for f in (VAL_EXTRA.get(split, []) if extra is None else [x for x in extra.split(",") if x]):
        recs += [json.loads(l) for l in open(f, encoding="utf-8")]
    return [r for r in recs if r["lines"] and r["ds"] not in ("sroie", "fatura")]


@torch.no_grad()
def feats(a):
    from transformers import AutoTokenizer
    cfg = json.loads((Path(a.ckpt) / "cfg.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    m = K.KVLLM(cfg).to(K.DEV)
    sd = torch.load(Path(a.ckpt) / "best.pt", map_location=K.DEV, weights_only=True)
    assert not m.load_state_dict(sd, strict=False).unexpected_keys
    m.eval()
    vision = K.Vision(m.visual, cfg["img"], cfg["vis"]) if cfg["img"] else None
    recs = records(a.split, a.data, a.extra)
    if a.aff:
        sx, sy, tx, ty = map(float, a.aff.split(","))
        recs = [dict(r, aff=(sx, sy, tx * r["W"], ty * r["H"]), lines=[dict(l, box=[l["box"][0] * sx + tx * r["W"], l["box"][1] * sy + ty * r["H"], l["box"][2] * sx + tx * r["W"], l["box"][3] * sy + ty * r["H"]])
                                                                      for l in r["lines"]]) for r in recs]
    encs = [K.encode_page(tok, r, style=cfg.get("style", 0)) for r in recs]
    out, t0 = {}, time.time()
    for bt in K.batches([(len(e["fids"]) + m.extra, i) for i, e in enumerate(encs) if e["ids"]], 12000, 16):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=K.DEV.type == "cuda"):
            zs = m.tokens([K.item(m, vision, recs[i], encs[i]) for i in bt])
        for i, z in zip(bt, zs):
            out[f"{recs[i]['ds']}|{recs[i]['id']}"] = {"z": z.half().cpu(), "pc": torch.sigmoid(m.cut_logits(z.float())).cpu()}
    heads = {k: v.cpu() for k, v in sd.items() if k.split(".")[0] in ("cut", "role", "field", "sgeo", "sru", "sl", "sn", "prev", "link", "role2")}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": cfg, "heads": heads, "feats": out}, a.out)
    print(len(out), "頁", round(time.time() - t0, 1), "s →", a.out)


@torch.no_grad()
def probs(fs, recs, cut=0.5, w=None):
    """→ {鍵: {"segs","role","prev","link"}}（各模型平均）"""
    from transformers import AutoTokenizer
    D = [torch.load(f, weights_only=True) for f in fs]
    w = w or [1 / len(D)] * len(D)
    ms = []
    for d in D:
        m = K.KVLLM({**d["cfg"], "heads_only": True}).to(K.DEV)
        assert not m.load_state_dict(d["heads"], strict=False).unexpected_keys
        ms.append(m.eval())
    names = [d["cfg"]["model"] for d in D]
    toks = {n: AutoTokenizer.from_pretrained(n) for n in set(names)}
    res, odd = {}, 0
    for r in recs:
        k = f"{r['ds']}|{r['id']}"
        if any(k not in d["feats"] for d in D):
            continue
        es = {n: K.encode_page(t, r) for n, t in toks.items()}   # 這裡只用文字 token（來源標記只影響骨幹的輸入）
        at = [dict(zip(zip(es[n]["tl"], es[n]["ta"]), d["feats"][k]["pc"].tolist())) for n, d in zip(names, D)]
        avg = {c: sum(x * q[c] for x, q in zip(w, at)) for c in at[0] if all(c in q for q in at)}
        os_ = [K.infer(m, r, es[n], d["feats"][k]["z"].float().to(K.DEV), cut, [avg.get(c, 0.0) for c in zip(es[n]["tl"], es[n]["ta"])]) for m, n, d in zip(ms, names, D)]
        if any([g[:2] for g in o["segs"]] != [g[:2] for g in os_[0]["segs"]] for o in os_):      # 很長的頁被截斷的位置不同 → 只用第一個模型
            odd += 1; os_ = os_[:1] * len(os_)
        res[k] = {"segs": os_[0]["segs"], **{h: sum(x * o[h] for x, o in zip(w, os_)) for h in ("role", "prev", "link", "field")}}
    if odd:
        print("段落數不同、只用第一個模型的頁數：", odd)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["feats", "decode"])
    ap.add_argument("--ckpt"); ap.add_argument("--split", default="val"); ap.add_argument("--out"); ap.add_argument("--data", default="D:/p33/aligned"); ap.add_argument("--extra"); ap.add_argument("--aff", default="")
    ap.add_argument("--feats"); ap.add_argument("--pred"); ap.add_argument("--tau", type=float, default=0.5); ap.add_argument("--cut", type=float, default=0.5); ap.add_argument("--raw", default="")
    a = ap.parse_args(_a[1:])
    if a.cmd == "feats":
        return feats(a)
    recs = records(a.split, a.data, a.extra)
    res = probs([x.split("=", 1)[1] for x in a.feats.split(",")], recs, a.cut)
    out = defaultdict(list)
    for r in recs:
        k = f"{r['ds']}|{r['id']}"
        if k in res:
            out[f"{r['ds']}|{r['doc']}"] += K.decode(r, res[k], a.tau)
    Path(a.pred).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    if a.raw:
        torch.save({k: {h: (v.half() if torch.is_tensor(v) else v) for h, v in o.items()} for k, o in res.items()}, a.raw)
    print(a.pred, sum(map(len, out.values())), "對")


if __name__ == "__main__":
    main()
