"""Phase 33：驗收答案的人工抽查頁（答案是 AI 助理看圖抄的，沒有人工複核過 → 讓使用者抽查）。
python -I check33.py make --set 國內=<gt.json>|<list.json> --set 國外=… [--per 5] --out <夾>     每一類抽幾份 → <夾>/index.html ＋ img/（離線就能開）
python -I check33.py read <匯出的 check_result.json> --set …                                    對的比例、95% 區間、被改的答案
抽樣：每一類用固定種子打亂後取前 per 份，頁面上的順序也打亂 → 只查一部分也是公平的樣本。只抽查答案，不顯示系統輸出（避免被系統影響）。"""
import argparse
import html
import json
import random
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))   # noqa: E731
CSS = """body{margin:0;font:16px/1.6 "Microsoft JhengHei",sans-serif;color:#191919;background:#f6f7f9}header{position:sticky;top:0;z-index:2;background:#fff;border-bottom:1px solid #d9dde3;padding:10px 20px;display:flex;gap:16px;align-items:center;flex-wrap:wrap}
h1{font-size:18px;margin:0}button{font:inherit;padding:4px 14px;border:1px solid #aab2bd;border-radius:6px;background:#fff;cursor:pointer}button.main{background:#1f5fbf;border-color:#1f5fbf;color:#fff}button:focus-visible,input:focus-visible,textarea:focus-visible{outline:3px solid #8db8f2}
section{display:none;grid-template-columns:minmax(0,1.1fr) minmax(420px,1fr);gap:18px;padding:16px 20px}section.on{display:grid}.pic{height:calc(100vh - 110px);overflow:auto;background:#fff;border:1px solid #d9dde3;position:sticky;top:80px}.pic img{width:100%;display:block}
table{border-collapse:collapse;width:100%;background:#fff;table-layout:fixed}th:first-child{width:27%}th:last-child{width:190px}th,td{border:1px solid #d9dde3;padding:6px 8px;text-align:left;vertical-align:top;overflow-wrap:anywhere}th{background:#eef1f5;font-weight:600}td.r{white-space:nowrap}label{margin-right:10px}input[type=text],textarea{font:inherit;width:100%;box-sizing:border-box;border:1px solid #aab2bd;border-radius:4px;padding:3px 6px}
.src{color:#5a6472;font-size:13px}tr.bad{background:#fdeeee}"""
JS = """const K='check33_'+document.title,S=JSON.parse(localStorage.getItem(K)||'{}'),D=[...document.querySelectorAll('section')];let n=0;
const save=()=>{localStorage.setItem(K,JSON.stringify(S));let d=D.filter(s=>[...s.querySelectorAll('tr[data-i]')].every(t=>(S[s.id]||{})[t.dataset.i])).length;document.getElementById('p').textContent=`第 ${n+1} / ${D.length} 份；整份查完 ${d} 份`};
const show=i=>{n=Math.max(0,Math.min(D.length-1,i));D.forEach((s,j)=>s.classList.toggle('on',j==n));scrollTo(0,0);save()};
D.forEach(s=>{const o=S[s.id]||(S[s.id]={});s.querySelectorAll('tr[data-i]').forEach(t=>{const i=t.dataset.i,x=t.querySelector('input[type=text]');const paint=()=>{const v=(o[i]||{}).v;t.classList.toggle('bad',v=='錯');x.hidden=v!='錯'};
t.querySelectorAll('input[type=radio]').forEach(r=>{r.checked=(o[i]||{}).v==r.value;r.onchange=()=>{o[i]={v:r.value,t:x.value};paint();save()}});x.value=(o[i]||{}).t||'';x.oninput=()=>{o[i]={v:'錯',t:x.value};save()};paint()});
const m=s.querySelector('textarea');m.value=o.miss||'';m.oninput=()=>{o.miss=m.value;save()};s.querySelectorAll('[data-z]').forEach(b=>b.onclick=()=>s.querySelector('img').style.width=b.dataset.z)});
document.getElementById('a').onclick=()=>show(n-1);document.getElementById('b').onclick=()=>show(n+1);
document.getElementById('all').onclick=()=>{const o=S[D[n].id];D[n].querySelectorAll('tr[data-i]').forEach(t=>{if(!o[t.dataset.i]){t.querySelector('input[value=對]').checked=true;o[t.dataset.i]={v:'對',t:''}}});save()};
document.getElementById('x').onclick=()=>{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(S,null,1)],{type:'application/json'}));a.download='check_result.json';a.click()};show(0);"""


def sets(a):
    for s in a.set:
        n, p = s.split("=", 1); g, l = p.split("|"); yield n, J(g)["docs"], {k: x["image"] for x in J(l) for k in (x["id"], Path(x["image"]).stem)}


def make(a):
    from PIL import Image, ImageOps
    out = Path(a.out); (out / "img").mkdir(parents=True, exist_ok=True); B = []
    for n, G, I in sets(a):
        by = {}
        for i in sorted(G):
            by.setdefault(G[i]["stratum"], []).append(i)
        for s, v in by.items():
            random.Random(f"{a.seed}|{s}").shuffle(v); B += [(n, s, i, G[i], I[i]) for i in v[:a.per]]
    random.Random(a.seed).shuffle(B); H, e = [], html.escape
    for n, s, i, g, p in B:
        im = ImageOps.exif_transpose(Image.open(p)).convert("RGB"); im.thumbnail((1800, 3600)); im.save(out / "img" / f"{i}.jpg", quality=85)
        R = "".join(f"<tr data-i='{k}'><td>{e(q['key'])}</td><td>{e(q['value'] if q['value'] is not None else '（空白）')}</td><td class=r>" + "".join(f"<label><input type=radio name='{i}_{k}' value={v}> {v}</label>" for v in ("對", "錯", "看不清")) +
                    f"<input type=text hidden aria-label='正確的寫法' placeholder='正確的寫法'></td></tr>" for k, q in enumerate(g["pairs"]))
        H.append(f"<section id='{i}'><div class=pic><img src='img/{i}.jpg' alt='單據照片 {i}'></div><div><p><b>{e(s.split('_')[-1])}</b>（{n}）　<button data-z='100%'>符合寬度</button> <button data-z='180%'>放大</button> <button data-z='300%'>再放大</button></p>"
                 f"<table><tr><th>標籤</th><th>值</th><th>和照片一樣嗎</th></tr>{R}</table><p>照片上有、這裡沒列的標籤與值（一行一組，例如：電話 → 02-1234-5678）</p><textarea rows=3></textarea><p class=src>編號 {i}。□ = 看不清楚的字，不計分。照片出處見 {e(Path(p).name)}（Wikimedia Commons）。</p></div></section>")
    (out / "index.html").write_text(f"<!DOCTYPE html><html lang=zh-Hant><meta charset=utf-8><meta name=viewport content='width=device-width'><title>{e(a.title)}</title><style>{CSS}</style><header><h1>{e(a.title)}</h1><span id=p></span><button id=a>上一份</button><button id=b>下一份</button>"
                                    f"<button id=all>這一份其餘都對</button><button id=x class=main>匯出結果</button><span class=src>結果只存在這台電腦的瀏覽器裡</span></header>{''.join(H)}<script>{JS}</script></html>", encoding="utf-8")
    print(out / "index.html", len(B), "份", sum(len(b[3]["pairs"]) for b in B), "組")


def read(a):
    import re
    R, G = J(a.file), {i: (s["stratum"], s["pairs"]) for _, g, _ in sets(a) for i, s in g.items()}; D, bad, miss = [], [], []
    for i, o in R.items():
        v = [(int(k), x) for k, x in o.items() if re.fullmatch(r"\d+", k)]
        if v:
            D.append((sum(x["v"] == "對" for _, x in v), sum(x["v"] in ("對", "錯") for _, x in v))); bad += [(i, G[i][1][k]["key"], G[i][1][k]["value"], x["t"]) for k, x in v if x["v"] == "錯"]
        miss += [(i, t) for t in (o.get("miss") or "").splitlines() if t.strip()]
    f = lambda S: 100 * sum(a for a, _ in S) / max(1, sum(b for _, b in S)); rng = random.Random(0); B = sorted(f(rng.choices(D, k=len(D))) for _ in range(2000)) if D else [0] * 2000      # noqa: E731
    print(f"查了 {len(D)} 份、{sum(b for _, b in D)} 組；答案正確 {f(D):.1f}% [95% 區間 {B[50]:.1f}, {B[1949]:.1f}]；漏列 {len(miss)} 組")
    for x in bad: print("  改：", *x, sep=" ｜ ")
    for x in miss: print("  漏：", *x, sep=" ｜ ")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["make", "read"]); ap.add_argument("file", nargs="?"); ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--per", type=int, default=5); ap.add_argument("--seed", type=int, default=20261226); ap.add_argument("--out"); ap.add_argument("--title", default="照片對答案"); a = ap.parse_args(); {"make": make, "read": read}[a.cmd](a)
