"""Phase 21b：AxiomOCR 輸出格式的一致性檢查（E1–E6 寫進同一種頁面結果 JSON）。
python -I check_output_format.py <伺服器網址，例 http://127.0.0.1:8000> <輸出.json> <影像 …>
python -I check_output_format.py --recheck <輸出.json> <影像 …>   用上次存下來的 <輸出>_<影像>_<計畫>.json 重新檢查（不需要伺服器）
經由網頁伺服器的 API（與使用者看到的程式路徑完全相同）每張影像送 3 種計畫：
  E1      只勾 E1（整頁 OCR，_lines_only）
  E1b     最高到 E1b（版面 ＋ 每欄讀一次）
  ALL     E1, E1b, E2, E3, E4, E5, E6 全部（E5 決策模型、E6 OCRia-1 需要 GPU；沒有 GPU 時伺服器會略過並記在 plan）
檢查（每一頁）：
  1. 頂層必有 width、height、fields、summary、lines、cells；有固定欄位時 schema、schema_by
  2. fields[i] 的 values / canon 剛好是 7 個系統鍵（E1、E1b、E2、E3、E4、E5、E6）；計畫裡有跑的系統至少一個欄位有值
  3. schema_by[s] 每個系統的鍵相同（category、doc_type、slots、items、checks、missing、issues、text、template、pairs）；
     slots 每一項都有 key、label、value、display，而且是兩種之一：不適用（na）或有來源（src、conf）
     （第一版要求每一項的鍵完全相同，把「不適用」的欄位也算成不一致 → 修正；用同一批輸出 --recheck）
  4. lines[i] = {box, text, score}；summary 有 timing、plan
不印內容，只印結構與通過 / 不通過。"""
import json
import sys
import time
import uuid
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
RECHECK = sys.argv[1] == "--recheck"
URL, OUT = sys.argv[1].rstrip("/"), Path(sys.argv[2])
IMGS = [Path(p) for p in sys.argv[3:]]
SYSTEMS = ["E1", "E1b", "E2", "E3", "E4", "E5", "E6"]
PLANS = {"E1": "E1", "E1b": "E1,E1b", "ALL": ",".join(SYSTEMS)}
TOP = ("width", "height", "fields", "summary", "lines", "cells")
SCHEMA_KEYS = {"category", "doc_type", "slots", "items", "checks", "missing", "issues", "text", "template", "pairs"}


def post_job(img: Path, methods: str) -> str:
    b = uuid.uuid4().hex
    parts = []
    for k, v in (("methods", methods), ("use_decider", "true"), ("use_vlm", "true" if "E6" in methods else "false")):
        parts.append(f"--{b}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode())
    parts.append(f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{img.name}\"\r\n"
                 f"Content-Type: application/octet-stream\r\n\r\n".encode() + img.read_bytes() + b"\r\n")
    parts.append(f"--{b}--\r\n".encode())
    req = urllib.request.Request(URL + "/api/jobs", data=b"".join(parts), headers={"Content-Type": f"multipart/form-data; boundary={b}"})
    return json.loads(urllib.request.urlopen(req, timeout=600).read())["job_id"]


def wait(jid: str) -> dict:
    while True:
        r = json.loads(urllib.request.urlopen(f"{URL}/api/jobs/{jid}", timeout=60).read())
        if r["status"] in ("done", "error"):
            return r
        time.sleep(3)


def check_page(res: dict, ran: list) -> list:
    bad = [f"缺頂層 {k}" for k in TOP if k not in res]
    for f in res.get("fields") or []:
        for k in ("values", "canon"):
            if sorted(f.get(k) or {}) != sorted(SYSTEMS):
                bad.append(f"fields[{f.get('id')}].{k} 的鍵 {sorted(f.get(k) or {})}"); break
    for s in ran:
        if res.get("fields") and not any((f.get("values") or {}).get(s) not in (None, "") for f in res["fields"]):
            bad.append(f"{s} 沒有任何欄位有值")
    for i, ln in enumerate(res.get("lines") or []):
        if set(ln) - {"alts"} != {"box", "text", "score"}:
            bad.append(f"lines[{i}] 的鍵 {sorted(ln)}"); break
    sm = res.get("summary") or {}
    bad += [f"summary 缺 {k}" for k in ("timing", "plan") if k not in sm]
    sb = res.get("schema_by") or {}
    for s, sc in sb.items():
        if "error" in sc:
            bad.append(f"schema_by[{s}] 錯誤 {sc['error']}"); continue
        if not SCHEMA_KEYS <= set(sc):
            bad.append(f"schema_by[{s}] 缺 {sorted(SCHEMA_KEYS - set(sc))}")
        for x in sc.get("slots") or []:
            if not {"key", "label", "value", "display"} <= set(x) or not ("na" in x or {"src", "conf"} <= set(x)):
                bad.append(f"schema_by[{s}].slots 的鍵 {sorted(x)}"); break
    return bad


prev = {}
if RECHECK and OUT.exists():                              # 重新檢查時保留原本的秒數與伺服器網址
    old = json.loads(OUT.read_text(encoding="utf-8"))
    URL = old.get("server", URL)
    prev = {(x["image"], x["plan"]): x["sec"] for x in old.get("runs") or []}
rep = {"server": URL, "images": [p.name for p in IMGS], "runs": []}
for img in IMGS:
    for name, methods in PLANS.items():
        t = time.time()
        saved = OUT.parent / f"{OUT.stem}_{img.stem}_{name}.json"
        r = json.loads(saved.read_text(encoding="utf-8")) if RECHECK else wait(post_job(img, methods))
        plan = r.get("plan") or {}
        ran = plan.get("methods") or []
        pages = r.get("pages") or []
        bad = ([f"工作失敗 {r.get('error')}"] if r["status"] != "done" else []) + [b for p in pages for b in check_page(p, ran)]
        row = {"image": img.name, "plan": name, "ran": ran, "pages": len(pages), "sec": prev.get((img.name, name), round(time.time() - t, 1)),
               "top_keys": sorted({k for p in pages for k in p}), "schema_by": sorted({k for p in pages for k in (p.get("schema_by") or {})}),
               "n_fields": [len(p.get("fields") or []) for p in pages], "slot_keys": sorted({k for p in pages for sc in (p.get("schema_by") or {}).values()
                                                                                            for x in sc.get("slots") or [] for k in x}),
               "field_keys": sorted({k for p in pages for f in p.get("fields") or [] for k in f}), "ok": not bad, "problems": bad[:10]}
        rep["runs"].append(row)
        print(f"{img.name} [{name}] 跑了 {','.join(ran)}：{row['pages']} 頁、欄位 {row['n_fields']}、schema_by {row['schema_by']}、"
              f"{row['sec']} s → {'通過' if row['ok'] else '不通過 ' + '; '.join(bad[:3])}", flush=True)
        if not RECHECK:
            saved.write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8")
rep["all_ok"] = all(x["ok"] for x in rep["runs"])
OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
print("全部通過" if rep["all_ok"] else "有不通過的項目")
