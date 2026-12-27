"""Phase 33（201）：凍結紀錄（PROTOCOL9 §7）。從入口程式往下找所有自己的相依檔，連同權重、字典一起算 sha256。
python -I freeze33.py --ckpt D:/p33/runs/M1c/best.pt --out D:/p33/freeze.json      （再跑一次加 --check：逐檔比對有沒有變）
資料夾 = 裡面每個檔案（相對路徑、sha256）排序後再算一次 sha256。"""
import argparse
import ast
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WEB = HERE.parent / "webapp"
sys.stdout.reconfigure(encoding="utf-8")
ENTRY = ["accept_run.sh", "sys33.sh", "ocr33.py", "tilt33.py", "script33.py", "ink33.py", "page33.py", "open33.py", "vote33.py", "imgcache33.py", "enc33.py", "cpuinfer33.py", "kvllm33.py", "post33.py", "metric33.py", "accept33.py", "final33.py", "base_run.sh", "base33.py", "mkv33.py", "mkv2_33.py", "rely33.py"]
PDX = Path.home() / ".paddlex/official_models"               # script33 補讀用的各語言辨識模型
DATA = ["D:/p33/tw/labels33.json", "D:/p33/models/Qwen3-VL-4B-Instruct", "D:/p33/models/openocrv2", "D:/p33/recft/final", (HERE.parent / "onnx/PP-OCRv6_medium_det.onnx").as_posix(), (HERE.parent / "onnx/PP-OCRv6_medium_rec.onnx").as_posix(), (HERE.parent / "webapp/data").as_posix(),
        (HERE.parent / "onnx/ch_RepSVTR_rec.onnx").as_posix(), (HERE.parent / "output/E1_fullpage_ocr").as_posix(),
        "D:/p33/tw/lat_words.json", "D:/p33/tw/lang33.pkl", "D:/p33/extra/synth_tw/train.jsonl", (HERE.parent / "phase21_results/commons_test/gt.json").as_posix(), (HERE.parent / "phase22_results/commons_test2/gt.json").as_posix(),      # 讀字修正用的詞典來源（lexfix33）
        *[(PDX / f"{x}_PP-OCRv5_mobile_rec").as_posix() for x in ("korean", "cyrillic", "arabic", "devanagari", "th")]]


def sha(p):
    p = Path(p)
    if p.is_dir():
        return hashlib.sha256("\n".join(f"{q.relative_to(p).as_posix()} {sha(q)}" for q in sorted(p.rglob("*")) if q.is_file()).encode()).hexdigest()
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def deps():
    todo, seen = [HERE / e for e in ENTRY], {}
    while todo:
        p = todo.pop()
        if p in seen:
            continue
        seen[p] = 1
        if p.suffix != ".py":
            continue
        for n in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            for m in ([a.name for a in n.names] if isinstance(n, ast.Import) else [n.module] if isinstance(n, ast.ImportFrom) and n.module else []):
                todo += [q for d in (HERE, WEB) if (q := d / f"{m.split('.')[0]}.py").exists()]
    return sorted(seen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="", help="配對模型的權重（逗號分開）"); ap.add_argument("--extra", default="", help="其他檔案或資料夾（逗號分開）")
    ap.add_argument("--out", default="D:/p33/freeze.json"); ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        old = json.loads(Path(a.out).read_text(encoding="utf-8")); bad = [p for p, s in old.items() if not Path(p).exists() or sha(p) != s]
        print("和凍結時相同" if not bad else f"不同：{bad}"); sys.exit(bool(bad))
    F = [p.as_posix() for p in deps()] + [x for x in (*a.ckpt.split(","), *DATA, *a.extra.split(",")) if x]
    R = {p: sha(p) for p in F}
    Path(a.out).write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
    for p, s in R.items():
        print(s[:16], p)
    print(f"{len(R)} 項；整份清單的 sha256 {sha(a.out)}")


if __name__ == "__main__":
    main()
