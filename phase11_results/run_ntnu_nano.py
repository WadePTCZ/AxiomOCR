"""OCRia-nano-1（LiteParse 的 ocria-nano OCR 後端，CPU，約 8M 參數）跑師大 10 張單據 → markdown 與 units。
python run_ntnu_nano.py <lit.exe> <webapp_dir> <ntnu_dir> <out_dir>
units：markdown 的表格以 | 拆格、其餘逐行；簡體字轉繁體（trad.py，與我們的管線相同，部署時也會這樣做）。"""
import json, re, subprocess, sys, time
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
lit, W, src, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
sys.path.insert(0, str(W))
from trad import to_trad
out.mkdir(parents=True, exist_ok=True)
times = {}
for p in sorted(src.glob("n[0-9][0-9].png")):
    md_path = out / f"{p.stem}.md"
    t = time.perf_counter()
    subprocess.run([lit, "parse", str(p), "--format", "markdown", "-o", str(md_path), "-q"], check=True)
    times[p.stem] = round(time.perf_counter() - t, 2)
    units = []
    for line in md_path.read_text(encoding="utf-8").splitlines():
        line = re.sub(r"^\s*#+\s*|\*\*", "", line).strip()
        if re.fullmatch(r"\|?[\s:\-|]+\|?", line or "x"):
            continue
        for cell in (line.strip("|").split("|") if line.startswith("|") else [line]):
            if cell.strip():
                units.append(to_trad(cell.strip()))
    (out / f"{p.stem}.units.json").write_text(json.dumps(units, ensure_ascii=False, indent=0), encoding="utf-8")
    print(p.stem, times[p.stem], "s", len(units), "units", flush=True)
(out / "_times.json").write_text(json.dumps(times), encoding="utf-8")
