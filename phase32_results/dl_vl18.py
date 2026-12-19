"""Phase 32（171a）：下載 PaddleOCR-VL-1.8（Apache-2.0）到 D:/p32/vl18/PaddleOCR-VL-1.8。
Hugging Face 的 Xet 大檔下載在這個網路會停住（記憶：hf-download-modelscope-fallback）→ 小檔從 Hugging Face、model.safetensors 從 ModelScope
用 8 條平行的 128 MB Range 分段抓，sha256 與 Hugging Face 的 LFS 值相同才改成正式檔名。python -I dl_vl18.py"""
import hashlib
import json
import sys
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
OUT = Path("D:/p32/vl18/PaddleOCR-VL-1.8")
OUT.mkdir(parents=True, exist_ok=True)
HF = "https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8/resolve/main/"
MS = "https://www.modelscope.cn/models/PaddlePaddle/PaddleOCR-VL-1.8/resolve/master/"
UA = {"User-Agent": "python-urllib"}
files = [l.split() for l in Path("D:/p32/vl18/hf_files.txt").read_text(encoding="utf-8").splitlines() if l.strip()]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def get(url, dst, rng=None, timeout=120):
    req = urllib.request.Request(url, headers=UA | ({"Range": f"bytes={rng[0]}-{rng[1]}"} if rng else {}))
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


for name, size, h in files:
    if name.startswith(".eval_results") or name == "model.safetensors":
        continue
    dst = OUT / name
    if dst.exists() and dst.stat().st_size == int(size):
        continue
    data = get(HF + name, dst)
    if h != "None" and hashlib.sha256(data).hexdigest() != h:
        raise SystemExit(f"{name} sha256 不符")
    dst.write_bytes(data)
    print(f"{name} {len(data)}", flush=True)

name, size, h = next(f for f in files if f[0] == "model.safetensors")
size = int(size)
dst, part = OUT / name, OUT / (name + ".part")
if not (dst.exists() and dst.stat().st_size == size):
    CH = 128 << 20
    chunks = [(a, min(a + CH, size) - 1) for a in range(0, size, CH)]
    done_f = OUT / "chunks_done.json"
    done = set(json.loads(done_f.read_text())) if done_f.exists() else set()
    if not part.exists():
        with open(part, "wb") as f:
            f.truncate(size)
    lock = threading.Lock()

    def work(c):
        if c[0] in done:
            return
        for attempt in range(6):
            try:
                data = get(MS + name, None, c, timeout=300)
                assert len(data) == c[1] - c[0] + 1, (len(data), c)
                with lock:
                    with open(part, "r+b") as f:
                        f.seek(c[0]); f.write(data)
                    done.add(c[0])
                    done_f.write_text(json.dumps(sorted(done)))
                print(f"chunk {c[0] >> 20} MB ok（{len(done)} / {len(chunks)}）", flush=True)
                return
            except Exception as e:                        # noqa: BLE001
                print(f"chunk {c[0] >> 20} MB 重試 {attempt + 1}: {type(e).__name__}", flush=True)
        raise RuntimeError(f"chunk {c} 失敗")
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(work, chunks))
    got = sha256(part)
    if got != h:
        raise SystemExit(f"model.safetensors sha256 不符：{got}")
    part.rename(dst)
    done_f.unlink(missing_ok=True)
print("完成；model.safetensors sha256 =", h, flush=True)
