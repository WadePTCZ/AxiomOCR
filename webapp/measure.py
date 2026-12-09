"""[Phase 21 ⑤] 部署電腦的速度與記憶體量測（零 VLM：E1–E4 ＋ 知識層；LiLT 店名模型開 / 關）。
部署包：measure.bat [影像資料夾或檔案 …] [--cpus N]  → 寫出 webapp\\measure_report.txt 與 measure_report.json（傳回這兩個檔案即可）。
  --cpus N：只用前 N 個邏輯處理器（模擬比較弱的電腦；不給 = 全部）。
不給影像 → 用 webapp\\samples 的範例。設定與 start.bat 的 CPU 模式相同（OpenVINO 加速）；
每一種設定在新的程序裡跑（記憶體高峰才準），同一份文件跑兩次：第一次含載入模型，第二次是穩定狀態的速度。
  A LiLT：預設（SELLER_MODEL=lilt）；載入 PaddleOCR 之後先單獨載入 LiLT（量秒數與記憶體增量），
    每頁另外強制跑一次 LiLT 選行（國外單據才會用到 LiLT，這樣台灣單據也量得到它的成本）
  B 梯度提升樹：SELLER_MODEL=gbdt（不載入 torch / LiLT）
記錄：每份文件的秒數與各階段秒數、程序的記憶體高峰（Windows peak working set）、系統剩下的記憶體；LiLT 的載入秒數、記憶體增量、每頁毫秒。"""
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

for _k, _v in (("KMP_DUPLICATE_LIB_OK", "TRUE"), ("FLAGS_use_mkldnn", "0"), ("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True"),
               ("HF_HUB_OFFLINE", "1"), ("OPENVINO_TELEMETRY_OPTOUT", "1")):
    os.environ.setdefault(_k, _v)                        # 與 app.py 相同
HERE = Path(__file__).resolve().parent
EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".pdf", ".webp"}
CONFIGS = {"A_lilt": {"SELLER_MODEL": "lilt"}, "B_gbdt": {"SELLER_MODEL": "gbdt"}}


def gb(b) -> float:
    return round(b / 2**30, 2)


def files_from(args):
    out = []
    for a in args or [str(HERE / "samples")]:
        p = Path(a)
        out += sorted(f for f in p.iterdir() if f.suffix.lower() in EXT) if p.is_dir() else [p] if p.suffix.lower() in EXT else []
    return out


def worker(name, files, out_json, cpus=0):
    import psutil
    proc = psutil.Process()
    if cpus:                                             # 限制邏輯處理器（子程序 / 執行緒都繼承）
        proc.cpu_affinity(list(range(min(cpus, os.cpu_count() or cpus))))
    vm_min = psutil.virtual_memory().available
    rss = lambda: proc.memory_info().rss
    peak = lambda: getattr(proc.memory_info(), "peak_wset", proc.memory_info().rss)
    sys.path.insert(0, str(HERE))
    t = time.perf_counter()
    from runner import Pipeline, load_document
    pipe = Pipeline()
    pipe.ensure_engine(lambda m: None)
    r = {"config": name, "env": CONFIGS[name], "cpus": cpus or os.cpu_count(), "load_s": round(time.perf_counter() - t, 2), "rss_after_load_gb": gb(rss()),
         "accel": getattr(pipe.engine, "accel", "?"), "device": getattr(pipe.engine, "device", "?"), "docs": []}
    lilt = {"load_s": None, "rss_delta_gb": None, "ms": []}
    if name == "A_lilt":                                 # LiLT 單獨量：載入秒數與記憶體增量（網頁是第一份文件用到時才載入）
        import seller_rank
        r0, t0 = rss(), time.perf_counter()
        ok = seller_rank.get_lilt_seller() is not None
        lilt.update(load_s=round(time.perf_counter() - t0, 2), rss_delta_gb=gb(rss() - r0), loaded=ok)
    for rnd in (1, 2):
        for f in files:
            t = time.perf_counter()
            try:
                imgs = load_document(f)
                tim, res_all = {}, []
                for img in imgs:
                    res, _ = pipe.process_page(img, False, lambda m: None)
                    res_all.append(res)
                    for k, v in (res.get("summary") or {}).get("timing", {}).items():
                        tim[k] = round(tim.get(k, 0) + v, 3)
                sec = time.perf_counter() - t
                if name == "A_lilt":                     # 每頁強制跑一次 LiLT 選行（台灣單據平常不會用到）
                    rk = seller_rank.get_lilt_seller()
                    for res in res_all if rk is not None else ():
                        t0 = time.perf_counter()
                        rk.pick(res)
                        lilt["ms"].append(round((time.perf_counter() - t0) * 1000, 1))
                vm_min = min(vm_min, psutil.virtual_memory().available)
                r["docs"].append({"round": rnd, "file": f.name, "pages": len(imgs), "sec": round(sec, 2), "timing": tim,
                                  "rss_gb": gb(rss()), "peak_gb": gb(peak()), "sys_avail_gb": gb(psutil.virtual_memory().available)})
            except Exception as e:                       # noqa: BLE001
                r["docs"].append({"round": rnd, "file": f.name, "error": f"{type(e).__name__}: {e}"})
            print(f"  {name} 第 {rnd} 輪 {f.name}: {r['docs'][-1].get('sec', '失敗')} s", flush=True)
    r.update(peak_gb=gb(peak()), sys_avail_min_gb=gb(vm_min), lilt=lilt if name == "A_lilt" else None)
    Path(out_json).write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")


def median(v):
    v = sorted(v)
    return v[len(v) // 2] if v else None


def report(results, files, path_txt):
    import psutil
    vm = psutil.virtual_memory()
    L = [f"OCR 部署電腦量測（Phase 21 ⑤）  {time.strftime('%Y-%m-%d %H:%M')}",
         f"電腦：{platform.processor() or platform.machine()}；邏輯核心 {os.cpu_count()}；記憶體 {gb(vm.total)} GB（量測開始時剩 {gb(vm.available)} GB）；"
         f"{platform.platform()}；Python {platform.python_version()}",
         f"文件 {len(files)} 份：" + "、".join(f.name for f in files), ""]
    for r in results:
        if "error" in r:
            L.append(f"[{r['config']}] 失敗：{r['error']}")
            continue
        d1 = [d for d in r["docs"] if d["round"] == 1 and "sec" in d]
        d2 = [d for d in r["docs"] if d["round"] == 2 and "sec" in d]
        pp = [d["sec"] / max(1, d["pages"]) for d in d2]
        L.append(f"[{r['config']}] {json.dumps(r['env'], ensure_ascii=False)}  OCR：{r['device']} / {r['accel']}；邏輯處理器 {r.get('cpus')}")
        L.append(f"  載入 PaddleOCR {r['load_s']} s（之後程序記憶體 {r['rss_after_load_gb']} GB）")
        L.append(f"  第 1 輪（含其他模型第一次載入）合計 {sum(d['sec'] for d in d1):.1f} s；第 2 輪每頁中位數 {median(pp):.2f} s、最慢 {max(pp):.2f} s"
                 if pp else "  沒有成功的文件")
        L.append(f"  程序記憶體高峰 {r['peak_gb']} GB；系統剩下的記憶體最少 {r['sys_avail_min_gb']} GB")
        if r.get("lilt"):
            li = r["lilt"]
            L.append(f"  LiLT：載入 {li['load_s']} s、程序記憶體 +{li['rss_delta_gb']} GB、選行每頁中位數 {median(li['ms'])} ms"
                     + ("" if li.get("loaded") else "（沒有載入成功 → 網頁會退回梯度提升樹）"))
        for d in r["docs"]:
            if "error" in d:
                L.append(f"    第 {d['round']} 輪 {d['file']}：失敗 {d['error']}")
            elif d["round"] == 2:
                top = sorted(d["timing"].items(), key=lambda kv: -kv[1])[:4]
                L.append(f"    {d['file']}：{d['pages']} 頁 {d['sec']} s（" + "、".join(f"{k} {v:.2f}" for k, v in top) + f"）高峰 {d['peak_gb']} GB")
        L.append("")
    ok = [r for r in results if "error" not in r]
    if len(ok) == 2:
        a, b = ok
        L.append(f"LiLT 的代價（A − B）：程序記憶體高峰 {a['peak_gb'] - b['peak_gb']:+.2f} GB")
    Path(path_txt).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(sys.argv[2], [Path(p) for p in json.loads(sys.argv[3])], sys.argv[4], int(sys.argv[5]))
        return
    args, cpus = list(sys.argv[1:]), 0
    if "--cpus" in args:
        i = args.index("--cpus")
        cpus = int(args[i + 1])
        del args[i:i + 2]
    files = files_from(args)
    if not files:
        sys.exit("找不到影像（png / jpg / pdf …）")
    results = []
    for name, env in CONFIGS.items():
        out = HERE / f"measure_{name}.json"
        out.unlink(missing_ok=True)
        print(f"[{name}] 新程序 …", flush=True)
        cp = subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()), "--worker", name, json.dumps([str(f) for f in files]), str(out), str(cpus)],
                            env={**os.environ, **env, "PYTHONIOENCODING": "utf-8"}, cwd=str(HERE))
        results.append(json.loads(out.read_text(encoding="utf-8")) if out.exists() else {"config": name, "error": f"結束碼 {cp.returncode}"})
    (HERE / "measure_report.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    report(results, files, HERE / "measure_report.txt")


if __name__ == "__main__":
    main()
