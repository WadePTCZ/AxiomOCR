"""Phase 33（310）：第三輪的凍結紀錄（PROTOCOL10）。和 freeze33.py 同樣的算法，換成第三輪的入口、權重、開發資料與「凍結之後才練完的模型」的固定做法（訓練腳本 ＋ 資料 ＋ 選模型的規則）。
python -I freeze35.py [--check]      → D:/p33/V3/freeze.json；--check：逐檔比對"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); _a, sys.argv = sys.argv, sys.argv[:1]
import freeze33 as F                                      # noqa: E402

D, O = "D:/p33", Path("D:/p33/V3/freeze.json")
F.ENTRY = ["accept34.sh", "sys34.sh", "split34.py", "ocr33.py", "ocr34.py", "turn34.py", "tilt33.py", "script34.py", "ink33.py", "page33.py", "open33.py", "vote33.py", "box34.py", "party34.py", "accent34.py", "a4set34.py", "imgcache33.py", "enc33.py", "enc34.py", "cpuinfer33.py", "kvllm33.py", "post33.py", "pair34.py", "verify34.py", "pick35.py", "a4dev34.py", "metric33.py", "accept33.py", "final33.py", "final34.py", "rely33.py", "base_run34.sh", "base33.py", "mkv33.py", "mkv2_33.py", "swap33.py", "pseudo33.py"]
RUNS = ["L2", "L2s", "L2w", "E210", "E210n", "E210d", "S2"]       # 已經練好的
LATER = [f"{D}/{x}" for x in ("n8.sh", "ew.sh", "mm.sh", "big.sh", "chip2.sh", "web2.sh", "e4.sh", "e5.sh", "e_eval5.sh", "a4v.sh", "a4v_more.sh", "a4v_pred.sh", "next1.sh", "webnorm.py", "web_join2.py", "web_cand_dom.py", "web_sget.py", "v3get.sh", "v3.py")]      # 之後才練完的模型（E210w、MB、B21）：腳本
SRC = [f"{D}/{x}" for x in ("models/EuroBERT-2.1B", "models/EuroBERT-210m", "models/lilt-infoxlm-base", "models/mmBERT-base", "clean", "extra/swap/pool_t.jsonl", "extra/swap/pubpl_t.jsonl", "extra/swap/pubpl2_t.jsonl", "extra/swap/web_t.jsonl", "x/pl_s2.jsonl", "x/pl_w.jsonl", "x/webpl/held.json", "x/webpl/held_ver.json", "V3/cand.json", "V/tw.gt.json", "V/intl.gt.json", "V2/tw.gt.json", "V2/intl.gt.json", "r2/v1tw/pages_f3f.jsonl", "r2/v1intl/pages_f3g.jsonl", "r2/v1tw/v1_e.jsonl", "r2/v1intl/v1_e.jsonl", "V2/tw/pages_f.jsonl", "V2/intl/pages_f.jsonl", "r3/webread/list.json", "r3/webread/gt", "r3/webread/w/pages_f.jsonl", "r3/webread/ref.json", "r3/a4v/list.json", "r3/a4v/text.jsonl", "r3/a4v/ref.json", "r3/a4v/w/pages.jsonl", "r3/a4v/w/pages_f.jsonl", "x/webpl/p_00.jsonl", "x/webpl/p_00.raw.pt", "nb/ver_EEn.pkl", "nb/ver_LE.pkl", "nb/ver_S2.pkl")]

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); ap = argparse.ArgumentParser(); ap.add_argument("--check", action="store_true"); a = ap.parse_args(_a[1:])
    if a.check:
        old = json.loads(O.read_text(encoding="utf-8")); bad = [p for p, s in old.items() if not Path(p).exists() or F.sha(p) != s]; print("和凍結時相同" if not bad else f"不同：{bad}"); sys.exit(bool(bad))
    L = [p.as_posix() for p in F.deps()] + [f"{D}/runs/{r}/{x}" for r in RUNS for x in ("best.pt", "cfg.json") if (Path(D) / "runs" / r / x).exists()] + F.DATA + LATER + SRC + [p.as_posix() for p in sorted(Path(D, "x/webpl2").glob("p_*.jsonl"))]; miss = [p for p in L if not Path(p).exists()]; assert not miss, miss
    R = {p: F.sha(p) for p in L}; O.write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8"); [print(s[:16], p) for p, s in R.items()]; print(f"{len(R)} 項；整份清單的 sha256 {F.sha(O)}")
