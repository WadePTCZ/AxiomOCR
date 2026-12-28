"""Phase 39（365）：enc34.py 原樣執行，但編碼器放在 NVIDIA 顯示卡（--dev cuda）。
配對流程的其他程序都看不到 NVIDIA 顯示卡（CUDA_VISIBLE_DEVICES=-1），只有這一個看得到（KV33_GPU = 第幾張，預設 0）。
kvllm33 看到 NVIDIA 顯示卡就把資料放上去，但段落層級的頭在 CPU → 固定用 CPU（和用 Intel 內建顯示晶片時相同）。
顯示記憶體實測最多用 3.8 GB（1,086 行的一頁）。可用的不到 5 GB → 結束，由 kv33.py 換下一種裝置（不夠時 Windows 會改用主記憶體，不會出錯但很慢）。
可用量要問 nvidia-smi：Windows 上 torch.cuda.mem_get_info 看不到別的程序用掉的部分。"""
import os
import runpy
import subprocess
import sys
from pathlib import Path

G = os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("KV33_GPU", "0"); os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")      # 要在 import torch 之前；編號和 nvidia-smi 相同
free = int(subprocess.run(["nvidia-smi", "-i", G.split(",")[0], "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout) / 1024
if free < 5:
    sys.exit(f"NVIDIA 顯示卡的可用記憶體不夠：{free:.1f} GB，需要 5 GB")
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "webapp")]; av = sys.argv
import torch                                              # noqa: E402
import kvllm33 as K                                       # noqa: E402

K.DEV = torch.device("cpu"); sys.argv = [str(HERE / "enc34.py"), *av[1:]]
runpy.run_path(sys.argv[0], run_name="__main__")
print(f"最高顯示記憶體 {torch.cuda.max_memory_reserved() / 2 ** 30:.1f} GB")
