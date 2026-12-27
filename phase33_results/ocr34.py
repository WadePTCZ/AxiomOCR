"""Phase 33（311）：ocr33.py，但是一張圖就是一份、讀字時不再切（要不要切由 split34.py 事先決定；PDF 的一頁不切）。
原因：webapp 的 split_documents 看到兩個以上的表格就切開，A4 單據常常有兩個表格 → 76 頁裡誤切 4 頁，ocr33 之後又只留最大的一塊，其他塊的答案全部漏掉。
ocr33.py 是第二輪凍結的檔案，不改；這裡先把切割函式換掉再執行它。參數、輸出都相同。"""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "webapp"))
import layout                                             # noqa: E402

layout.split_documents = lambda im: [[0, 0, im.shape[1], im.shape[0]]]
runpy.run_path(str(HERE / "ocr33.py"), run_name="__main__")
