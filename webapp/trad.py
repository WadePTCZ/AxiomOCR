"""簡體 → 繁體（webapp 新增）。
PP-OCRv6 的 rec 字典同時有繁簡字，訓練資料以簡體為主，所以字形相近時常輸出簡體（税、额、写、铜…）。
做法：
  1. CTC 機率矩陣 P（T × V）上，把每個「只屬於簡體」的字的機率併到對應的繁體字：P[:, 繁] += P[:, 簡]，P[:, 簡] = 0。
     → 解碼、N-best、證據彙整都在繁體上進行（等於對 P 乘上一個 V × V 的合併矩陣）。
  2. 字串（PaddleOCR 整頁 OCR 的文字、rec 的文字）逐字轉換。
「只屬於簡體」= OpenCC STCharacters 的對照不含自己；台、后、里、干、面 這類繁體也在用的字不轉。
對照有多個繁體時取第一個（OpenCC 依常用程度排列，例如 发 → 發）。
字典：OpenCC data/dictionary/STCharacters.txt（Apache-2.0），複製在 data/opencc_STCharacters.txt。
"""
from pathlib import Path
from typing import Dict, List

import numpy as np

_DICT = Path(__file__).parent / "data" / "opencc_STCharacters.txt"


def _load() -> Dict[str, str]:
    m = {}
    for line in _DICT.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#") or "\t" not in line:
            continue
        s, ts = line.split("\t", 1)
        ts = ts.split()
        if len(s) == 1 and ts and s not in ts:
            m[s] = ts[0]
    return m


S2T: Dict[str, str] = _load()
# [Phase 22] OpenCC 的一對多取第一個不一定對：签 →「籤 簽」→ 單據上的「簽名 / 簽章 / 簽署 / 簽收」被轉成「籤」（環境檢驗報告）
S2T.update({"签": "簽"})
_TABLE = str.maketrans(S2T)


def to_trad(s: str) -> str:
    return s.translate(_TABLE) if s else s


class ProbMerger:
    """把 rec 字典裡簡體字的欄位併到繁體字的欄位（繁體字不在字典裡的，留給字串轉換處理）。"""
    def __init__(self, chars: List[str]):
        idx = {c: i for i, c in enumerate(chars)}
        pairs = [(i, idx[S2T[c]]) for i, c in enumerate(chars) if c in S2T and S2T[c] in idx]
        self.src = np.array([p[0] for p in pairs], dtype=int)
        self.dst = np.array([p[1] for p in pairs], dtype=int)

    def __call__(self, P: np.ndarray) -> np.ndarray:
        if not len(self.src):
            return P
        Q = P.copy()
        np.add.at(Q, (slice(None), self.dst), P[:, self.src])
        Q[:, self.src] = 0.0
        return Q
