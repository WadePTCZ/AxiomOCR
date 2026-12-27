"""Phase 33（239）：拉丁文單據的語言先驗。
詞頻表 = wordfreq 3.1.1（資料 CC BY-SA 4.0，26 種拉丁字母語言）→ build() 抽成 D:/p33/tw/lang33.pkl，之後不再需要那個套件。
  languages(行文字)：每種語言的分數 = 這一頁不同的詞（≥ 3 個字母，不看重音）的平均 log10 詞頻（沒有的詞 = −8）→ 由高到低
  comma(分數)：最像的語言習慣用「,」當小數點，而且比英文、馬來文、菲律賓文高 ≥ 0.25
用途：小數點的判斷（lexfix33.seps）、補回重音符號（accent）。"""
import os
import pickle
import re
import sys
import unicodedata
from pathlib import Path

F = Path(os.environ.get("P33", "D:/p33")) / "tw/lang33.pkl"
LAT = "ca cs da de en es fi fil fr hu id is it lt lv ms nb nl pl pt ro sh sk sl sv tr".split()
DOT = {"en", "ms", "fil"}
SP = str.maketrans({"ł": "l", "Ł": "L", "ø": "o", "Ø": "O", "đ": "d", "Đ": "D", "ß": "s", "æ": "a", "Æ": "A", "ı": "i", "İ": "I"})
_D = {}


def bare(w):
    return "".join(c for c in unicodedata.normalize("NFD", w.translate(SP)) if not unicodedata.combining(c))


def build():
    sys.path.insert(0, "D:/p33/pylib/wf")
    from wordfreq import get_frequency_dict
    D = {}
    for g in LAT:
        d = {}
        for w, f in get_frequency_dict(g, "best").items():
            if f >= 1e-7 and len(w) >= 2 and re.fullmatch("[a-zà-öø-ÿāăąćĉčďđēėęěğģĩīįıķĺļľłńņňōőœŕřśşšţťũūůűųźżžșțǎ]+", w):
                d.setdefault(bare(w), []).append((w, f))
        D[g] = {b: sorted(v, key=lambda x: -x[1]) for b, v in d.items()}
        print(g, len(D[g]))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "webapp"))
    from trad import to_trad
    D["zh"] = {to_trad(w) for w, f in get_frequency_dict("zh", "best").items() if f >= 1e-7 and re.fullmatch("[㐀-鿿]{2,4}", w)}      # 中文：只用來判斷「是不是一個詞」
    F.write_bytes(pickle.dumps(D))


def data():
    if not _D:
        _D.update(pickle.loads(F.read_bytes()))
    return _D


def common():
    """任何一種語言裡詞頻 ≥ 1e-6 的詞（不看重音）"""
    if "*" not in _D:
        _D["*"] = {b for g, d in data().items() if g in LAT for b, o in d.items() if o[0][1] >= 1e-6}
    return _D["*"]


def tokens(T):
    return {w for t in T for w in re.findall(r"[^\W\d_]{3,}", t.lower()) if w.isascii() or re.fullmatch("[a-zà-ɏ]+", w)}


def languages(T):
    """→ [(平均 log10 詞頻, 語言, 認得幾個詞)…]，由高到低；詞太少（< 5 個）→ []"""
    import math
    W = {bare(w) for w in tokens(T)}
    if len(W) < 5:
        return []
    out = []
    for g, d in data().items():
        if g not in LAT:
            continue
        f = [sum(x for _, x in d[w]) if w in d else 0 for w in W]
        out.append((sum(math.log10(x) if x else -8 for x in f) / len(W), g, sum(x > 0 for x in f)))
    return sorted(out, reverse=True)


def own(S):
    """這一頁的語言（分數和最高的差 ≤ 0.4 的都算）的常用詞（詞頻 ≥ 1e-6；原樣與去掉重音的寫法）→ 本來就是對的詞，不拿標籤字典去改（Saale → Sale、trains → train）。S = languages() 的結果"""
    if not S or S[0][2] < 5:
        return frozenset()
    gs = "own " + " ".join(sorted(g for s, g, _ in S if s >= S[0][0] - 0.4))
    if gs not in _D:
        _D[gs] = frozenset(x for g in gs.split()[1:] for b, o in data()[g].items() if o[0][1] >= 1e-6 for x in (b, *(w for w, f in o if f >= 1e-6)))
    return _D[gs]


def comma(S):
    """這一頁的語言習慣用「,」當小數點？"""
    return bool(S) and S[0][1] not in DOT and S[0][2] >= 5 and S[0][0] - max(s for s, g, _ in S if g in DOT) >= 0.25


if __name__ == "__main__":
    build()
