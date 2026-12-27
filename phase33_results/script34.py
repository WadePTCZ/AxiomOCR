"""Phase 33（293）：script33 的下一版。只改一個條件：頁面確定有韓文、泰文、阿拉伯文或天城文時，補讀的模型讀出那種文字而且信心 ≥ S_MIN，就採用，不再要求高過主模型的可信度。
為什麼：主模型的字表沒有這些字母，遇到「40,000원」會讀成「40,000」而且信心 0.998 → 原本的條件會留下少了單位的讀法。這些文字和拉丁字母不像，補讀的模型不會把數字或英文誤讀成它們。
西里爾字母和拉丁字母有很多長得一樣（TOTAL、CMP…）→ 維持原本的條件。用法和 script33 相同。"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import script33 as S                                       # noqa: E402

_old = S.fix_page


def fix_page(im, lines, k=1.0):
    keep, rec0, B = [dict(l) for l in lines], S.rec, {}

    def rec(name, crops):                                  # 記下補讀的模型對整頁每一行的讀法（fix_page 第二次呼叫時就是整頁）
        q = rec0(name, crops); B[name] = q; return q
    S.rec = rec
    try:
        done = _old(im, lines, k)
    finally:
        S.rec = rec0
    H, W = im.shape[:2]; ok = []
    for i, l in enumerate(keep):                           # 和 fix_page 選行的條件相同
        x0, y0, x1, y1 = [int(v * k) for v in l["box"]]; h, w = min(H, y1 + 2) - max(0, y0 - 2), min(W, x1 + 2) - max(0, x0 - 2)
        if min(h, w) >= 6 and w >= 0.8 * h:
            ok.append(i)
    for name in done:
        if name == "cyrillic":
            continue
        for i, (t, s) in zip(ok, B[name]):
            if not lines[i].get("src") and s >= S.S_MIN and re.search(f"[{S.SCRIPTS[name]}]", t):
                lines[i].update(text=t, score=s, src=name); done[name] += 1
    return done


S.fix_page = fix_page
if __name__ == "__main__":
    S.main()
