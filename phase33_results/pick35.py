"""Phase 33（310）：第三輪的主系統用哪幾個純編碼器（規則在看 V3 之前寫死；PROTOCOL10 §2b）。開發資料 = V1 ＋ V2（161 份、1,620 組）。
分數 = 驗證器依文件 10 折交叉驗證的 F1，3 個種子平均；主要解碼 = 這幾個模型機率平均，另外每個模型各自解碼當投票（只有一個模型時沒有投票）。
規則：從分數最高的單一模型開始；每次加入「加進來之後分數最高」的一個，有變高才加，最多 3 個。
平手：試過的組合裡，和最高分差不到 0.5 分的都算平手（重抽的誤差約這麼大）→ 選 A4 掃描件上和老師一致率（a4dev34.py，52 頁，不訓練）最高的一組，因為第三輪是 A4。然後用全部開發資料練最後的驗證器。
驗證器的訓練資料 = V1＋V2 的人工答案 ＋ A4 頁（a4v：網路 PDF 畫成掃描圖、由我們讀字；標準 = 老師在 PDF 原文字上的輸出，a4set34.py）。交叉驗證的分數只用 V1＋V2 練、只看 V1＋V2；上面那 52 頁不在 a4v 裡。
加不加 A4 頁（2026-12-26 15:00 寫死）：選好模型之後，加和不加各練一個；加了之後那 52 頁的一致率變高、而且 V1＋V2 交叉驗證沒有掉超過 0.5 分 → 用加的，否則用不加的。
python -I pick35.py <候選,候選…> <輸出 json> <驗證器輸出 pkl>      每個候選要有 D:/p33/r2/enc4/<名稱>.pt 與 z_<名稱>.pt，A4 兩個資料夾（webread/w、a4v/w）裡的 z_<名稱>.pt、raw_<名稱>.pt（都是 e_eval5.sh 做的）"""
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE, E, B, PY, A4, TIE = Path(__file__).resolve().parent, "D:/p33/r2/enc4", "D:/p33/nb", "D:/miniconda3/envs/dev/python.exe", "D:/p33/r3/webread/w", 0.5
AV = "D:/p33/r3/a4v/w"                                     # 給驗證器練的 A4 頁


def run(*a):
    r = subprocess.run([PY, "-I", *map(str, a)], capture_output=True, text=True, encoding="utf-8", cwd=HERE); assert r.returncode == 0, r.stderr[-800:]
    return r.stdout


def data(m):
    """這一組模型的候選（做過的不重做）→ 檔名"""
    n = "_".join(m); f = f"{B}/y_{n}.pkl"
    if not Path(f).exists():
        for g in (m, *([x] for x in m)):
            for d, o in ((E, "wmix"), (AV, "ymix")):
                if not Path(q := f"{B}/{o}_{'_'.join(g)}").with_suffix(".pt").exists():
                    run("pair34.py", "--mix", ",".join(g), "--z", ",".join(f"{d}/z_{x}.pt" for x in g), "--out", q)
        run("verify34.py", "cand", "--out", f, "--pc", f"{B}/wmix_{n}_pc.pt", "--src", f"mix={B}/wmix_{n}.pt", *[y for x in m if len(m) > 1 for y in ("--src", f"{x}={B}/wmix_{x}.pt")],
            "--a4", AV, "--a4pc", f"{B}/ymix_{n}_pc.pt", "--a4src", f"mix={B}/ymix_{n}.pt", *[y for x in m if len(m) > 1 for y in ("--a4src", f"{x}={B}/ymix_{x}.pt")])
    return f


def f1(m, *o):
    v = [float(x) for x in re.findall(r"驗證器 召回 [\d.]+ 精確 [\d.]+ F1 ([\d.]+)", run("verify34.py", "cv", "--data", data(m), *o))]; assert len(v) == 3; s = round(sum(v) / 3, 2); print("＋".join(m), *o, v, "→", s, flush=True)
    return s


def ver(m, *o):
    """全部開發資料練的驗證器 → 檔名；o = --photo：不加 A4 頁"""
    f = f"{B}/yver{'p' if o else ''}_{'_'.join(m)}.pkl"
    if not Path(f).exists():
        run("verify34.py", "fit", "--data", data(m), "--out", f, *o)
    return f


def a4(m, *o):
    """A4 頁上和老師完整輸出的一致率（F1）"""
    n = "_".join(m); run("pair34.py", "--work", A4, "--ds", "intl", "--models", ",".join(m), "--verifier", ver(m, *o), "--dev", "cpu", "--out", f"pairs_{n}.json"); o = run("a4dev34.py", f"{A4}/pages_f.jsonl", f"{n}={A4}/pairs_{n}.json"); v = float(re.search(r"精確 [\d.]+ F1 ([\d.]+)", o)[1]); print("A4", "＋".join(m), *o, v, flush=True)
    return v


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); C = [c for c in sys.argv[1].split(",") if Path(f"{E}/z_{c}.pt").exists()]; S = {c: f1([c]) for c in C}; m = [max(C, key=S.get)]; best = S[m[0]]
    while len(m) < min(3, len(C)):
        q = {c: f1([*m, c]) for c in C if c not in m}; S.update({"+".join([*m, c]): v for c, v in q.items()}); c = max(q, key=q.get)
        if q[c] <= best:
            break
        m.append(c); best = q[c]
    T = {k: a4(k.split("+")) for k, v in S.items() if v >= best - TIE}; g = max(T, key=lambda k: (T[k], S[k])); m = g.split("+"); Q = {"加 A4 頁": [T[g], f1(m, "--plus")], "不加": [a4(m, "--photo"), S[g]]}; use = Q["加 A4 頁"][0] > Q["不加"][0] and Q["加 A4 頁"][1] >= Q["不加"][1] - TIE; shutil.copy(ver(m, *(() if use else ("--photo",))), sys.argv[3])
    Path(sys.argv[2]).write_text(json.dumps({"候選": C, "交叉驗證 F1": S, "平手的（A4 一致率）": T, "驗證器（A4 一致率、V1＋V2 交叉驗證）": Q, "驗證器有沒有加 A4 頁": use, "主系統": ",".join(m), "F1": S[g], "驗證器": sys.argv[3], "sha256": {f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in (sys.argv[3], *[f"D:/p33/runs/{x}/best.pt" for x in m])}}, ensure_ascii=False, indent=1), encoding="utf-8"); print("主系統", m, S[g])
