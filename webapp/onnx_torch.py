"""[Phase 44] 用 torch 執行 PP-OCR 的 ONNX 檔（偵測、辨識），讓讀字可以跑在 NVIDIA 顯示卡上。不用 onnx、onnxruntime 套件；只支援這幾個模型用到的運算，遇到別的就在載入時報錯。
為什麼不用 GPU 版 PaddleOCR：它和 torch 的 cuDNN 不能放在同一個程序，而且沒有 GTX 10 系列的核心；配對的編碼器本來就需要 torch。
數值：單精度、不開 TF32 → 和 OpenVINO（CPU、f32）的機率誤差約 1e-5（實測一張合成單據：門檻與選字完全相同）。
Net(檔案, "cuda")(x=[N×C×H×W 的 numpy]) → [輸出的 numpy]，介面和 ocr_core.OVRunner 相同。"""
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

TYPES = {1: np.float32, 6: np.int32, 7: np.int64, 9: np.bool_, 11: np.float64}      # TensorProto.DataType


def fields(b):
    """protobuf 的一個訊息 → [(欄位編號, 值)]；值 = 整數、4／8 個位元組或一段位元組"""
    i, n = 0, len(b)

    def varint():
        nonlocal i
        v = s = 0
        while True:
            c = b[i]; i += 1; v |= (c & 127) << s; s += 7
            if c < 128:
                return v
    while i < n:
        k = varint(); w = k & 7
        if w == 0:
            v = varint()
        else:
            m = {1: 8, 5: 4}.get(w) or varint(); v = b[i:i + m]; i += m
        yield k >> 3, v


def ints(vs):
    """重複的整數欄位：一個一個放或壓在一起都可以"""
    out = []
    for v in vs:
        out += [v] if isinstance(v, int) else [x for _, x in fields(b"".join(b"\x08" + p for p in split(v)))]
    return [x - (1 << 64) if x >> 63 else x for x in out]


def split(v):
    """壓在一起的 varint → 一個一個的位元組"""
    a, out = 0, []
    for i, c in enumerate(v):
        if c < 128:
            out.append(bytes(v[a:i + 1])); a = i + 1
    return out


def tensor(b):
    d = {}
    for k, v in fields(b):
        d.setdefault(k, []).append(v)
    t = TYPES[d[2][0]]; dims = ints(d.get(1, []))
    if 9 in d:
        a = np.frombuffer(d[9][0], t)
    elif t == np.float32:
        a = np.frombuffer(b"".join(d.get(4, [])), t)
    else:
        a = np.array(ints(d.get(7, d.get(5, []))), t)
    return a.reshape(dims).copy()


def attribute(b):
    d = {}
    for k, v in fields(b):
        d.setdefault(k, []).append(v)
    f = lambda v: struct.unpack("<f", v)[0]      # noqa: E731
    if 5 in d:
        v = tensor(d[5][0])
    elif 8 in d:
        v = ints(d[8])
    elif 7 in d:
        q = b"".join(d[7]); v = list(struct.unpack(f"<{len(q) // 4}f", q))
    elif 4 in d:
        v = bytes(d[4][0]).decode()
    elif 2 in d:
        v = f(d[2][0])
    else:
        v = ints(d.get(3, [0]))[0]
    return bytes(d[1][0]).decode(), v


def graph(path):
    """→ (運算 [(種類, 輸入, 輸出, 屬性)], {名稱: 常數}, 輸入名稱, 輸出名稱)"""
    b = memoryview(Path(path).read_bytes()); g = next(v for k, v in fields(b) if k == 7); N, C, I, O = [], {}, [], []
    for k, v in fields(g):
        if k == 1:
            d = {}
            for q, x in fields(v):
                d.setdefault(q, []).append(x)
            s = lambda q: [bytes(x).decode() for x in d.get(q, [])]      # noqa: E731
            N.append((s(4)[0], s(1), s(2), dict(attribute(x) for x in d.get(5, []))))
        elif k == 5:
            C[next(bytes(x).decode() for q, x in fields(v) if q == 8)] = tensor(v)
        elif k in (11, 12):
            (I if k == 11 else O).append(next(bytes(x).decode() for q, x in fields(v) if q == 1))
    return N, C, [i for i in I if i not in C], O


def pads(a, x, fill=0.0):
    """→ (x, 對稱的邊界)；上下左右不同時先補好。SAME_UPPER：輸出 = ⌈輸入 ÷ 步幅⌉，要補的是單數時多的一格在右邊、下面"""
    p = a.get("pads", [0, 0, 0, 0])
    if a.get("auto_pad", "NOTSET") != "NOTSET":
        assert a["auto_pad"] == "SAME_UPPER" and set(a.get("dilations", [1])) == {1}, a
        t = [max((-(-n // d) - 1) * d + k - n, 0) for n, k, d in zip(x.shape[2:], a["kernel_shape"], a.get("strides", [1, 1]))]; p = [t[0] // 2, t[1] // 2, t[0] - t[0] // 2, t[1] - t[1] // 2]
    return (x, (p[0], p[1])) if p[:2] == p[2:] else (F.pad(x, (p[1], p[3], p[0], p[2]), value=fill), (0, 0))


def conv(a, x, w, b=None):
    x, p = pads(a, x); return F.conv2d(x, w, b, a.get("strides", 1), p, a.get("dilations", 1), a.get("group", 1))


def deconv(a, x, w, b=None):
    p = a.get("pads", [0, 0, 0, 0]); assert p[:2] == p[2:] and "output_shape" not in a, a
    return F.conv_transpose2d(x, w, b, a.get("strides", 1), p[:2], a.get("output_padding", 0), a.get("group", 1), a.get("dilations", 1))


def maxpool(a, x):
    x, p = pads(a, x, float("-inf")); return F.max_pool2d(x, a["kernel_shape"], a.get("strides", 1), p, a.get("dilations", 1), bool(a.get("ceil_mode", 0)))


def avgpool(a, x):
    assert not any(a.get("pads", [])) and a.get("auto_pad", "NOTSET") == "NOTSET", a
    return F.avg_pool2d(x, a["kernel_shape"], a.get("strides", 1), 0, bool(a.get("ceil_mode", 0)))


def resize(a, x, roi=None, scales=None, sizes=None):
    assert a.get("mode", "nearest") == "nearest" and a.get("coordinate_transformation_mode") == "asymmetric" and a.get("nearest_mode") == "floor", a
    if sizes is not None and sizes.numel():
        return F.interpolate(x, size=sizes.tolist()[2:], mode="nearest")
    s = [int(v) for v in scales.tolist()]; assert s == scales.tolist() and s[:2] == [1, 1], scales
    return x.repeat_interleave(s[2], 2).repeat_interleave(s[3], 3)


def reshape(a, x, s):
    s = s.tolist(); return x.reshape([x.shape[i] if v == 0 and not a.get("allowzero") else v for i, v in enumerate(s)])


def cut(a, x, st, en, ax=None, step=None):
    ax = ax.tolist() if ax is not None else range(len(st)); step = step.tolist() if step is not None else [1] * len(st); ix = [slice(None)] * x.dim()
    for q, s, e, d in zip(ax, st.tolist(), en.tolist(), step):
        ix[q] = slice(s, e, d)
    return x[tuple(ix)]


def squeeze(a, x, ax=None):
    for q in sorted((i % x.dim() for i in (ax.tolist() if ax is not None else [i for i, n in enumerate(x.shape) if n == 1])), reverse=True):
        x = x.squeeze(q)
    return x


def unsqueeze(a, x, ax):
    n = x.dim() + ax.numel()
    for q in sorted(i % n for i in ax.tolist()):
        x = x.unsqueeze(q)
    return x


OPS = {
    "Identity": lambda a, x: x, "Relu": lambda a, x: F.relu(x), "Sigmoid": lambda a, x: torch.sigmoid(x), "Erf": lambda a, x: torch.erf(x),
    "HardSigmoid": lambda a, x: (x * a.get("alpha", 0.2) + a.get("beta", 0.5)).clamp(0, 1),
    "Add": lambda a, x, y: x + y, "Mul": lambda a, x, y: x * y, "Div": lambda a, x, y: x / y, "MatMul": lambda a, x, y: x @ y,
    "Conv": conv, "ConvTranspose": deconv, "MaxPool": maxpool, "AveragePool": avgpool, "Resize": resize,
    "BatchNormalization": lambda a, x, s, b, m, v: F.batch_norm(x, m, v, s, b, False, 0.0, a.get("epsilon", 1e-5)),
    "LayerNormalization": lambda a, x, s, b=None: F.layer_norm(x, x.shape[a.get("axis", -1):], s, b, a.get("epsilon", 1e-5)),
    "Softmax": lambda a, x: torch.softmax(x, a.get("axis", -1)), "ReduceMean": lambda a, x: x.mean(a["axes"], bool(a.get("keepdims", 1))),
    "Concat": lambda a, *x: torch.cat(x, a["axis"]), "Transpose": lambda a, x: x.permute(a["perm"]), "Reshape": reshape,
    "Shape": lambda a, x: torch.tensor(x.shape), "Slice": cut, "Squeeze": squeeze, "Unsqueeze": unsqueeze,
}


class Net:
    def __init__(s, path, dev="cuda"):
        N, C, I, s.out = graph(path); assert len(I) == 1, I
        s.dev, s.inp = torch.device(dev), I[0]; torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False; torch.backends.cudnn.benchmark = False
        put = lambda v: torch.from_numpy(v).to(s.dev) if v.dtype.kind == "f" and v.ndim else torch.from_numpy(np.atleast_1d(v) if v.dtype.kind == "f" else v)      # noqa: E731  整數（形狀）留在 CPU
        s.C, s.N = {k: put(v) for k, v in C.items()}, []
        for op, i, o, a in N:
            if op == "Constant":
                s.C[o[0]] = put(np.asarray(a["value"]))
            elif op == "Identity" and i[0] in s.C:
                s.C[o[0]] = s.C[i[0]]
            else:
                s.N.append((OPS[op], i, o[0], a))
        for k, v in s.C.items():                          # 純量的小數（epsilon、縮放）也要在同一個裝置上
            if v.is_floating_point() and v.device != s.dev and v.numel() == 1:
                s.C[k] = v.to(s.dev)
        last = {}
        for k, (_, i, _, _) in enumerate(s.N):
            for x in i:
                last[x] = k
        s.free = [[x for x in i if x and x not in s.C and last[x] == k and x not in s.out] for k, (_, i, _, _) in enumerate(s.N)]      # 用完的中間結果馬上放掉（大張的頁面很占記憶體）

    @torch.inference_mode()
    def __call__(s, x=None, **kw):
        x = x if x is not None else kw["x"]; x = x[0] if isinstance(x, (list, tuple)) else x
        V = {s.inp: torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(s.dev)}; C = s.C
        for (f, i, o, a), z in zip(s.N, s.free):
            V[o] = f(a, *[(V[k] if k in V else C[k]) if k else None for k in i])
            for k in z:
                V.pop(k, None)
        return [V[o].cpu().numpy() for o in s.out]
