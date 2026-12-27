"""Phase 33（215）：頁面影像 → 凍結的 Qwen3-VL-4B 視覺塔 → 每頁兩張特徵圖（沒有 NVIDIA 顯卡時的做法）。
為什麼：三個同系列的文字模型犯一樣的錯（findings ⑲）→ 需要文字以外的資訊：粗體、框線、印刷 / 手寫、表頭底色。
內建顯示晶片只跑 24 個區塊的矩陣運算；切塊、位置編碼、取樣都在 CPU（取編號 / 遮罩的運算會讓 Intel 驅動當掉）。
/d/p33/venv_xpu/Scripts/python.exe -I vis33.py --data a.jsonl[,b.jsonl] --out D:/p33/vis [--side 1280] [--dev xpu]
  → <out>/<ds>/<id>.pt：{"h": [1024, 2gh, 2gw]（最後一層，16 px 一格）, "p": [2560, gh, gw]（合併後，32 px 一格）}，bfloat16；沒有擾動的整頁（訓練時的擾動用反算座標的方式取樣，見 sample）"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "webapp"))
import torch                                              # noqa: E402
import torch.nn.functional as F                           # noqa: E402

MODEL = "D:/p33/models/Qwen3-VL-4B-Instruct"


def path(root, r):
    from imgcache33 import name
    f = name(r); return Path(root) / f.parent.name / (f.stem + ".pt")


def sample(m, box, r=None):
    """每個 token 的影像特徵：框的中線上 3 個點取樣後平均 → [T, 3584]。box = 正規化座標；r = 擾動過的頁面 → 先反算回原頁的座標"""
    x0, y0, x1, y1 = box.float().unbind(-1); y = (y0 + y1) / 2; px = torch.stack([x0 + (x1 - x0) * k for k in (1 / 6, .5, 5 / 6)], -1)
    if r is not None and ("aff" in r or r.get("top")):
        sx, sy, tx, ty = r.get("aff", (1., 1., 0., 0.)); W, H, H0 = r["W"], r["H"], r.get("H0", r["H"])
        px = (px * W - tx) / sx / W; y = ((y * H - ty) / sy + r.get("top", 0.)) / H0
    g = torch.stack([px, y[:, None].expand_as(px)], -1) * 2 - 1
    return torch.cat([F.grid_sample(m[k][None].float(), g[None], mode="bilinear", padding_mode="border", align_corners=False)[0].mean(-1).T for k in ("h", "p")], 1)


class Tower:
    def __init__(s, dev):                                  # 區塊用 float16（與 float32 的特徵餘弦相似度 0.99999，快三成）
        from safetensors import safe_open
        from transformers import AutoConfig
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel
        c = AutoConfig.from_pretrained(MODEL).vision_config; c._attn_implementation = "sdpa"; s.dev = dev
        s.v = Qwen3VLVisionModel(c).float().eval().requires_grad_(False); W = {}
        wm = json.loads((Path(MODEL) / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]; pre = next(k for k in wm if "visual." in k).split("visual.")[0] + "visual."
        for f in {v for k, v in wm.items() if k.startswith(pre)}:
            with safe_open(str(Path(MODEL) / f), "pt") as h:
                W.update({k[len(pre):]: h.get_tensor(k).float() for k in h.keys() if k.startswith(pre)})
        s.v.load_state_dict(W); s.v.deepstack_merger_list = None; s.dt = torch.float16 if dev != "cpu" else torch.float32; s.v.blocks.to(dev, s.dt)

    @torch.no_grad()
    def __call__(s, r, side):
        import cv2
        import numpy as np
        from imgcache33 import make, name
        f = name(r)
        if not f.exists():
            x = make(r); assert f.exists(), x
        im = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR); k = side / max(r["W"], r["H"]); gw, gh = max(2, round(r["W"] * k / 32)), max(2, round(r["H"] * k / 32))
        im = cv2.cvtColor(cv2.resize(im, (gw * 32, gh * 32), interpolation=cv2.INTER_AREA if gw * 32 < im.shape[1] else cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
        p = (torch.from_numpy(im).permute(2, 0, 1).float() / 127.5 - 1).view(3, gh, 2, 16, gw, 2, 16).permute(1, 4, 2, 5, 0, 3, 6).unsqueeze(5).expand(-1, -1, -1, -1, -1, 2, -1, -1).reshape(gh * gw * 4, -1)
        v, g = s.v, torch.tensor([[1, 2 * gh, 2 * gw]])
        from transformers.models.qwen3_vl import modeling_qwen3_vl as Q
        ii, iw = Q.get_vision_interpolation_indices_and_weights(g, num_grid_per_side=v.num_grid_per_side, mode=v.interpolation_mode, align_corners=v.interpolation_align_corners, spatial_merge_size=v.config.spatial_merge_size, kwargs={})
        h = v.patch_embed(p); h = h + (v.pos_embed(ii) * iw[:, :, None]).sum(1)
        pe = tuple(x.to(s.dev, s.dt) for x in v.rotary_pos_emb(h, Q.get_vision_position_ids(g, v.spatial_merge_size, kwargs={}))); cu, _ = Q.get_vision_attention_seqlens(g, v.config, kwargs={}); h = h.to(s.dev, s.dt)
        for b in v.blocks:
            h = b(h, cu_seqlens=cu, position_embeddings=pe)
        h = h.float().cpu(); q = v.merger(h)
        return {"h": h.view(gh, gw, 2, 2, -1).permute(4, 0, 2, 1, 3).reshape(-1, 2 * gh, 2 * gw).to(torch.bfloat16).contiguous(), "p": q.view(gh, gw, -1).permute(2, 0, 1).to(torch.bfloat16).contiguous()}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", default="D:/p33/vis"); ap.add_argument("--side", type=int, default=1280); ap.add_argument("--dev", default="xpu")
    ap.add_argument("--threads", type=int, default=4); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args(); sys.argv = sys.argv[:1]; torch.set_num_threads(a.threads)
    R = {str(path(a.out, r)): r for f in a.data.split(",") for r in map(json.loads, open(f, encoding="utf-8")) if r.get("image")}; T = [(Path(p), r) for p, r in R.items() if not Path(p).exists()]; T = T[:a.limit] if a.limit else T
    print(len(R), "頁，要算", len(T), flush=True); V, t0 = Tower(a.dev) if T else None, time.time()
    for n, (p, r) in enumerate(T):
        m = V(r, a.side); p.parent.mkdir(parents=True, exist_ok=True); torch.save(m, str(p) + ".tmp"); Path(str(p) + ".tmp").replace(p)
        if n < 3 or n % 20 == 0:
            print(n + 1, tuple(m["h"].shape), f"{time.time() - t0:.0f} s", flush=True)
    print("完成", len(T), "頁", f"{time.time() - t0:.0f} s")
