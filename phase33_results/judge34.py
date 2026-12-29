"""Phase 44：E5 的配對——決策模型（視覺語言模型 H2O-Lightning-4B ＋ LoRA）幫驗證器判斷沒把握的候選。
只問「紅框裡的字是不是藍框那個標籤完整的值」，只讀第一個字母 A／B 的機率（兩種選項順序平均）；**不生成文字、不改字、不會多出新的配對**：答案變成 3 個特徵，由第二個驗證器決定留不留。
1. verify34.py apply … --judge <夾>      → <夾>/q.jsonl（可靠度 0.03～0.97 的候選，每題一張裁圖）、state.pkl（頁面紀錄、候選與特徵）
2. python -I judge34.py <夾> <模型資料夾> <LoRA 資料夾 或 -> [套件資料夾]      → <夾>/a.jsonl。需要 NVIDIA 顯示卡、transformers、bitsandbytes（4 位元）、peft
3. verify34.py judged … --judge <夾>     → 配對"""
import json
import pickle
import sys
import time
from pathlib import Path

LO, HI, TOK = 0.03, 0.97, 2500                            # 只問這個範圍的候選；一批的總長度（題數 × 最長的一題，單位是字元）
SYS = "You are a decision engine. You read a record and answer one question about it by choosing exactly one option. Reply with a single letter."
ASK = "Is the text in the red box the complete value that belongs to the label in the blue box?"
YES = ("yes", "the value belongs to exactly this label, and neither text is cut off or has extra words"); NO = ("no", "the value belongs to another label or to no label, or one of the two texts is cut off or has extra words")


def crop(r, c, im):
    """包含標籤和值的區域（四周多留幾個字高），標籤畫藍框、值畫紅框（im = BGR）"""
    import cv2
    import numpy as np
    k = im.shape[1] / r["W"]; B = np.array([*c["kb"], *c["vb"]], float) * k; h = float(np.median(B[:, 3] - B[:, 1])); x0, y0, x1, y1 = max(0, B[:, 0].min() - 4 * h), max(0, B[:, 1].min() - 2.5 * h), min(im.shape[1], B[:, 2].max() + 4 * h), min(im.shape[0], B[:, 3].max() + 2.5 * h)
    a = im[int(y0):int(y1), int(x0):int(x1)].copy(); s = min(1.0, 1024 / max(a.shape[:2]), (900000 / (a.shape[0] * a.shape[1])) ** 0.5); a = cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else a
    for G, col in ((c["kb"], (255, 80, 0)), (c["vb"], (0, 0, 230))):
        for b in G:
            p = [int((b[0] * k - int(x0)) * s) - 2, int((b[1] * k - int(y0)) * s) - 2, int((b[2] * k - int(x0)) * s) + 2, int((b[3] * k - int(y0)) * s) + 2]; cv2.rectangle(a, p[:2], p[2:], col, 2)
    return a


def put(w, pages):
    """pages = [(頁面紀錄 r, 候選 C, 特徵 X, 可靠度 q)] → 題目資料夾"""
    import cv2
    import numpy as np
    w = Path(w); w.mkdir(parents=True, exist_ok=True); n = 0
    with open(w / "q.jsonl", "w", encoding="utf-8") as fo:
        for i, (r, C, X, q) in enumerate(pages):
            im = None
            for j, c in enumerate(C):
                if LO <= q[j] <= HI:
                    im = cv2.imdecode(np.fromfile(r["image"], np.uint8), 1) if im is None else im; f = f"{i}_{j}.png"; cv2.imencode(".png", crop(r, c, im), [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tofile(w / f)
                    fo.write(json.dumps({"at": [r["id"], j], "image": f, "key": c["key"], "value": c["value"]}, ensure_ascii=False) + "\n"); n += 1
    (w / "state.pkl").write_bytes(pickle.dumps({r["id"]: (r, C, X) for r, C, X, _ in pages})); return n


def feats(C, v, cover):
    """v = 每個候選的 P(是)（沒問的是 nan）→ 3 個特徵：自己的、搶同一個值的對手的最高分、同一個標籤別的值的最高分"""
    import numpy as np
    n = range(len(C)); best = lambda J: max((v[x] for x in J if not np.isnan(v[x])), default=np.nan)      # noqa: E731
    return np.array([[v[a], best([b for b in n if b != a and cover(C[a]["vb"], C[b]["vb"])[0] >= 0.5]), best([b for b in n if b != a and cover(C[a]["kb"], C[b]["kb"])[0] >= 0.5 and cover(C[a]["vb"], C[b]["vb"])[0] < 0.5])] for a in n], float).reshape(-1, 3)


def answers(w):
    return {tuple(x["at"]): x["p"] for x in map(json.loads, open(Path(w) / "a.jsonl", encoding="utf-8"))}


def main():
    w, md, lora, *ov = sys.argv[1:]; w, md = Path(w), Path(md); sys.path[:0] = ov; sys.stdout.reconfigure(encoding="utf-8")
    T = [json.loads(l) for l in open(w / "q.jsonl", encoding="utf-8")]
    if not T:
        (w / "a.jsonl").write_text("", encoding="utf-8"); print("沒有要問的"); return
    import torch
    if torch.cuda.get_device_capability(0)[0] < 7:
        sys.modules["fla"] = None                         # GTX 10 系列：flash-linear-attention 的 Triton 核心要 7.0 以上 → transformers 改用 torch 的實作（比較慢，答案相同）
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer, BitsAndBytesConfig
    dt = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16      # 舊卡（GTX 10 系列）沒有 bfloat16
    t0 = time.time(); t = md / "tokenizer"; Z = AutoProcessor.from_pretrained(md, tokenizer=AutoTokenizer.from_pretrained(t)); Z.tokenizer.padding_side = "left"
    M = AutoModelForImageTextToText.from_pretrained(md, dtype=dt, device_map={"": 0}, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dt, llm_int8_skip_modules=["visual", "lm_head"])).eval()
    if lora != "-":
        from peft import PeftModel
        M = PeftModel.from_pretrained(M, lora).eval()
    A, B = ([i[0] for x in (c, " " + c) for i in [Z.tokenizer.encode(x, add_special_tokens=False)] if len(i) == 1] for c in "AB")

    def prompt(x, O):
        rec = json.dumps({"image": "[image 1]", "document": "invoice, receipt, ticket, purchase order, quotation or form", "blue box (label)": x["key"], "red box (value)": x["value"], "note": "The blue box marks a label and the red box marks a value. Table lines and stamps are not part of the text."}, ensure_ascii=False, separators=(",", ":"))
        u = f"record: {rec}\nquestion: {ASK}\noptions:\n" + "\n".join(f"{a}) {n}: {d}" for a, (n, d) in zip("AB", O))
        return Z.apply_chat_template([{"role": "system", "content": SYS}, {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": u}]}, {"role": "assistant", "content": "Answer:"}], tokenize=False, continue_final_message=True)

    def p_yes(X):
        G = [Image.open(w / x["image"]).convert("RGB") for x in X]; q = Z(text=[prompt(x, O) for O in ((YES, NO), (NO, YES)) for x in X], images=G * 2, padding=True, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            p = torch.softmax(M(**q, logits_to_keep=1).logits[:, -1].float(), -1)
        a, b = p[:, A].sum(1), p[:, B].sum(1); y = (a / (a + b)).tolist(); return [(y[i] + 1 - y[len(X) + i]) / 2 for i in range(len(X))]
    size = lambda x: (lambda g: g[0] * g[1] / 1024 + 190)(Image.open(w / x["image"]).size)      # noqa: E731  約幾個字元
    S, G = sorted(((size(x), i) for i, x in enumerate(T))), []
    for c, i in S:                                        # 大小相近的一起問
        if G and (len(G[-1]) + 1) * 2 * c <= TOK:
            G[-1].append(i)
        else:
            G.append([i])
    with open(w / "a.jsonl", "w", encoding="utf-8") as fo:
        for g in G:
            for i, p in zip(g, p_yes([T[i] for i in g])):
                fo.write(json.dumps({"at": T[i]["at"], "p": round(p, 5)}, ensure_ascii=False) + "\n")
    print(f"{len(T)} 題，{time.time() - t0:.0f} 秒，顯示記憶體最多 {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
