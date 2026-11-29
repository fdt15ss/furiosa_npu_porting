"""Convert the BF16 Qwen3.5-9B checkpoint to block FP8 (E4M3, 128x128), Qwen3.6-27B-FP8 style.

Usage: quant_fp8.py <raw_dir> <fp8_dir>
"""
import json, os, shutil, sys, time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen35_9b import BLOCK as B, dropped, is_fp8

src, dst = sys.argv[1:3]
os.makedirs(dst, exist_ok=True)
idx = json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"]
torch.set_num_threads(12)


def q(w):
    r, c = w.shape
    if r % B or c % B:
        raise ValueError(f"shape not multiple of {B}: {w.shape}")
    f = w.float()
    if not torch.isfinite(f).all():
        raise ValueError("nonfinite")
    a = f.abs().unfold(0, B, B).unfold(1, B, B).amax((-1, -2))
    s = (a / 448).to(torch.bfloat16)
    s = torch.where(s > 0, s, torch.ones_like(s))
    e = s.float().repeat_interleave(B, 0).repeat_interleave(B, 1)
    return (f / e).to(torch.float8_e4m3fn), s


wm = {}; n = 0; nd = 0; nf = 0; t0 = time.time(); size = 0
for sh in sorted(set(idx.values())):
    out = {}
    with safe_open(os.path.join(src, sh), "pt") as f:
        for k in f.keys():
            if dropped(k):
                nd += 1
                continue
            t = f.get_tensor(k)
            if is_fp8(k):
                if t.ndim != 2:
                    raise ValueError(k)
                qq, s = q(t)
                if not torch.isfinite(qq.float()).all():
                    raise ValueError("overflow " + k)
                out[k] = qq; out[k[:-len("weight")] + "weight_scale_inv"] = s; n += 1
            elif t.dtype == torch.float32:
                # Qwen3.5-9B ships A_log and linear_attn.norm.weight in F32; the 27B checkpoints and the
                # txt_lin_in / norm kernels use BF16, and the NPU loader rejects F32 for them.
                out[k] = t.to(torch.bfloat16); nf += 1
            else:
                out[k] = t
    if not out:
        continue
    p = os.path.join(dst, sh); save_file(out, p, metadata={"format": "pt"}); size += os.path.getsize(p)
    for k in out:
        wm[k] = sh
    print(sh, "done", round(time.time() - t0), "s total", round(size / 1e9, 1), "GB", flush=True)
json.dump({"metadata": {"total_size": size}, "weight_map": wm}, open(os.path.join(dst, "model.safetensors.index.json"), "w"), indent=1)
print("quantized", n, "dropped mtp", nd, "f32->bf16", nf, "kept", len(wm), flush=True)
for x in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json",
          "preprocessor_config.json", "video_preprocessor_config.json", "vocab.json", "merges.txt"):
    if os.path.exists(os.path.join(src, x)):
        shutil.copy(os.path.join(src, x), dst)
