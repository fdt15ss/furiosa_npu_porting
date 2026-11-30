"""Re-quantize every FP8 target of the BF16 checkpoint (qwen35_9b_fp8/quant_fp8.py rule) and compare with the official FP8.

Usage: quant_check.py <raw_dir> <fp8_official_dir>
Prints: whether the official FP8 tensor set equals the is_fp8() rule, the fraction of identical block scales and
identical FP8 bytes, and the mean relative reconstruction error of both versions against BF16.
"""
import json, os, sys, time

import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen38_27b import BLOCK as B, dropped, is_fp8

raw, off = sys.argv[1:3]
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "16")))
ri = json.load(open(os.path.join(raw, "model.safetensors.index.json")))["weight_map"]
oi = json.load(open(os.path.join(off, "model.safetensors.index.json")))["weight_map"]
off_fp8 = {k[:-len("_scale_inv")] for k in oi if k.endswith(".weight_scale_inv") and not dropped(k)}
rule = {k for k in ri if is_fp8(k)}
print("official fp8 (no mtp)", len(off_fp8), "rule", len(rule), "only official", sorted(off_fp8 - rule)[:5],
      "only rule", sorted(rule - off_fp8)[:5], flush=True)


def q(w):
    f = w.float()
    a = f.abs().unfold(0, B, B).unfold(1, B, B).amax((-1, -2))
    s = (a / 448).to(torch.bfloat16)
    s = torch.where(s > 0, s, torch.ones_like(s))
    e = s.float().repeat_interleave(B, 0).repeat_interleave(B, 1)
    return (f / e).to(torch.float8_e4m3fn), s


def deq(x, s):
    return x.float() * s.float().repeat_interleave(B, 0).repeat_interleave(B, 1)[: x.shape[0], : x.shape[1]]


t0 = time.time(); n = 0; s_eq = s_n = b_eq = b_n = 0; e_ours = e_off = 0.0
handles = {}
def get(d, sh):
    k = (d, sh)
    if k not in handles:
        handles[k] = safe_open(os.path.join(d, sh), "pt")
    return handles[k]
for k in sorted(rule & off_fp8):
    w = get(raw, ri[k]).get_tensor(k)
    ox = get(off, oi[k]).get_tensor(k); os_ = get(off, oi[k + "_scale_inv"]).get_tensor(k + "_scale_inv")
    qx, qs = q(w)
    s_eq += int((qs == os_).sum()); s_n += qs.numel()
    b_eq += int((qx.view(torch.uint8) == ox.view(torch.uint8)).sum()); b_n += qx.numel()
    wf = w.float(); den = wf.norm().item()
    e_ours += (deq(qx, qs) - wf).norm().item() / den; e_off += (deq(ox, os_) - wf).norm().item() / den
    n += 1
    if n % 50 == 0:
        print(n, "tensors", round(time.time() - t0), "s", flush=True)
    if len(handles) > 8:
        handles.clear()
print(f"compared {n} tensors: scale match {s_eq / s_n:.4%}, fp8 byte match {b_eq / b_n:.4%}, "
      f"rel err ours {e_ours / n:.5f} official {e_off / n:.5f}", flush=True)
sys.exit(0 if n and off_fp8 == rule else 1)
