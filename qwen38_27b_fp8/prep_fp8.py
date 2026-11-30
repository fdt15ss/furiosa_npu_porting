"""Make the NPU model dir from the official Qwen3.8-27B-FP8: drop mtp.*, keep everything else as is.

Usage: prep_fp8.py <fp8_official_dir> <fp8_dir>
Shards without mtp tensors are hard-linked; the shard(s) holding mtp.* are rewritten without them.
config.json is the official one minus vision_token_id (same as qwen36_fp8 / qwen35_9b_fp8 make_config.py).
Any F32 tensor would be cast to BF16 (the NPU loader rejects F32 for A_log / norm); Qwen3.8-27B-FP8 has none.
"""
import json, os, shutil, sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen38_27b import EXTRA, dropped

src, dst = sys.argv[1:3]
os.makedirs(dst, exist_ok=True)
idx = json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"]
wm, size, nd, nf = {}, 0, 0, 0
for sh in sorted(set(idx.values())):
    keys = [k for k, v in idx.items() if v == sh]
    p, q = os.path.join(src, sh), os.path.join(dst, sh)
    if os.path.lexists(q):
        os.remove(q)
    with safe_open(p, "pt") as f:
        f32 = [k for k in keys if f.get_slice(k).get_dtype() == "F32"]
    if not any(dropped(k) for k in keys) and not f32:
        os.link(p, q)
        wm.update({k: sh for k in keys})
    else:
        out = {}
        with safe_open(p, "pt") as f:
            for k in keys:
                if dropped(k):
                    nd += 1; continue
                t = f.get_tensor(k)
                if t.dtype == torch.float32:
                    t = t.to(torch.bfloat16); nf += 1
                out[k] = t
        if not out:
            print(sh, "only mtp, skipped", flush=True); continue
        save_file(out, q, metadata={"format": "pt"}); wm.update({k: sh for k in out})
        print(sh, "rewritten", len(out), "tensors", flush=True)
    size += os.path.getsize(q)
json.dump({"metadata": {"total_size": size}, "weight_map": wm}, open(os.path.join(dst, "model.safetensors.index.json"), "w"), indent=1)
c = json.load(open(os.path.join(src, "config.json")))
c.pop("vision_token_id", None)
json.dump(c, open(os.path.join(dst, "config.json"), "w"), indent=1)
for x in EXTRA:
    if os.path.exists(os.path.join(src, x)):
        shutil.copy(os.path.join(src, x), dst)
qc = c["quantization_config"]
print("kept", len(wm), "dropped mtp", nd, "f32->bf16", nf, "size GB", round(size / 1e9, 1),
      "quant", {k: v for k, v in qc.items() if k != "modules_to_not_convert"}, "not_convert", len(qc.get("modules_to_not_convert", [])), flush=True)
