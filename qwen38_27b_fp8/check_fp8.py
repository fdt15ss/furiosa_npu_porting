"""Check the FP8 checkpoint: every expected tensor present, FP8 only where expected, each with a scale.

Usage: check_fp8.py <raw_dir> <fp8_dir>
"""
import collections, glob, json, os, struct, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen38_27b import dropped, is_fp8

raw, d = sys.argv[1:3]
H = {}
for f in glob.glob(d + "/*.safetensors"):
    with open(f, "rb") as x:
        n = struct.unpack("<Q", x.read(8))[0]; h = json.loads(x.read(n)); h.pop("__metadata__", None); H.update(h)
src = json.load(open(os.path.join(raw, "model.safetensors.index.json")))["weight_map"]
exp = {k for k in src if not dropped(k)} | {k[:-6] + "weight_scale_inv" for k in src if is_fp8(k)}
print("tensors", len(H), "expected", len(exp), "missing", len(exp - set(H)), "extra", len(set(H) - exp))
print(collections.Counter(v["dtype"] for v in H.values()))
fp8 = {k for k, v in H.items() if v["dtype"] == "F8_E4M3"}
print("fp8 tensors", len(fp8), "fp8 without scale", sum(1 for k in fp8 if k[:-6] + "weight_scale_inv" not in H),
      "fp8 not in rule", sum(1 for k in fp8 if not is_fp8(k)))
print("size GB", round(sum(os.path.getsize(f) for f in glob.glob(d + "/*.safetensors")) / 1e9, 1))
