"""Write the FP8 config.json: Qwen3.5-9B config + a quantization_config in the official Qwen3.6-27B-FP8 schema.

Usage: make_config.py <raw_dir> <fp8_dir>
Takes the scheme (fp8, e4m3, dynamic activations, 128x128 blocks) from the official 27B FP8 config and
rebuilds modules_to_not_convert for the 9B layer count. The furiosa-llm model registry keys on
quant_method, so this is what routes the build to the w8fa8 qwen3_5 kernels.
"""
import json, os, sys, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen35_9b import modules_to_not_convert

raw, fp8 = sys.argv[1:3]
off = json.loads(urllib.request.urlopen(urllib.request.Request(
    "https://huggingface.co/Qwen/Qwen3.6-27B-FP8/raw/main/config.json", headers={"User-Agent": "hf-check"}), timeout=30).read())
qc = {k: v for k, v in off["quantization_config"].items() if k != "modules_to_not_convert"}
names = json.load(open(os.path.join(raw, "model.safetensors.index.json")))["weight_map"]
qc["modules_to_not_convert"] = modules_to_not_convert(names)
c = json.load(open(os.path.join(raw, "config.json")))
c["quantization_config"] = qc
c.pop("vision_token_id", None)
json.dump(c, open(os.path.join(fp8, "config.json"), "w"), indent=1)
print("wrote", os.path.join(fp8, "config.json"), "quant", {k: v for k, v in qc.items() if k != "modules_to_not_convert"},
      "not_convert", len(qc["modules_to_not_convert"]))
