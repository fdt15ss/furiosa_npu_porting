"""Shared Qwen3.8-27B facts: repos, pinned revisions, and which tensors are block FP8.

Qwen publishes both Qwen/Qwen3.8-27B (BF16) and Qwen/Qwen3.8-27B-FP8. The NPU runs the official FP8
checkpoint (mtp.* dropped, like qwen36_fp8 and qwen35_9b_fp8). The BF16 checkpoint is the CPU reference and
is re-quantized in memory by quant_check.py to check that the official FP8 follows the same rule as
qwen35_9b_fp8/quant_fp8.py (E4M3, 128x128 blocks, scale = block amax / 448 in BF16).
The config is identical to Qwen3.6-27B (only transformers_version differs), so the furiosa-llm registry
routes it to the Qwen3.6-27B-FP8 kernels with no size mismatch.
"""
import re

REPO = "Qwen/Qwen3.8-27B"
REV = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
FP8_REPO = "Qwen/Qwen3.8-27B-FP8"
FP8_REV = "c3a462cc3d38cf351f3b26cbd763469eeb74ef81"
BLOCK = 128

_FP8 = re.compile(
    r"^model\.language_model\.layers\.\d+\."
    r"(linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate_proj|up_proj|down_proj)|self_attn\.(q_proj|k_proj|v_proj|o_proj))"
    r"\.weight$"
)

FILES = ['*.safetensors', 'model.safetensors.index.json', 'config.json', 'generation_config.json', 'tokenizer.json',
         'tokenizer_config.json', 'chat_template.jinja', 'preprocessor_config.json', 'video_preprocessor_config.json',
         'vocab.json', 'merges.txt']
EXTRA = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json",
         "preprocessor_config.json", "video_preprocessor_config.json", "vocab.json", "merges.txt")


def is_fp8(name: str) -> bool:
    return bool(_FP8.match(name))


def dropped(name: str) -> bool:
    return name.startswith("mtp.")
