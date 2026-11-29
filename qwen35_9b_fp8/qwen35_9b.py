"""Shared Qwen3.5-9B facts: repo, pinned revision, and which tensors become block FP8.

Qwen does not publish a Qwen3.5-9B-FP8, so the targets follow the rule of the official
Qwen/Qwen3.6-27B-FP8 (same qwen3_5 architecture, same tensor names): every text-decoder
Linear gets 128x128 E4M3 blocks; embeddings, lm_head, norms, conv1d, in_proj_a/b and the
whole vision tower stay BF16. mtp.* is dropped, like the 27B finetune ported in qwen36_fp8.
"""
import re

REPO = "Qwen/Qwen3.5-9B"
REV = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
BLOCK = 128

_FP8 = re.compile(
    r"^model\.language_model\.layers\.\d+\."
    r"(linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate_proj|up_proj|down_proj)|self_attn\.(q_proj|k_proj|v_proj|o_proj))"
    r"\.weight$"
)


def is_fp8(name: str) -> bool:
    return bool(_FP8.match(name))


def dropped(name: str) -> bool:
    return name.startswith("mtp.")


def modules_to_not_convert(weight_names):
    """Mirror the official list: every BF16 module of the checkpoint, with and without the `model.` prefix for vision."""
    out = []
    for n in sorted(weight_names):
        if dropped(n) or is_fp8(n) or not n.endswith((".weight", ".A_log", ".dt_bias")):
            continue
        mod = n.rsplit(".", 1)[0] if n.endswith(".weight") else n
        if mod == "model.language_model.embed_tokens":
            mod = "model.embed_tokens"
        out.append(mod)
        if mod.startswith("model.visual."):
            out.append(mod[len("model."):].replace(".attn.qkv", ".attn.qkv_proj"))
    out += ["model.visual", "visual"]
    return sorted(set(out))
