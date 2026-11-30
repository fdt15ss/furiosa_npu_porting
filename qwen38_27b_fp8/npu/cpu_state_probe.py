"""CPU probe: how the first decode tokens change when the GDN state handed from prefill to decode is altered.

Usage: cpu_state_probe.py <fp8_model> [steps]
Modes, applied to every linear-attention layer right after prefill:
  none        reference
  ssm_bf16    recurrent (SSM) state rounded to bf16 (what the bf16 in-loop snapshot of fxb_single_card.py does)
  conv_zero   conv state zeroed (what the 2026.4 gated_delta_prefill hands over for a right-padded prompt)
On 2026-11-29, conv_zero reproduced the pre-fix NPU tokens of korean ('대한는 서울입니다.') and long_500 exactly;
ssm_bf16 changed no token.
"""
import json, os, sys

import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer, Qwen3_5ForCausalLM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_prompts import PROMPTS

d = sys.argv[1]
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 6
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '14')))
cfg = AutoConfig.from_pretrained(d).text_config
tok = AutoTokenizer.from_pretrained(d)
with torch.device("meta"):
    m = Qwen3_5ForCausalLM(cfg)
m.model.rotary_emb = type(m.model.rotary_emb)(cfg)
idx = json.load(open(d + "/model.safetensors.index.json"))["weight_map"]
key = lambda n: "model.language_model." + n[6:] if n.startswith("model.") else n
by = {}
for n, _ in m.named_parameters():
    by.setdefault(idx[key(n)], []).append(n)
for sh, ns in by.items():
    with safe_open(os.path.join(d, sh), "pt") as f:
        for n in ns:
            k = key(n); t = f.get_tensor(k)
            if t.dtype == torch.float8_e4m3fn:
                s = f.get_tensor(k[:-6] + "weight_scale_inv").float()
                t = t.float() * s.repeat_interleave(128, 0).repeat_interleave(128, 1)
            p, _, l = n.rpartition(".")
            setattr(m.get_submodule(p), l, torch.nn.Parameter(t.to(torch.bfloat16), requires_grad=False))
m.eval()


def alter(cache, mode):
    for layer in cache.layers:
        for attr, want in (("recurrent_states", "ssm_bf16"), ("conv_states", "conv_zero")):
            states = getattr(layer, attr, None)
            if mode != want or not isinstance(states, dict):
                continue
            for v in states.values():
                if v is None:
                    continue
                if mode == "ssm_bf16":
                    v.copy_(v.to(torch.bfloat16).to(v.dtype))
                else:
                    v.zero_()


with torch.no_grad():
    for name, prompt in PROMPTS.items():
        ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                      return_tensors="pt", return_dict=True, enable_thinking=False)["input_ids"]
        for mode in ("none", "ssm_bf16", "conv_zero"):
            o = m(input_ids=ids, use_cache=True)
            cache = o.past_key_values
            alter(cache, mode)
            toks = [int(o.logits[0, -1].argmax())]
            for _ in range(steps):
                o = m(input_ids=torch.tensor([[toks[-1]]]), past_key_values=cache, use_cache=True)
                toks.append(int(o.logits[0, -1].argmax()))
            print(f"{name:9s} {mode:9s} {toks} {tok.decode(toks)!r}", flush=True)
