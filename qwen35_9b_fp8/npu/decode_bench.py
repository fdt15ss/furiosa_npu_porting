"""Decode throughput at batch 1: time to first token and steady tokens/s for long generations.

usage: decode_bench.py <model> <fxb> <out.json> [prompt_lengths] [new_tokens] [reps]
Each run uses a fresh random tag so prefix caching never hits. ignore_eos keeps every run at new_tokens.
decode tok/s = (new_tokens - 1) / (total - ttft), where ttft is measured separately with max_tokens=1.
"""
import json, random, sys, time

from transformers import AutoTokenizer
from furiosa_llm import SamplingParams

from npu_common import make_llm

model, fxb, out = sys.argv[1:4]
lengths = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "128,512,1024").split(",")]
new = int(sys.argv[5]) if len(sys.argv) > 5 else 256
reps = int(sys.argv[6]) if len(sys.argv) > 6 else 3
tok = AutoTokenizer.from_pretrained(model)
rng = random.Random(1)
words = "river stone light paper green window quiet number market train garden yellow north metal cloud bridge".split()
filler_ids = tok(" ".join(rng.choice(words) for _ in range(4000)), add_special_tokens=False)["input_ids"]


def prompt(n, tag):
    head = tok(f"Run {tag}. ", add_special_tokens=False)["input_ids"]
    return tok.decode(head + filler_ids[: n - len(head)])


llm = make_llm(model, fxb)
one = SamplingParams(temperature=0, max_tokens=1)
full = SamplingParams(temperature=0, max_tokens=new, ignore_eos=True)
res = {}
try:
    llm.generate(prompt(64, "warmup"), full)
    for n in lengths:
        rows = []
        for r in range(reps):
            tag = f"{n}-{r}-{rng.randrange(10**9)}"
            t = time.time(); llm.generate(prompt(n, tag + "a"), one); ttft = time.time() - t
            t = time.time(); o = llm.generate(prompt(n, tag + "b"), full); total = time.time() - t
            o = o[0] if isinstance(o, list) else o
            ntok = len(o.outputs[0].token_ids)
            rows.append({"ttft_ms": ttft * 1000, "total_s": total, "tokens": ntok, "decode_tok_s": (ntok - 1) / max(total - ttft, 1e-9)})
        rows.sort(key=lambda x: x["decode_tok_s"])
        med = rows[len(rows) // 2]
        res[n] = {"prompt_tokens": n, "new_tokens": med["tokens"], "ttft_ms": med["ttft_ms"], "total_s": med["total_s"],
                  "decode_tok_s": med["decode_tok_s"], "e2e_tok_s": med["tokens"] / med["total_s"], "runs": rows}
        print(f"RESULT prompt {n} new {med['tokens']} ttft {med['ttft_ms']:.1f} ms total {med['total_s']:.2f} s "
              f"decode {med['decode_tok_s']:.1f} tok/s", flush=True)
        json.dump(res, open(out, "w"), indent=1)
finally:
    llm.shutdown()
