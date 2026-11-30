"""Aggregate decode throughput with several requests in flight (for 1 card vs 2 cards).

usage: throughput_bench.py <model> <fxb> <out.json> [concurrency_list] [prompt_tokens] [new_tokens] [reps]
For each concurrency C, C prompts (fresh random tags, no prefix-cache hits) go to llm.generate at once with
ignore_eos, so every request makes new_tokens tokens. Reports wall time and total generated tokens / wall time
(median of reps). The FXB builds only the batch-1 GDN decode kernel (DEC_MAX=1), yet one card's throughput still
grows with C; greedy outputs for 4 prompts at once equal one-at-a-time on 1 card and TP2 (2026-11-30).
"""
import json, random, sys, time

from transformers import AutoTokenizer
from furiosa_llm import SamplingParams

from npu_common import make_llm

model, fxb, out = sys.argv[1:4]
concs = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "1,2,4,8").split(",")]
plen = int(sys.argv[5]) if len(sys.argv) > 5 else 128
new = int(sys.argv[6]) if len(sys.argv) > 6 else 256
reps = int(sys.argv[7]) if len(sys.argv) > 7 else 2
tok = AutoTokenizer.from_pretrained(model)
rng = random.Random(2)
words = "river stone light paper green window quiet number market train garden yellow north metal cloud bridge".split()
filler_ids = tok(" ".join(rng.choice(words) for _ in range(4000)), add_special_tokens=False)["input_ids"]


def prompt(tag):
    head = tok(f"Run {tag}. ", add_special_tokens=False)["input_ids"]
    return tok.decode(head + filler_ids[: plen - len(head)])


llm = make_llm(model, fxb)
sp = SamplingParams(temperature=0, max_tokens=new, ignore_eos=True)
res = {}
try:
    llm.generate([prompt(f"warmup{i}") for i in range(2)], sp)
    for c in concs:
        rows = []
        for r in range(reps):
            ps = [prompt(f"{c}-{r}-{i}-{rng.randrange(10**9)}") for i in range(c)]
            t = time.time(); outs = llm.generate(ps, sp); wall = time.time() - t
            outs = outs if isinstance(outs, list) else [outs]
            ntok = sum(len(o.outputs[0].token_ids) for o in outs)
            rows.append({"wall_s": wall, "tokens": ntok, "tok_s": ntok / wall})
        rows.sort(key=lambda x: x["tok_s"])
        med = rows[len(rows) // 2]
        res[c] = {"concurrency": c, "prompt_tokens": plen, "new_tokens": new, "wall_s": med["wall_s"],
                  "tokens": med["tokens"], "tok_s": med["tok_s"], "per_request_tok_s": med["tok_s"] / c, "runs": rows}
        print(f"RESULT concurrency {c} tokens {med['tokens']} wall {med['wall_s']:.2f} s total {med['tok_s']:.1f} tok/s", flush=True)
        json.dump(res, open(out, "w"), indent=1)
finally:
    llm.shutdown()
