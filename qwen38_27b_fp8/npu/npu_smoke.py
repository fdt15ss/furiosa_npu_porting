"""Load the FP8 model with the single-card FXB and compare NPU output with the CPU reference.

Usage: python npu_smoke.py <model_dir> <fxb_path> [cpu_smoke.log]
CPU reference: the greedy TEXT printed by cpu_smoke.py for the same prompt (default: ../bench_logs/06_cpu_smoke.log).
"""
import os
import re
import sys
import time

from furiosa_llm import SamplingParams

from npu_common import make_llm

PROMPT = "Write a Python function that reverses a string. Answer with only the code."


def cpu_text(path):
    log = open(path, encoding="utf-8").read()
    m = re.search(r"TEXT: (.*?)\nSMOKEDONE", log, re.S)
    return m[1].split("<|im_end|>")[0].strip() if m else None


def main():
    model_dir, fxb = sys.argv[1:3]
    ref = cpu_text(sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(__file__), "..", "bench_logs", "06_cpu_smoke.log"))
    start = time.time()
    # Without max_io_memory_mb the engine estimates I/O memory with no linear buckets and panics
    # on this hybrid model. Decode-batching profiling is off for the same reason.
    llm = make_llm(model_dir, fxb)
    print(f"loaded in {time.time() - start:.0f}s", flush=True)
    try:
        start = time.time()
        out = llm.chat(
            [{"role": "user", "content": PROMPT}],
            SamplingParams(temperature=0, max_tokens=48),
            chat_template_kwargs={"enable_thinking": False},
        )
        text = out[0].outputs[0].text
        print(f"generated in {time.time() - start:.0f}s", flush=True)
        print("TEXT:", repr(text), flush=True)
        print("CPU:", repr(ref), flush=True)
        print("TOKENS:", list(out[0].outputs[0].token_ids), flush=True)
        print("MATCHES_CPU:", text.strip() == ref, flush=True)
    finally:
        llm.shutdown()


if __name__ == "__main__":
    main()
