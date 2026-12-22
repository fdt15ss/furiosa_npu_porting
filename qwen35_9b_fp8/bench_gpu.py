"""Qwen3.5-9B on the local GPU (llama.cpp GGUF), for comparison with one RNGD card (FP8).

Uses the GGUF that `ollama pull qwen3.5:<tag>` downloads, run by the llama-server that ships with Ollama:
9b is 4-bit (Q4_K_M, fits 8 GB), 9b-q8_0 is 8-bit (needs 12 GB). The prompt lengths,
repetitions and formulas are those of npu/prefill_bench.py and npu/decode_bench.py: batch 1, no prefix
cache, ignore_eos, decode tok/s = (new - 1) / (total - ttft), ttft timed separately with one new token.
The NPU numbers are read from bench_logs/.

usage (conda env yolo26-local):
  python -u bench_gpu.py           # benchmark, about 5 minutes
  python -u bench_gpu.py --smoke   # one short run of everything, writes no results
  python -u bench_gpu.py --tag 9b-q8_0 --cpu-min-fps 0 --out RESULTS_LOCAL_GPU_Q8.md   # 8-bit

Uses the CPU throttling guard of yolo26/bench_trt.py. --cpu-min-fps 0 turns it off; then only the
standard library is needed.
Results: bench_logs_local/<host>/<stamp>-llm.json and the --out file.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import http.client
import json
import os
import pathlib
import platform
import random
import re
import socket
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "npu"), str(ROOT.parent / "yolo26")]

from eval_prompts import MAX_TOKENS, PROMPTS  # noqa: E402

OLLAMA_LIB = pathlib.Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/Ollama/lib/ollama"
OLLAMA_MODELS = pathlib.Path(os.environ.get("OLLAMA_MODELS") or pathlib.Path.home() / ".ollama/models")
PREFILL = [120, 250, 380, 500, 1000, 1500, 1900]
DECODE = [128, 512, 1024]
CTX = 2560
WORDS = "river stone light paper green window quiet number market train garden yellow north metal cloud bridge".split()


QUANTS = {"9b": "Q4_K_M", "9b-q8_0": "Q8_0"}


def find_gguf(tag: str) -> pathlib.Path:
    manifest = json.loads((OLLAMA_MODELS / "manifests/registry.ollama.ai/library/qwen3.5" / tag).read_text())
    digest = next(x["digest"] for x in manifest["layers"] if x["mediaType"].endswith("image.model"))
    return OLLAMA_MODELS / "blobs" / digest.replace(":", "-")


def gpu_used_mib() -> int:
    cmd = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    return int(subprocess.check_output(cmd, text=True).split()[0])


def gpu_name() -> str:
    return subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).splitlines()[0].strip()


class NoGuard:
    """Used with --cpu-min-fps 0: runs once, without the CPU check (and without torch)."""

    def run(self, label: str, fn):
        result, steady = fn()
        return result, {"steady": round(steady, 2)}


class Server:
    def __init__(self, port: int):
        self.conn = http.client.HTTPConnection("127.0.0.1", port, timeout=300)

    def post(self, path: str, body: dict) -> dict:
        self.conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        r = self.conn.getresponse()
        data = json.loads(r.read())
        if r.status != 200:
            raise RuntimeError(f"{path}: {data}")
        return data

    def tokenize(self, text: str) -> list[int]:
        return self.post("/tokenize", {"content": text})["tokens"]

    def generate(self, ids: list[int], new: int, ignore_eos: bool = True) -> tuple[float, dict]:
        t = time.perf_counter()
        out = self.post("/completion", {"prompt": ids, "n_predict": new, "ignore_eos": ignore_eos,
                                        "temperature": 0, "cache_prompt": False, "return_tokens": True})
        seconds = time.perf_counter() - t
        if out["timings"]["prompt_n"] != len(ids) or (ignore_eos and out["timings"]["predicted_n"] != new):
            raise RuntimeError(f"unexpected token counts: {out['timings']}")
        return seconds, out


@contextlib.contextmanager
def serve(args, gguf: pathlib.Path, ubatch: int):
    """Starts llama-server and yields (server, info); stops only the process started here."""
    exe = args.server
    cuda = exe.parent / "cuda_v13"
    env = dict(os.environ)
    if cuda.is_dir():  # Ollama's layout: the CUDA backend is in its own folder
        env["PATH"] = f"{cuda};{exe.parent};{env['PATH']}"
        env["GGML_BACKEND_PATH"] = str(cuda / "ggml-cuda.dll")
    cmd = [str(exe), "-m", str(gguf), "-ngl", "99", "-fit", "off", "-c", str(CTX), "-b", str(ubatch), "-ub", str(ubatch),
           "-np", "1", "-lv", "4", "--host", "127.0.0.1", "--port", str(args.port)]
    before = gpu_used_mib()
    with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=exe.parent)
        try:
            start = time.time()
            while True:
                if proc.poll() is not None or time.time() - start > 180:
                    log.seek(0)
                    raise RuntimeError("llama-server did not start:\n" + log.read()[-2000:])
                try:
                    c = http.client.HTTPConnection("127.0.0.1", args.port, timeout=2)
                    c.request("GET", "/health")
                    if c.getresponse().status == 200:
                        break
                except OSError:
                    pass
                time.sleep(0.3)
            log.seek(0)
            m = re.search(r"offloaded (\d+)/(\d+) layers", log.read())
            log.seek(0, 2)
            if not m or m[1] != m[2]:
                raise RuntimeError(f"not every layer is on the GPU ({m and m[0]}); the result would not be a GPU number")
            yield Server(args.port), {"layers": f"{m[1]}/{m[2]}", "gpu_mib_before": before, "gpu_mib": gpu_used_mib(), "load_s": round(time.time() - start, 1)}
        finally:
            proc.terminate()
            proc.wait(30)


def prompt_maker(s: Server):
    rng = random.Random(1)
    filler = s.tokenize(" ".join(rng.choice(WORDS) for _ in range(4000)))

    def prompt(n: int) -> list[int]:
        head = s.tokenize(f"Run {n}-{rng.randrange(10**9)}. ")
        return head + filler[: n - len(head)]

    return prompt


def median(values):
    return sorted(values)[len(values) // 2]


def prefill(s, prompt, n: int, reps: int):
    # n - 1: npu/prefill_bench.py really sent 119, 249, ... tokens
    ms = [s.generate(prompt(n - 1), 1)[0] * 1000 for _ in range(reps + 1)][1:]
    return {"prompt_tokens": n - 1, "median_ms": median(ms), "min_ms": min(ms), "all_ms": ms}, min(ms) / median(ms)


def decode(s, prompt, n: int, new: int, reps: int):
    s.generate(prompt(64), new)
    runs = []
    for _ in range(reps):
        ttft, _ = s.generate(prompt(n), 1)
        total, _ = s.generate(prompt(n), new)
        runs.append({"ttft_ms": ttft * 1000, "total_s": total, "tokens": new, "decode_tok_s": (new - 1) / (total - ttft)})
    runs.sort(key=lambda r: r["decode_tok_s"])
    med = runs[len(runs) // 2]
    return {"prompt_tokens": n, "new_tokens": new, **med, "e2e_tok_s": new / med["total_s"], "runs": runs}, runs[0]["decode_tok_s"] / runs[-1]["decode_tok_s"]


def answers(s) -> dict:
    """Greedy answers to the NPU evaluation prompts: a sanity check of the model, not an accuracy score."""
    npu = json.loads((ROOT / "bench_logs/eval_npu.json").read_text(encoding="utf-8"))
    res = {}
    for name, text in PROMPTS.items():
        p = s.post("/apply-template", {"messages": [{"role": "user", "content": text}], "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
        ids = s.post("/tokenize", {"content": p, "parse_special": True})["tokens"]
        _, out = s.generate(ids, MAX_TOKENS, ignore_eos=False)
        a, b = out["tokens"], npu[name]["tokens"]
        same = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        res[name] = {"prompt_tokens": len(ids), "same_prefix": same, "npu_tokens": len(b), "gpu": out["content"], "npu": npu[name]["text"]}
        print(f"answer {name}: prompt {len(ids)}, same first {same} of {len(b)} NPU tokens: {out['content'][:70]!r}", flush=True)
    return res


def mark(guard: dict) -> str:
    return "" if guard.get("ok", True) else " ⚠"


def render(info: dict, res: dict, path: pathlib.Path) -> None:
    npu_p = json.loads((ROOT / "bench_logs/prefill_bench.json").read_text())
    npu_d = json.loads((ROOT / "bench_logs/decode_bench.json").read_text())
    guards = [r["guard"] for v in res["ubatch"].values() for part in ("prefill", "decode") for r in v[part].values()]
    subs = list(res["ubatch"])
    if info["quant"] == "Q8_0":
        precision = ("**둘 다 8비트이지만 형식은 다릅니다.** NPU는 FP8(11.9 GB), GPU는 정수 기반 Q8_0"
                     f"({info['gguf_bytes'] / 1e9:.1f} GB)입니다. 가중치 크기가 비슷해 4비트 비교보다 조건이 가깝습니다.")
    else:
        precision = (f"**정밀도가 다릅니다.** NPU는 FP8(11.9 GB), GPU는 4비트({info['quant']})입니다. FP8 모델은 8 GB GPU에 들어가지 않습니다. "
                     "디코드는 토큰마다 가중치를 모두 읽으므로 4비트인 GPU가 더 유리한 조건입니다.")
    if info["cpu_guard"]:
        check = (f"측정마다 앞뒤로 CPU 속도를 확인하고 느려졌거나 흔들리면 다시 측정합니다. 전체 {len(guards)}개 중 재측정 {sum(g.get('attempts', 1) > 1 for g in guards)}개, "
                 f"끝까지 기준 미달 {sum(not g.get('ok', True) for g in guards)}개(⚠ 표시, 신뢰하지 말 것).")
    else:
        check = f"CPU 속도 확인은 쓰지 않았습니다. 전체 {len(guards)}개 항목의 반복 측정 최저/최고 비율은 가장 나쁜 항목이 {min(g['steady'] for g in guards):.2f}입니다(1에 가까울수록 안정)."
    lines = [
        "# Qwen3.5-9B 로컬 GPU 측정 (RNGD 비교용)", "",
        f"측정일: {info['date']}. GPU `{info['gpu']}`, llama.cpp (`{info['llama']}`, Ollama에 포함된 `llama-server`), "
        f"모델 `{info['model']}` GGUF {info['quant']}, 전체 {info['layers']}개 층 GPU, GPU 메모리 {info['gpu_mib']} MiB.", "",
        precision, "",
        "프롬프트 길이·반복·계산식은 `npu/prefill_bench.py`, `npu/decode_bench.py`와 같습니다(배치 1, 캐시 미사용, `ignore_eos`). "
        "GPU 시간에는 localhost HTTP 왕복이 포함됩니다. NPU 수치는 [RESULTS.md](RESULTS.md)의 2026-11-29 측정값입니다.", "",
        check, "",
        "## 디코드 처리량", "",
        "| 프롬프트 토큰 | ubatch | GPU TTFT (ms) | GPU 디코드 tok/s | GPU 전체 tok/s | NPU 디코드 tok/s | NPU/GPU 디코드 | NPU/GPU 전체 |", "|---|---|---|---|---|---|---|---|"]
    for n in res["ubatch"][subs[0]]["decode"]:
        for u in subs:
            g, x = res["ubatch"][u]["decode"][n], npu_d[n]
            lines.append(f"| {n} | {u} | {g['ttft_ms']:.1f} | {g['decode_tok_s']:.1f}{mark(g['guard'])} | {g['e2e_tok_s']:.1f} | {x['decode_tok_s']:.1f} | "
                         f"{x['decode_tok_s'] / g['decode_tok_s']:.2f}배 | {x['e2e_tok_s'] / g['e2e_tok_s']:.2f}배 |")
    lines += ["", "## 프리필 지연 (중앙값)", "", "| 토큰 | " + " | ".join(f"GPU ubatch {u} (ms)" for u in subs) + " | NPU (ms) | NPU가 빠른 정도 (GPU 최선 대비) |", "|---" * (len(subs) + 3) + "|"]
    for n in res["ubatch"][subs[0]]["prefill"]:
        g = [res["ubatch"][u]["prefill"][n] for u in subs]
        x = npu_p[n]
        lines.append(f"| {x['prompt_tokens']} | " + " | ".join(f"{r['median_ms']:.1f}{mark(r['guard'])}" for r in g) + f" | {x['median_ms']:.1f} | {min(r['median_ms'] for r in g) / x['median_ms']:.2f}배 |")
    lines += ["", "## 답변 확인 (NPU 평가 프롬프트, greedy)", "",
              "모델이 정상 동작하는지만 봅니다. 양자화가 달라 토큰이 갈라질 수 있고, 정확도 비교는 아닙니다.", "",
              "| 프롬프트 | 입력 토큰 | NPU와 같은 앞부분 | GPU 답변 앞부분 |", "|---|---|---|---|"]
    for name, a in res["answers"].items():
        text = a["gpu"][:80].replace("\n", " ").replace("|", "\\|")
        lines.append(f"| `{name}` | {a['prompt_tokens']} | {a['same_prefix']} / {a['npu_tokens']} | {text} |")
    lines += ["", f"재실행: `python -u bench_gpu.py{info['args']}`", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", type=pathlib.Path, default=OLLAMA_LIB / "llama-server.exe")
    ap.add_argument("--gguf", type=pathlib.Path, help="default: qwen3.5:<tag> from the Ollama model folder")
    ap.add_argument("--tag", choices=QUANTS, default="9b", help="9b is 4-bit, 9b-q8_0 is 8-bit")
    ap.add_argument("--out", default="RESULTS_LOCAL_GPU.md", help="result file in this folder; overwritten")
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--ubatch", default="512,2048", help="llama.cpp physical batch sizes to try (prefill speed)")
    ap.add_argument("--cpu-min-fps", type=float, default=20.0)
    ap.add_argument("--max-wait", type=float, default=900)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    lengths, dec_lengths, new, reps_p, reps_d = (PREFILL, DECODE, 256, 5, 3) if not args.smoke else (PREFILL[:1], DECODE[:1], 16, 1, 1)
    gguf = args.gguf or find_gguf(args.tag)

    info = {"host": socket.gethostname(), "os": platform.platform(), "cpu": platform.processor(), "gpu": gpu_name()}
    info["date"] = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    version = subprocess.run([str(args.server), "--version"], capture_output=True, text=True)
    info["llama"] = next(x for x in (version.stdout + version.stderr).splitlines() if x.startswith("version")).removeprefix("version: ")
    info["gguf"] = gguf.name
    info["model"], info["quant"] = f"qwen3.5:{args.tag}", QUANTS[args.tag]
    info["gguf_bytes"] = gguf.stat().st_size
    info["args"] = "".join(f" {a}" for a in sys.argv[1:])
    info["cpu_guard"] = args.cpu_min_fps > 0
    if info["cpu_guard"]:
        import bench_trt as bt  # needs torch, opencv and ultralytics

        guard = bt.Guard(bt.cpu_probe(), args.cpu_min_fps, args.max_wait)
    else:
        guard = NoGuard()

    res = {"ubatch": {}}
    for u in args.ubatch.split(","):
        part = res["ubatch"][u] = {"prefill": {}, "decode": {}}
        with serve(args, gguf, int(u)) as (s, state):
            info.update(state)
            print(f"ubatch {u}: {state}", flush=True)
            prompt = prompt_maker(s)
            s.generate(prompt(64), new)
            if "answers" not in res:
                res["answers"] = answers(s)
            for n in lengths:
                r, g = guard.run(f"prefill {n}", lambda: prefill(s, prompt, n, reps_p))
                part["prefill"][str(n)] = {**r, "guard": g}
                print(f"prefill {n}: median {r['median_ms']:.1f} ms, min {r['min_ms']:.1f} {g}", flush=True)
            for n in dec_lengths:
                r, g = guard.run(f"decode {n}", lambda: decode(s, prompt, n, new, reps_d))
                part["decode"][str(n)] = {**r, "guard": g}
                print(f"decode {n}: ttft {r['ttft_ms']:.1f} ms, {r['decode_tok_s']:.1f} tok/s {g}", flush=True)
    if args.smoke:
        render(info, res, pathlib.Path(tempfile.gettempdir()) / "bench_gpu_smoke.md")
        print("smoke done: all ok", flush=True)
        return
    out = ROOT / "bench_logs_local" / info["host"]
    out.mkdir(parents=True, exist_ok=True)
    file = out / f"{dt.datetime.now():%Y%m%d-%H%M%S}-llm.json"
    file.write_text(json.dumps({"info": info, **res}, indent=1, ensure_ascii=False), encoding="utf-8")
    render(info, res, ROOT / args.out)
    print(f"wrote {file} and {args.out}", flush=True)


if __name__ == "__main__":
    main()
