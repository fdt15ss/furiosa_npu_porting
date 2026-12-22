"""TensorRT (fp16 / fp32) on the local GPU, for comparison with RNGD and PyTorch eager.

The engines are built from the same raw-output graphs that run on the NPU
(bench_local.build_yolo: boxes / scores / kpts / mask_coefficient / proto,
not ultralytics' end2end export), and post-processing is the same CPU code as
bench_local.py, so raw / full mean the same thing in all three result files.

usage:
  python -u bench_trt.py               # export ONNX, build engines (cached), check accuracy, benchmark
  python -u bench_trt.py --check-only  # build and accuracy check, no benchmark
  python -u bench_trt.py --smoke       # short run of every mode, writes no results
  python -u bench_trt.py --models yolo26n --precisions fp16

CPU throttling guard: a 1 s YOLO26n CPU run (the probe) before and after every raw / full
measurement. If the probe is below --cpu-min-fps, or the speed swings inside a measurement,
the script waits until the CPU recovers and repeats only that measurement. If the CPU does
not recover within --max-wait seconds it stops and keeps what was measured so far.
The default limit fits an i7-13620H (about 27 FPS normally, 5 when throttled); set it to
about 75 % of the normal value on another machine, or 0 to turn the guard off.

ONNX and engine files go to trt_engines/ (ignored by git). Engines accept batch 1..16.
Results: bench_logs_local/<host>/<stamp>-trt.json and RESULTS_LOCAL_TRT.md.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import multiprocessing as mp
import pathlib
import time

import cv2
import torch
from torch import nn
from torch.utils._pytree import tree_leaves

import bench_local as bl

ROOT = pathlib.Path(__file__).resolve().parent
ENGINES = ROOT / "trt_engines"
MODELS = bl.MODELS
PRECISIONS = ["fp16", "fp32"]
BATCHES = [1, 2, 4, 8, 16]
STREAMS = [1, 2, 4, 8]
MAX_BATCH = 16
WINDOWS = 5  # a measurement is split into this many windows to spot throttling inside it
MIN_STEADY = 0.7  # slowest / fastest window; below this the measurement is repeated
OPT_BATCH = 8


# ---------- models with a flat tuple of outputs, for ONNX ----------

class FlatYolo(nn.Module):
    def __init__(self, model, keys):
        super().__init__()
        self.model, self.keys = model, keys

    def forward(self, x):
        head = self.model.model[-1]
        if type(head).__name__ != "Pose26":
            head.training = True  # raw outputs; torch.onnx.export puts the model in eval mode even with PRESERVE
        out = self.model(x)
        return tuple(t for k in self.keys for t in tree_leaves(out[k]))


class FlatDfine(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(pixel_values=x)
        return out.logits, out.pred_boxes


def load_source(name: str):
    """Returns (flat module, example input, output names, rebuild(list of tensors) -> post-processing input, post)."""
    if name == "dfine-nano":
        from transformers import DFineForObjectDetection

        model = DFineForObjectDetection.from_pretrained(bl.DFINE, attn_implementation="eager").eval()
        im = cv2.resize(cv2.imread(bl.image_path()), (640, 640))
        x = torch.from_numpy(im[..., ::-1].copy()).permute(2, 0, 1)[None].float() / 255

        def post(outs):
            logits, boxes = outs
            for i in range(logits.shape[0]):
                scores, _ = logits[i].sigmoid().max(-1)
                keep = scores >= 0.4
                b = boxes[i][keep]
                torch.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
            return [int(((logits[i].sigmoid().max(-1).values) >= 0.4).sum()) for i in range(logits.shape[0])]

        return FlatDfine(model).eval(), x, ["logits", "pred_boxes"], post

    model, head, kind, x = bl.build_yolo(name)
    with torch.inference_mode():
        out = model(x)
    keys = list(out.keys())
    spec = [(k, len(tree_leaves(out[k]))) for k in keys]
    names = [k if n == 1 else f"{k}.{i}" for k, n in spec for i in range(n)]
    cpu_head = copy.deepcopy(head)

    def post(outs):
        d, i = {}, 0
        for k, n in spec:
            d[k] = outs[i] if n == 1 else list(outs[i:i + n])
            i += n
        dets = bl.yolo_post(cpu_head, kind, d)
        return [len(det) for det in dets]

    return FlatYolo(model, keys).eval(), x, names, post


# ---------- ONNX export and engine build ----------

class HalfIO(nn.Module):
    """fp16 weights and math with fp32 input and outputs, so fp16 and fp32 engines are used the same way.

    TensorRT 11 builds strongly typed networks (no FP16 builder flag), so the
    precision has to be in the ONNX graph itself.
    """

    def __init__(self, inner):
        super().__init__()
        self.inner = inner.half()

    def forward(self, x):
        return tuple(o.float() for o in self.inner(x.half()))


def export_onnx(name: str, precision: str = "fp32") -> pathlib.Path:
    path = ENGINES / (f"{name}.onnx" if precision == "fp32" else f"{name}-{precision}.onnx")
    if path.exists():
        return path
    ENGINES.mkdir(exist_ok=True)
    module, x, names, _ = load_source(name)
    if precision == "fp16":
        module, x = HalfIO(module).cuda(), x.cuda()
    axes = {"images": {0: "batch"}, **{n: {0: "batch"} for n in names}}
    t = time.time()
    with torch.no_grad():
        # PRESERVE keeps the YOLO head in training mode (raw outputs); EVAL would switch it back
        torch.onnx.export(module, (x,), str(path), input_names=["images"], output_names=names,
                          dynamic_axes=axes, opset_version=17, dynamo=False,
                          training=torch.onnx.TrainingMode.PRESERVE)
    print(f"onnx {name}: {time.time() - t:.1f}s -> {path.name}", flush=True)
    return path


def build_engine(name: str, precision: str) -> pathlib.Path:
    import tensorrt as trt

    path = ENGINES / f"{name}-{precision}.engine"
    if path.exists():
        return path
    onnx_path = export_onnx(name, precision)
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path.read_bytes()):
        errs = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"ONNX parse failed: {errs}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    profile = builder.create_optimization_profile()
    profile.set_shape("images", (1, 3, 640, 640), (OPT_BATCH, 3, 640, 640), (MAX_BATCH, 3, 640, 640))
    config.add_optimization_profile(profile)
    t = time.time()
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise RuntimeError("engine build failed")
    path.write_bytes(bytes(blob))
    print(f"engine {name} {precision}: {time.time() - t:.1f}s -> {path.name}", flush=True)
    return path


# ---------- running an engine on torch CUDA tensors ----------

class TrtRunner:
    def __init__(self, engine_path: pathlib.Path, batch: int):
        import tensorrt as trt

        self.runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.engine = self.runtime.deserialize_cuda_engine(engine_path.read_bytes())
        self.ctx = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.outputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        self.ctx.set_input_shape("images", (batch, 3, 640, 640))
        dtypes = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16, trt.DataType.INT32: torch.int32, trt.DataType.INT64: torch.int64}
        self.out = {}
        for n in self.outputs:
            t = torch.empty(tuple(self.ctx.get_tensor_shape(n)), dtype=dtypes[self.engine.get_tensor_dtype(n)], device="cuda")
            self.out[n] = t
            self.ctx.set_tensor_address(n, t.data_ptr())

    def __call__(self, x: torch.Tensor) -> list[torch.Tensor]:
        self.ctx.set_tensor_address("images", x.data_ptr())
        self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        return [self.out[n] for n in self.outputs]


def make_step(name: str, precision: str, batch: int, names: list[str], post, x: torch.Tensor):
    run = TrtRunner(ENGINES / f"{name}-{precision}.engine", batch)
    order = [run.outputs.index(n) for n in names]
    xd = x.repeat(batch, 1, 1, 1).contiguous().cuda()

    def step(full: bool):
        outs = run(xd)
        cpu = [outs[i].float().cpu() for i in order]  # copy to the CPU on the same stream, so it waits for the engine
        if full:
            post(cpu)
        return cpu

    return step


# ---------- accuracy check against PyTorch fp32 on CUDA ----------

def check(name: str, precision: str) -> dict:
    module, x, names, post = load_source(name)
    with torch.inference_mode():
        ref = [t.float().cpu() for t in module.cuda()(x.cuda())]
    module.cpu()
    trt_out = make_step(name, precision, 1, names, post, x)(False)
    det_ref, det_trt = post(ref), post(trt_out)
    if name == "dfine-nano":
        # tiny differences reorder the selected queries, so compare the top-50 scores, sorted
        top = lambda o: o[0].sigmoid().max(-1).values.flatten().sort(descending=True).values[:50]
        ref, trt_cmp = [top(ref)], [top(trt_out)]
    else:
        trt_cmp = trt_out
    cos = [float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0)) for a, b in zip(ref, trt_cmp)]
    res = {"min_cos": round(min(cos), 5), "det_torch": det_ref[0], "det_trt": det_trt[0]}
    print(f"check {name:13} {precision}: min_cos={res['min_cos']} detections torch={res['det_torch']} trt={res['det_trt']}", flush=True)
    return res


# ---------- benchmark ----------

class CpuNotRecovered(RuntimeError):
    pass


def cpu_probe(seconds: float = 1.0):
    """Returns a function that measures YOLO26n CPU inference FPS for about `seconds`."""
    step = bl.runner("yolo26n", torch.device("cpu"), False)

    def probe() -> float:
        with torch.inference_mode():
            return bl.measure(step, False, seconds, 3, lambda: None)[0]

    return probe


class Guard:
    """Repeats a measurement that ran while the CPU was throttled."""

    def __init__(self, probe, min_fps: float, max_wait: float = 900, interval: float = 20, attempts: int = 4, sleep=time.sleep):
        self.probe, self.min_fps, self.max_wait = probe, min_fps, max_wait
        self.interval, self.attempts, self.sleep = interval, attempts, sleep

    def wait(self) -> float:
        waited = 0.0
        while (fps := self.probe()) < self.min_fps:
            if waited >= self.max_wait:
                raise CpuNotRecovered(f"CPU probe still {fps:.1f} fps after {waited:.0f} s (need {self.min_fps:.1f})")
            if waited == 0:
                print(f"    CPU slow ({fps:.1f} fps), waiting for it to recover", flush=True)
            self.sleep(self.interval)
            waited += self.interval
        if waited:
            print(f"    CPU back to {fps:.1f} fps after {waited:.0f} s", flush=True)
        return fps

    def run(self, label: str, fn):
        """fn() -> (result, steadiness). Returns (result, info)."""
        if self.min_fps <= 0:
            return fn()[0], {}
        for attempt in range(1, self.attempts + 1):
            before = self.wait()
            result, steady = fn()
            after = self.probe()
            ok = after >= self.min_fps and steady >= MIN_STEADY
            info = {"cpu_before": round(before, 1), "cpu_after": round(after, 1), "steady": round(steady, 2), "attempts": attempt, "ok": ok}
            if ok:
                return result, info
            print(f"    {label}: attempt {attempt} rejected (CPU {before:.1f} -> {after:.1f} fps, steadiness {steady:.2f})", flush=True)
        return result, info  # still not clean: kept, but marked in the results


def timed_loop(step, full: bool, duration: float, batch: int = 1) -> tuple[float, float, float]:
    """FPS, p50 latency (ms) and steadiness = slowest / fastest of WINDOWS equal time windows."""
    lat, ends, start = [], [], time.perf_counter()
    while (t := time.perf_counter()) - start < duration:
        step(full)
        end = time.perf_counter()
        lat.append(end - t)
        ends.append(end - start)
    elapsed = time.perf_counter() - start
    return len(lat) * batch / elapsed, sorted(lat)[len(lat) // 2] * 1000, steadiness(lat, ends, duration)


def steadiness(lat: list[float], ends: list[float], duration: float) -> float:
    if duration < 5:  # too short to split (smoke runs)
        return 1.0
    windows = [[] for _ in range(WINDOWS)]
    for value, end in zip(lat, ends):
        windows[min(int(end / duration * WINDOWS), WINDOWS - 1)].append(value)
    means = [sum(w) / len(w) for w in windows if w]
    return min(means) / max(means)


def stream_worker(name, precision, full, duration, warmup, barrier, results):
    torch.set_num_threads(1)
    _, x, names, post = load_source(name)
    step = make_step(name, precision, 1, names, post, x)
    with torch.inference_mode():
        for _ in range(warmup):
            step(full)
        torch.cuda.synchronize()
        barrier.wait()
        fps, _, steady = timed_loop(step, full, duration)
    results.put((fps, steady))


def run_streams(name, precision, n, full, duration, warmup):
    ctx = mp.get_context("spawn")
    barrier, results = ctx.Barrier(n), ctx.Queue()
    procs = [ctx.Process(target=stream_worker, args=(name, precision, full, duration, warmup, barrier, results)) for _ in range(n)]
    for p in procs:
        p.start()
    got = [results.get(timeout=600) for _ in procs]
    for p in procs:
        p.join()
    per = [fps for fps, _ in got]
    return (sum(per), min(per), max(per)), min(steady for _, steady in got)


def bench(models, precisions, batches, streams, duration, warmup, guard: Guard) -> list[dict]:
    rows = []

    def one(row: dict, measure_mode) -> None:
        label = f"{row['model']:13} {row['precision']} {row['kind']}={row['n']:<3}"
        try:
            row["guard"] = {}
            for mode in ("raw", "full"):
                values, row["guard"][mode] = guard.run(f"{label} {mode}", lambda: measure_mode(mode))
                row.update({f"{mode}_{k}": v for k, v in values.items()})
                row[f"{mode}_gpu"] = bl.gpu_state()
            row["gpu"] = row["full_gpu"]
            extra = "p50_ms" if row["kind"] == "batch" else "per"
            print(f"{label} raw {row['raw_fps']:7.1f} fps ({row['raw_' + extra]}) | full {row['full_fps']:7.1f} fps ({row['full_' + extra]}) | "
                  f"{row['gpu']}{'' if clean(row) else ' | NOT CLEAN'}", flush=True)
        except CpuNotRecovered:
            raise
        except Exception as e:
            row["error"] = f"{type(e).__name__}: {e}"
            print(f"{label} FAILED {row['error'][:200]}", flush=True)
        rows.append(row)

    try:
        for name in models:
            _, x, names, post = load_source(name)
            for precision in precisions:
                for batch in batches:
                    step = None

                    def batch_mode(mode):
                        nonlocal step
                        with torch.inference_mode():
                            step = step or make_step(name, precision, batch, names, post, x)
                            for _ in range(warmup):
                                step(mode == "full")
                            torch.cuda.synchronize()
                            fps, p50, steady = timed_loop(step, mode == "full", duration, batch)
                        return {"fps": round(fps, 2), "p50_ms": round(p50, 3)}, steady

                    one({"model": name, "precision": precision, "kind": "batch", "n": batch}, batch_mode)
                    step = None
                    torch.cuda.empty_cache()
            for n in streams:  # parallel processes only for the fastest precision
                def stream_mode(mode):
                    (total, lo, hi), steady = run_streams(name, precisions[0], n, mode == "full", duration, warmup)
                    return {"fps": round(total, 2), "per": f"{lo:.1f}~{hi:.1f}"}, steady

                one({"model": name, "precision": precisions[0], "kind": "streams", "n": n}, stream_mode)
    except CpuNotRecovered as e:
        print(f"STOPPED: {e}", flush=True)
    return rows


def clean(row: dict) -> bool:
    return all(g.get("ok", True) for g in row.get("guard", {}).values())


def render(info: dict, checks: dict, rows: list[dict], path: pathlib.Path) -> None:
    lines = [
        "# 로컬 GPU TensorRT 측정 (RNGD 비교용)",
        "",
        f"측정일: {info['date']}. GPU `{info['gpu']}`, TensorRT {info.get('tensorrt')}, torch {info['torch']} (CUDA {info['cuda']}). "
        f"엔진 입력 배치 1~{MAX_BATCH} (최적화 기준 {OPT_BATCH}), 입출력은 fp32 텐서. `fp32` 엔진은 TensorRT 기본값이라 TF32 연산을 쓸 수 있음.",
        "",
        "NPU와 같은 원시 출력 그래프(ultralytics end2end 아님), 후처리는 `bench_local.py`와 같은 CPU 코드. "
        "FPS는 초당 이미지 수, `batch=N`은 한 프로세스가 N장씩, `streams=N`은 배치 1·CPU 1스레드 프로세스 N개.",
        "",
        "## PyTorch fp32 (CUDA) 대비 정확도 (배치 1, `bus.jpg`)",
        "",
        "| 모델 | 정밀도 | 출력 최소 코사인 | 검출 수 (PyTorch / TensorRT) |",
        "|---|---|---|---|",
    ]
    guarded = [g for r in rows for g in r.get("guard", {}).values() if g]
    if guarded:
        lines[4:4] = [f"측정마다 앞뒤로 CPU 속도(YOLO26n CPU 추론, 기준 {info['cpu_min_fps']:g} FPS 이상)를 확인하고, 느려졌거나 측정 중 속도가 흔들리면 회복을 기다려 그 항목만 다시 측정함. "
                      f"전체 {len(guarded)}회 중 재측정 {sum(g['attempts'] > 1 for g in guarded)}회, 끝까지 기준 미달 {sum(not g['ok'] for g in guarded)}회(⚠ 표시, 신뢰하지 말 것).", ""]
    if info.get("incomplete"):
        lines[2:2] = ["> **주의:** CPU 속도가 회복되지 않아 중간에 멈춘 결과. 표에 없는 구성은 측정하지 못함.", ""]
    for key, c in checks.items():
        name, precision = key.split("|")
        if "error" in c:
            lines.append(f"| {name} | {precision} | 실패: {c['error'][:80]} | |")
        else:
            lines.append(f"| {name} | {precision} | {c['min_cos']} | {c['det_torch']} / {c['det_trt']} |")
    lines += ["", "## FPS", "", "| 모델 | 정밀도 | 구성 | raw FPS | full FPS | 비고 | GPU 상태 |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        cfg = f"{r['kind']}={r['n']}"
        if "error" in r:
            lines.append(f"| {r['model']} | {r['precision']} | {cfg} | 실패 | | {r['error'][:80]} | |")
            continue
        note = f"{r['raw_p50_ms']:.2f} / {r['full_p50_ms']:.2f} ms per batch" if r["kind"] == "batch" else f"프로세스당 {r['raw_per']} / {r['full_per']}"
        raw, full = (f"{r[m + '_fps']:.1f}{'' if r.get('guard', {}).get(m, {}).get('ok', True) else ' ⚠'}" for m in ("raw", "full"))
        lines.append(f"| {r['model']} | {r['precision']} | {cfg} | {raw} | {full} | {note} | {r['gpu']} |")
    lines += ["", "재실행: `python -u bench_trt.py`. PyTorch eager는 [RESULTS_LOCAL_GPU.md](RESULTS_LOCAL_GPU.md), NPU는 [RESULTS.md](RESULTS.md).", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    import tensorrt as trt

    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--precisions", default=",".join(PRECISIONS))
    ap.add_argument("--duration", type=float, default=10.0)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--cpu-min-fps", type=float, default=20.0, help="CPU probe limit; 0 turns the throttling guard off")
    ap.add_argument("--max-wait", type=float, default=900, help="seconds to wait for the CPU to recover before stopping")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    models, precisions = args.models.split(","), args.precisions.split(",")
    batches, streams = BATCHES, STREAMS
    if args.smoke:
        args.duration, args.warmup, batches, streams = 0.3, 1, [1, 4], [2]

    info = bl.system_info()
    info["date"] = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    info["tensorrt"] = trt.__version__
    info["cpu_min_fps"] = args.cpu_min_fps
    print(json.dumps(info, ensure_ascii=False), flush=True)

    checks, ok_models = {}, []
    for name in models:
        good = True
        for precision in precisions:
            key = f"{name}|{precision}"
            try:
                build_engine(name, precision)
                checks[key] = check(name, precision)
            except Exception as e:
                checks[key] = {"error": f"{type(e).__name__}: {e}"}
                print(f"check {name:13} {precision}: FAILED {checks[key]['error'][:300]}", flush=True)
                good = False
        if good:
            ok_models.append(name)
    if args.check_only:
        return

    guard = Guard(cpu_probe() if args.cpu_min_fps > 0 else None, args.cpu_min_fps, args.max_wait)
    rows = bench(ok_models, precisions, batches, streams, args.duration, args.warmup, guard)
    expected = len(ok_models) * (len(precisions) * len(batches) + len(streams))
    info["incomplete"] = len(rows) < expected
    if args.smoke:
        print("smoke done:", "all ok" if not info["incomplete"] and all("error" not in r for r in rows) and len(ok_models) == len(models) else "some failed", flush=True)
        return
    if not rows:
        print("nothing measured, no files written", flush=True)
        return
    out = ROOT / "bench_logs_local" / info["host"]
    out.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    (out / f"{stamp}-trt.json").write_text(json.dumps({"info": info, "checks": checks, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    render(info, checks, rows, ROOT / "RESULTS_LOCAL_TRT.md")
    print(f"wrote {out / (stamp + '-trt.json')} and RESULTS_LOCAL_TRT.md", flush=True)


if __name__ == "__main__":
    main()
