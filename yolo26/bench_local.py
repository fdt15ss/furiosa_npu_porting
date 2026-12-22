"""CPU / CUDA baseline for the same models measured on RNGD, without furiosa-torch.

Runs on a laptop or workstation (Windows or Linux) so the NPU numbers in
RESULTS.md have a local reference. Measurement matches the NPU scripts:
  - same image (bus.jpg, ultralytics' bundled asset), 640x640, preprocessing excluded
  - raw:  inference + copying outputs to the CPU
  - full: raw + CPU post-processing (decode, NMS, masks / D-FINE thresholding)
  - each run repeats for DURATION seconds after warm-up

usage:
  python -u bench_local.py                       # all models, all available targets
  python -u bench_local.py --models yolo26n --targets cuda,cuda-fp16
  python -u bench_local.py --smoke               # a few iterations each, only to check it runs
  python -u bench_local.py --prefetch            # download D-FINE weights and exit
  python -u bench_local.py --gpu-scale           # CUDA fp32 with batch 1..32 and 1..8 parallel processes

targets: cpu (default threads), cpu-1t (1 thread), cuda (fp32), cuda-fp16
Logs go to bench_logs_local/<host>/ and RESULTS_LOCAL.md (RESULTS_LOCAL_GPU.md for
--gpu-scale), never to bench_logs/.

--gpu-scale answers "how close does the GPU get to 8 NPU cores": FPS counts images,
so batch 8 at 10 batches/s is 80 FPS. streams=N runs N processes with batch 1 and
1 CPU thread each, the same way the NPU scripts run one process per core.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import pathlib
import platform
import multiprocessing as mp
import socket
import subprocess
import time

import cv2
import torch
from torch.utils._pytree import tree_leaves

ROOT = pathlib.Path(__file__).resolve().parent
MODELS = ["yolo26n", "yolo26n-seg", "yolo11n-pose", "yolo26n-pose", "dfine-nano"]
TARGETS = ["cpu", "cpu-1t", "cuda", "cuda-fp16"]
BATCHES = [1, 2, 4, 8, 16, 32]
STREAMS = [1, 2, 4, 8]
DFINE = "ustc-community/dfine-nano-coco"
FEATS = [torch.zeros(1, 1, 640 // s, 640 // s) for s in (8, 16, 32)]  # only their sizes are used for anchors


def image_path() -> str:
    from ultralytics.utils import ASSETS

    return str(ASSETS / "bus.jpg")


# ---------- YOLO: same raw outputs as compile_model.py / fps_pose.py ----------

def build_yolo(name: str):
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox

    model = YOLO(str(ROOT / f"{name}.pt")).model
    model.fuse()
    model.eval()
    head = model.model[-1]
    kind = type(head).__name__
    if kind == "Pose26":
        branch = head.one2one if head.end2end else head.one2many

        def raw_forward(x):
            p = head.forward_head(x, **branch)
            return {k: p[k] for k in ("boxes", "scores", "kpts")}

        head.forward = raw_forward
    else:
        head.training = True
        forward = head.forward
        is_seg = hasattr(head, "proto")

        def raw_forward(x):
            preds = dict(forward(x))
            preds.pop("feats", None)
            if not is_seg:
                preds.pop("proto", None)
            return preds

        head.forward = raw_forward
    im = LetterBox(640, auto=False)(image=cv2.imread(image_path()))
    x = torch.from_numpy(im[..., ::-1].copy()).permute(2, 0, 1)[None].float() / 255
    return model, head, kind, x


def yolo_post(head, kind: str, out: dict):
    from ultralytics.utils import ops
    from ultralytics.utils.nms import non_max_suppression

    if "kpts" in out:  # pose
        was = head.training
        head.training = False
        pred = head._inference({"boxes": out["boxes"], "scores": out["scores"], "kpts": out["kpts"], "feats": FEATS})
        head.training = was
        return non_max_suppression(pred, conf_thres=0.25, iou_thres=0.7, nc=1)
    if "mask_coefficient" in out:  # seg
        pred = head._inference({"boxes": out["boxes"], "scores": out["scores"], "feats": FEATS, "mask_coefficient": out["mask_coefficient"]})
        dets = non_max_suppression(pred, conf_thres=0.25, iou_thres=0.7, nc=head.nc)
        proto = out["proto"]
        proto = proto[0] if isinstance(proto, (list, tuple)) else proto
        for i, det in enumerate(dets):
            if len(det):
                ops.process_mask(proto[i], det[:, 6:], det[:, :4], (640, 640), upsample=True)
        return dets
    pred = head._inference({"boxes": out["boxes"], "scores": out["scores"], "feats": FEATS})
    return non_max_suppression(pred, conf_thres=0.25, iou_thres=0.7, nc=head.nc)


def yolo_runner(name: str, dev: torch.device, half: bool, batch: int = 1):
    model, head, kind, x = build_yolo(name)
    head = copy.deepcopy(head)  # post-processing stays on the CPU, as with the NPU (its DFL conv must not move to CUDA)
    model = model.to(dev)
    if half:
        model = model.half()
    xd = x.repeat(batch, 1, 1, 1).to(dev)
    xd = xd.half() if half else xd

    def to_cpu(out):
        # a tuple output (e.g. proto with a semantic map) becomes a list of CPU tensors
        return {k: (t.float().cpu() if isinstance(t, torch.Tensor) else [s.float().cpu() for s in tree_leaves(t)]) for k, t in out.items()}

    def step(full: bool):
        o = to_cpu(model(xd))
        if full:
            yolo_post(head, kind, o)
        return o

    return step


# ---------- D-FINE nano: whole HF model on the device, thresholding on the CPU ----------

def dfine_runner(dev: torch.device, half: bool, batch: int = 1):
    from transformers import DFineForObjectDetection

    model = DFineForObjectDetection.from_pretrained(DFINE, attn_implementation="eager").eval().to(dev)
    if half:
        model = model.half()
    im = cv2.resize(cv2.imread(image_path()), (640, 640))
    x = torch.from_numpy(im[..., ::-1].copy()).permute(2, 0, 1)[None].float() / 255
    xd = x.repeat(batch, 1, 1, 1).to(dev)
    xd = xd.half() if half else xd

    def step(full: bool):
        out = model(pixel_values=xd)
        logits, boxes = out.logits.float().cpu(), out.pred_boxes.float().cpu()
        if full:  # same as dfine_npu.detections, per image
            for i in range(logits.shape[0]):
                scores, _ = logits[i].sigmoid().max(-1)
                keep = scores >= 0.4
                b = boxes[i][keep]
                torch.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
        return logits

    return step


# ---------- measurement ----------

def runner(name: str, dev: torch.device, half: bool, batch: int = 1):
    return dfine_runner(dev, half, batch) if name == "dfine-nano" else yolo_runner(name, dev, half, batch)


def measure(step, full: bool, duration: float, warmup: int, sync, batch: int = 1) -> tuple[float, float, int]:
    for _ in range(warmup):
        step(full)
    sync()
    lat, count, start = [], 0, time.perf_counter()
    while time.perf_counter() - start < duration:
        t = time.perf_counter()
        step(full)  # outputs are copied to the CPU inside step, which also synchronizes CUDA
        lat.append(time.perf_counter() - t)
        count += 1
    elapsed = time.perf_counter() - start
    lat.sort()
    return count * batch / elapsed, lat[len(lat) // 2] * 1000, count


def gpu_state() -> str:
    """SM clock, temperature and power right after a run, to spot thermal or power throttling."""
    try:
        q = "clocks.sm,temperature.gpu,power.draw"
        out = subprocess.check_output(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"], text=True)
        sm, temp, power = [v.strip() for v in out.splitlines()[0].split(",")]
        return f"{sm} MHz {temp} C {float(power):.0f} W"
    except Exception:
        return "?"


def stream_worker(name, full, duration, warmup, barrier, results):
    torch.set_num_threads(1)
    with torch.inference_mode():
        step = runner(name, torch.device("cuda"), False)
        for _ in range(warmup):
            step(full)
        torch.cuda.synchronize()
        barrier.wait()
        count, start = 0, time.perf_counter()
        while time.perf_counter() - start < duration:
            step(full)
            count += 1
    results.put(count / (time.perf_counter() - start))


def run_streams(name: str, n: int, full: bool, duration: float, warmup: int) -> tuple[float, float, float]:
    ctx = mp.get_context("spawn")
    barrier, results = ctx.Barrier(n), ctx.Queue()
    procs = [ctx.Process(target=stream_worker, args=(name, full, duration, warmup, barrier, results)) for _ in range(n)]
    for p in procs:
        p.start()
    per = [results.get(timeout=600) for _ in procs]
    for p in procs:
        p.join()
    return sum(per), min(per), max(per)


def gpu_scale(models: list[str], duration: float, warmup: int) -> list[dict]:
    rows = []
    dev = torch.device("cuda")
    for name in models:
        for batch in BATCHES:
            row = {"model": name, "kind": "batch", "n": batch}
            try:
                with torch.inference_mode():
                    step = runner(name, dev, False, batch)
                    for mode in ("raw", "full"):
                        fps, p50, _ = measure(step, mode == "full", duration, warmup, torch.cuda.synchronize, batch)
                        row.update({f"{mode}_fps": round(fps, 2), f"{mode}_p50_ms": round(p50, 3)})
                row["gpu"] = gpu_state()
                print(f"{name:13} batch={batch:<3} raw {row['raw_fps']:7.1f} fps ({row['raw_p50_ms']:6.2f} ms/batch) | "
                      f"full {row['full_fps']:7.1f} fps ({row['full_p50_ms']:6.2f} ms/batch) | {row['gpu']}", flush=True)
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {e}"
                print(f"{name:13} batch={batch:<3} FAILED {row['error'][:200]}", flush=True)
            rows.append(row)
            step = None
            torch.cuda.empty_cache()
        for n in STREAMS:
            row = {"model": name, "kind": "streams", "n": n}
            try:
                for mode in ("raw", "full"):
                    total, lo, hi = run_streams(name, n, mode == "full", duration, warmup)
                    row.update({f"{mode}_fps": round(total, 2), f"{mode}_per": f"{lo:.1f}~{hi:.1f}"})
                row["gpu"] = gpu_state()
                print(f"{name:13} streams={n:<2} raw {row['raw_fps']:7.1f} fps (per {row['raw_per']}) | "
                      f"full {row['full_fps']:7.1f} fps (per {row['full_per']}) | {row['gpu']}", flush=True)
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {e}"
                print(f"{name:13} streams={n:<2} FAILED {row['error'][:200]}", flush=True)
            rows.append(row)
    return rows


def render_scale(info: dict, rows: list[dict], path: pathlib.Path) -> None:
    lines = [
        "# 로컬 GPU 확장 측정 (배치·병렬 프로세스, RNGD 8코어 비교용)",
        "",
        f"측정일: {info['date']}. GPU `{info['gpu']}`, torch {info['torch']} (CUDA {info['cuda']}), fp32, PyTorch eager.",
        "",
        "FPS는 초당 이미지 수. `batch=N`은 한 프로세스가 N장씩 추론, `streams=N`은 배치 1·CPU 1스레드 프로세스 N개(NPU 스크립트의 코어당 1프로세스와 같은 방식). "
        "`raw`는 추론 + 출력 CPU 복사, `full`은 CPU 후처리 포함. GPU 상태는 각 측정 직후 SM 클럭·온도·전력.",
        "",
        "| 모델 | 구성 | raw FPS | full FPS | 비고 | GPU 상태 |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        cfg = f"{r['kind']}={r['n']}"
        if "error" in r:
            lines.append(f"| {r['model']} | {cfg} | 실패 | | {r['error'][:80]} | |")
            continue
        note = f"{r['raw_p50_ms']:.2f} / {r['full_p50_ms']:.2f} ms per batch" if r["kind"] == "batch" else f"프로세스당 {r['raw_per']} / {r['full_per']}"
        lines.append(f"| {r['model']} | {cfg} | {r['raw_fps']:.1f} | {r['full_fps']:.1f} | {note} | {r['gpu']} |")
    lines += ["", "재실행: `python -u bench_local.py --gpu-scale`. 단일 스트림 비교는 [RESULTS_LOCAL.md](RESULTS_LOCAL.md), NPU는 [RESULTS.md](RESULTS.md).", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def target_setup(target: str):
    if target.startswith("cuda"):
        if not torch.cuda.is_available():
            return None
        torch.set_num_threads(max(1, torch.get_num_threads()))
        return torch.device("cuda"), target == "cuda-fp16", torch.cuda.synchronize
    torch.set_num_threads(1 if target == "cpu-1t" else DEFAULT_THREADS)
    return torch.device("cpu"), False, lambda: None


def system_info() -> dict:
    info = {
        "host": socket.gethostname(),
        "os": platform.platform(),
        "cpu": platform.processor(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cpu_threads_default": DEFAULT_THREADS,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cuda": torch.version.cuda,
    }
    try:
        import ultralytics, transformers

        info["ultralytics"], info["transformers"] = ultralytics.__version__, transformers.__version__
    except Exception:
        pass
    return info


def render(info: dict, rows: list[dict], path: pathlib.Path) -> None:
    lines = [
        "# 로컬 CPU / GPU 기준 측정 (RNGD 비교용)",
        "",
        f"측정일: {info['date']}. 호스트 `{info['host']}`, {info['os']}, CPU `{info['cpu']}` (기본 {info['cpu_threads_default']} threads), "
        f"GPU `{info['gpu']}`, Python {info['python']}, torch {info['torch']} (CUDA {info['cuda']}), "
        f"ultralytics {info.get('ultralytics')}, transformers {info.get('transformers')}.",
        "",
        "`bus.jpg` 640×640 반복, 전처리 제외. `raw`는 추론 + 출력 CPU 복사, `full`은 CPU 후처리(디코드·NMS·마스크) 포함. 단일 프로세스·단일 스트림.",
        "",
        "| 모델 | 대상 | raw FPS | raw p50 (ms) | full FPS | full p50 (ms) |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        if "error" in r:
            lines.append(f"| {r['model']} | {r['target']} | 실패: {r['error'][:80]} | | | |")
            continue
        lines.append(f"| {r['model']} | {r['target']} | {r['raw_fps']:.1f} | {r['raw_p50_ms']:.2f} | {r['full_fps']:.1f} | {r['full_p50_ms']:.2f} |")
    lines += ["", "NPU 결과는 [RESULTS.md](RESULTS.md) 참고. 재실행: `python -u bench_local.py`", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


DEFAULT_THREADS = torch.get_num_threads()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--targets", default=",".join(TARGETS))
    ap.add_argument("--duration", type=float, default=10.0)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--smoke", action="store_true", help="tiny run to check everything loads; writes nothing")
    ap.add_argument("--prefetch", action="store_true", help="download D-FINE weights and exit")
    ap.add_argument("--gpu-scale", action="store_true", help="CUDA fp32 batch and multi-process throughput")
    args = ap.parse_args()

    if args.prefetch:
        from transformers import DFineForObjectDetection

        DFineForObjectDetection.from_pretrained(DFINE)
        print("prefetch ok", DFINE, "| bus.jpg:", image_path(), flush=True)
        return
    if args.smoke:
        args.duration, args.warmup = 0.3, 1

    info = system_info()
    info["date"] = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    print(json.dumps(info, ensure_ascii=False), flush=True)
    if args.gpu_scale:
        if args.smoke:
            global BATCHES, STREAMS
            BATCHES, STREAMS = [1, 4], [2]
        rows = gpu_scale(args.models.split(","), args.duration, args.warmup)
        ok = all("error" not in r for r in rows)
        if args.smoke:
            print("smoke done:", "all ok" if ok else "some failed", flush=True)
            return
        out = ROOT / "bench_logs_local" / info["host"]
        out.mkdir(parents=True, exist_ok=True)
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        (out / f"{stamp}-gpu-scale.json").write_text(json.dumps({"info": info, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
        render_scale(info, rows, ROOT / "RESULTS_LOCAL_GPU.md")
        print(f"wrote {out / (stamp + '-gpu-scale.json')} and RESULTS_LOCAL_GPU.md", flush=True)
        return
    rows = []
    for name in args.models.split(","):
        for target in args.targets.split(","):
            setup = target_setup(target)
            if setup is None:
                print(f"{name:13} {target:9} skipped (no CUDA)", flush=True)
                continue
            dev, half, sync = setup
            row = {"model": name, "target": target, "threads": torch.get_num_threads()}
            try:
                with torch.inference_mode():
                    step = runner(name, dev, half)
                    for mode in ("raw", "full"):
                        fps, p50, n = measure(step, mode == "full", args.duration, args.warmup, sync)
                        row.update({f"{mode}_fps": round(fps, 2), f"{mode}_p50_ms": round(p50, 3), f"{mode}_n": n})
                print(f"{name:13} {target:9} raw {row['raw_fps']:7.1f} fps p50 {row['raw_p50_ms']:6.2f} ms | "
                      f"full {row['full_fps']:7.1f} fps p50 {row['full_p50_ms']:6.2f} ms", flush=True)
            except Exception as e:  # keep going so one broken model does not lose the rest
                row["error"] = f"{type(e).__name__}: {e}"
                print(f"{name:13} {target:9} FAILED {row['error']}", flush=True)
            rows.append(row)
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    if args.smoke:
        print("smoke done:", "all ok" if all("error" not in r for r in rows) else "some failed", flush=True)
        return
    out = ROOT / "bench_logs_local" / info["host"]
    out.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    (out / f"{stamp}.json").write_text(json.dumps({"info": info, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    render(info, rows, ROOT / "RESULTS_LOCAL.md")
    print(f"wrote {out / (stamp + '.json')} and RESULTS_LOCAL.md", flush=True)


if __name__ == "__main__":
    main()
