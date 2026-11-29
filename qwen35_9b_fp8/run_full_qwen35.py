"""Run the whole Qwen3.5-9B FP8 + RNGD pipeline in order and write RESULTS.md.

usage: python run_full_qwen35.py [--force] [--render-only]
Everything runs in the conda env `porting` (Python 3.12, furiosa-llm/tcc 2026.5.0b3, furiosa-kernels 2026.4.0).
Large files go to /root/.cache/qwen35_work (NVMe). The FXB step skips when the .fxb exists (--force rebuilds).
"""
from __future__ import annotations

import datetime as dt
import json
import os
import pathlib
import re
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent
NPU_DIR = ROOT / "npu"
LOGS = ROOT / "bench_logs"
WORK = pathlib.Path(os.environ.get("QWEN35_WORK", "/root/.cache/qwen35_work"))
RAW = WORK / "raw"
FP8 = WORK / "fp8"
# Like qwen36_fp8: the FXB, compiler cache and sha256 manifest live in "_fxb & compile" when it exists.
BUNDLE = ROOT / "_fxb & compile"
FXB = (BUNDLE if BUNDLE.is_dir() else WORK) / "qwen35-9b-1card-sdk5-p256.fxb"
CACHE = BUNDLE / "compile-cache-sdk5" if (BUNDLE / "compile-cache-sdk5").is_dir() else WORK / "compile-cache-sdk5"
SHA256 = BUNDLE / "sha256.json"
ENV = pathlib.Path(os.environ.get("FURIOSA_ENV", "/root/miniconda3/envs/porting"))
PY = str(ENV / "bin" / "python")
FXB_BIN = str(ENV / "bin" / "fxb")
sys.path.insert(0, str(ROOT))
from qwen35_9b import REPO, REV  # noqa: E402


def log_master(msg: str) -> None:
    line = f"[{dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    with (LOGS / "master.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def run_step(name, cmd, cwd, extra_env, timeout_s):
    log_path = LOGS / f"{name}.log"
    log_master(f"START {name}: {' '.join(cmd)}")
    env = os.environ.copy(); env.update(extra_env)
    start = time.time(); rc = -1; timed_out = False
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        try:
            rc = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True; proc.kill(); proc.wait()
    elapsed = time.time() - start
    log_master(f"DONE  {name}: {'TIMEOUT' if timed_out else f'EXIT={rc}'} elapsed={elapsed:.1f}s")
    return {"name": name, "cmd": cmd, "rc": rc, "timed_out": timed_out, "elapsed_s": round(elapsed, 2),
            "log": str(log_path.relative_to(ROOT))}


def read_log(name):
    p = LOGS / f"{name}.log"
    return re.sub(r"\x1b\[[0-9;]*m", "", p.read_text(encoding="utf-8", errors="replace")) if p.exists() else ""


def load(name):
    p = LOGS / name
    return json.loads(p.read_text()) if p.exists() else {}


def render_results(summary):
    by = {s["name"]: s for s in summary}
    today = dt.datetime.now().strftime("%Y-%m-%d")

    def fmt(sec):
        if sec == "skipped":
            return "건너뜀(기존 .fxb)"
        if sec is None:
            return "실패/미측정"
        return f"{sec / 60:.1f}분 ({sec:.1f}s)" if sec >= 60 else f"{sec:.1f}초"

    def step_time(name):
        s = by.get(name)
        if not s or s["rc"] != 0:
            return None
        return "skipped" if read_log(name).lstrip().startswith("skip ") else s["elapsed_s"]

    chk, smoke, nsmk, cmp_txt = (read_log(n) for n in ("05_check_fp8", "06_cpu_smoke", "09_npu_smoke", "12_compare_eval"))
    cos = re.search(r"cosine\s+([\d.]+)\s+rmse\s+([\d.]+)\s+top1 match\s+(True|False)", smoke)
    size = re.search(r"size GB\s+([\d.]+)", chk)
    tens = re.search(r"tensors\s+\d+\s+expected\s+\d+\s+missing\s+\d+\s+extra\s+\d+", chk)
    load_s = re.search(r"loaded in\s+([\d.]+)s", nsmk)
    match = re.search(r"MATCHES_CPU:\s+(True|False)", nsmk)
    ev_n, ev_c, pre, dec = load("eval_npu.json"), load("eval_cpu.json"), load("prefill_bench.json"), load("decode_bench.json")
    fxb_mb = f"{FXB.stat().st_size / 2**20:.1f} MB" if FXB.exists() else "미생성"

    L = [
        "# Qwen3.5-9B FP8 양자화 및 Furiosa RNGD NPU 실측 결과", "",
        f"측정일: {today}. 모델: `{REPO}` (`{REV}`).",
        f"환경: conda `porting` (Python 3.12, `furiosa-llm`/`furiosa-tcc 2026.5.0b3`, `furiosa-kernels 2026.4.0`), RNGD 1장(8 PE), 작업 디렉터리 `{WORK}`.",
        "", "## 단계별 실행 요약", "", "| 단계 | 상태 | 소요 시간 |", "|---|---|---|",
    ]
    for s in summary:
        st = "성공" if s["rc"] == 0 else ("시간 초과" if s["timed_out"] else f"실패 (exit={s['rc']})")
        t = fmt(step_time(s["name"]))
        if s["name"] == "12_compare_eval" and s["rc"] == 1:  # exit 1 = some prompt differs, not a crash
            st, t = f"완료, 불일치 {read_log(s['name']).count(', DIFF')}건 (exit=1)", fmt(s["elapsed_s"])
        L.append(f"| `{s['name']}` | {st} | {t} |")
    L += [
        "", "## 양자화 및 CPU 검증", "",
        f"- 텐서 구성 (`check_fp8.py`): {tens.group(0) if tens else '미측정'}",
        f"- FP8 출력 크기: {size.group(1) + ' GB' if size else '미측정'}",
        f"- BF16 대비 FP8 logits (`cpu_smoke.py`): {cos.group(0) if cos else '미측정'}",
        "", "## NPU 빌드 및 스모크 테스트", "",
        f"- FXB (`build_fxb.sh`, 256토큰 프리필): 크기 {fxb_mb}, 이번 실행 {fmt(step_time('08_build_fxb'))} (빈 캐시 첫 빌드 시간은 README 참고)",
        f"- NPU 로드 시간 (`npu_smoke.py`): {load_s.group(1) + 's' if load_s else '미측정'}",
        f"- CPU 스모크 문자열 일치 (`MATCHES_CPU`): {match.group(1) if match else '미측정'}",
        "", "## NPU vs CPU 토큰 비교 (`npu_eval.py` vs `cpu_ref.py`)", "",
    ]
    if cmp_txt.strip():
        L += ["```text", *cmp_txt.strip().splitlines(), "```", ""]
    if ev_n and ev_c:
        L += ["| 프롬프트 | 입력 토큰 | NPU 생성 토큰 (시간, tok/s) | CPU 생성 토큰 (시간) |", "|---|---|---|---|"]
        for k, c in ev_c.items():
            n = ev_n.get(k, {}); nt = len(n.get("tokens", [])); ns = n.get("seconds"); cs = c.get("seconds")
            L.append(f"| `{k}` | {c.get('prompt_tokens', '-')} | {nt} ({ns:.2f}s, {nt / ns:.1f} tok/s) | {len(c['tokens'])} ({cs:.1f}s) |"
                     if ns and cs else f"| `{k}` | {c.get('prompt_tokens', '-')} | {nt} | {len(c['tokens'])} |")
        L.append("")
    for title, name in (("CPU teacher-forcing 검사 (`cpu_text_check.py`, NPU 토큰의 CPU 순위와 로짓 차)", "12b_cpu_text_check"),
                        ("긴 프롬프트 (`EVAL_SET=long`, 1,000·1,000·1,850토큰) CPU teacher-forcing 검사", "16_cpu_text_check_long")):
        txt = "\n".join(l for l in read_log(name).splitlines() if not l.startswith(("[transformers]", "loaded", "FA8")))
        if txt.strip():
            L += [f"## {title}", "", "```text", *txt.strip().splitlines(), "```", ""]
    if pre:
        L += ["## 프리필 지연 (`prefill_bench.py`, 프리픽스 캐시 미사용)", "",
              "| 목표 길이 | 실제 토큰 | 중앙값 (ms) | 최소 (ms) |", "|---|---|---|---|"]
        L += [f"| {k} | {v.get('prompt_tokens', '-')} | {v['median_ms']:.1f} | {v['min_ms']:.1f} |" for k, v in pre.items()]
        L.append("")
    if dec:
        L += ["## 디코드 처리량 (`decode_bench.py`, 배치 1, `ignore_eos`)", "",
              "| 프롬프트 토큰 | 생성 토큰 | TTFT (ms) | 전체 (s) | 디코드 tok/s | 전체 tok/s |", "|---|---|---|---|---|---|"]
        L += [f"| {k} | {v['new_tokens']} | {v['ttft_ms']:.1f} | {v['total_s']:.2f} | {v['decode_tok_s']:.1f} | {v['e2e_tok_s']:.1f} |" for k, v in dec.items()]
        L.append("")
    L += ["## 로그 경로", "",
          "- 전체 로그: `qwen35_9b_fp8/bench_logs/` (`master.log`, `summary.json`, `eval_npu.json`, `eval_cpu.json`, `prefill_bench.json`, `decode_bench.json`)",
          f"- 모델 작업 폴더: `{WORK}`, FXB: `{FXB}`", ""]
    (ROOT / "RESULTS.md").write_text("\n".join(L), encoding="utf-8")


def main():
    LOGS.mkdir(exist_ok=True)
    if "--render-only" in sys.argv:
        render_results(json.loads((LOGS / "summary.json").read_text())); return
    (LOGS / "master.log").write_text("", encoding="utf-8")
    RAW.mkdir(parents=True, exist_ok=True); FP8.mkdir(parents=True, exist_ok=True)
    cpu_env = {"HF_HOME": str(WORK / "hfhome"), "HF_HUB_DISABLE_XET": "1", "OMP_NUM_THREADS": "14"}
    npu_env = {"PATH": f"{ENV}/bin:{os.environ.get('PATH', '')}", "FURIOSA_ENV": str(ENV), "HF_HOME": str(WORK / "hfhome")}
    if "--force" in sys.argv:
        npu_env["FORCE_COMPILE"] = "1"
    verify = [PY, "-I", str(ROOT / "verify_shards.py"), REV, str(RAW), str(WORK / "sha256.json")] + ([str(SHA256)] if SHA256.is_file() else [])
    steps = [
        ("01_download", [PY, "-I", str(ROOT / "download.py"), REV, str(RAW)], WORK, cpu_env, 7200),
        ("02_verify_shards", verify, WORK, cpu_env, 1800),
        ("03_quant_fp8", [PY, "-I", str(ROOT / "quant_fp8.py"), str(RAW), str(FP8)], WORK, cpu_env, 3600),
        ("04_make_config", [PY, "-I", str(ROOT / "make_config.py"), str(RAW), str(FP8)], WORK, cpu_env, 300),
        ("05_check_fp8", [PY, "-I", str(ROOT / "check_fp8.py"), str(RAW), str(FP8)], WORK, cpu_env, 300),
        ("06_cpu_smoke", [PY, "-I", str(ROOT / "cpu_smoke.py"), str(RAW), str(FP8), "48"], WORK, cpu_env, 1800),
        ("07_fxb_dry_run", [str(NPU_DIR / "build_fxb.sh"), str(WORK / "dry.fxb"), str(CACHE)], NPU_DIR, {**npu_env, "DRY_RUN": "1", "FORCE_COMPILE": "1"}, 600),
        ("08_build_fxb", [str(NPU_DIR / "build_fxb.sh"), str(FXB), str(CACHE)], NPU_DIR, npu_env, 4 * 3600),
        ("09_npu_smoke", [PY, "-u", str(NPU_DIR / "npu_smoke.py"), str(FP8), str(FXB), str(LOGS / "06_cpu_smoke.log")], NPU_DIR, npu_env, 900),
        ("10_npu_eval", [PY, "-u", str(NPU_DIR / "npu_eval.py"), str(FP8), str(FXB), str(LOGS / "eval_npu.json")], NPU_DIR, npu_env, 1800),
        ("11_cpu_ref", [PY, "-u", str(NPU_DIR / "cpu_ref.py"), str(FP8), str(LOGS / "eval_cpu.json")], NPU_DIR, cpu_env, 3600),
        ("12_compare_eval", [PY, "-u", str(NPU_DIR / "compare_eval.py"), str(LOGS / "eval_npu.json"), str(LOGS / "eval_cpu.json")], NPU_DIR, {}, 300),
        ("12b_cpu_text_check", [PY, "-u", str(NPU_DIR / "cpu_text_check.py"), str(FP8), str(LOGS / "eval_npu.json")], NPU_DIR, cpu_env, 3600),
        ("13_prefill_bench", [PY, "-u", str(NPU_DIR / "prefill_bench.py"), str(FP8), str(FXB), str(LOGS / "prefill_bench.json")], NPU_DIR, npu_env, 1800),
        ("14_decode_bench", [PY, "-u", str(NPU_DIR / "decode_bench.py"), str(FP8), str(FXB), str(LOGS / "decode_bench.json")], NPU_DIR, npu_env, 1800),
        ("15_npu_eval_long", [PY, "-u", str(NPU_DIR / "npu_eval.py"), str(FP8), str(FXB), str(LOGS / "eval_npu_long.json")], NPU_DIR, {**npu_env, "EVAL_SET": "long"}, 1800),
        ("16_cpu_text_check_long", [PY, "-u", str(NPU_DIR / "cpu_text_check.py"), str(FP8), str(LOGS / "eval_npu_long.json")], NPU_DIR, {**cpu_env, "EVAL_SET": "long"}, 3600),
    ]
    # 07 must see the config make_config.py just wrote.
    summary = []
    for name, cmd, cwd, env, timeout_s in steps:
        if name == "07_fxb_dry_run":
            (NPU_DIR / "fxb_config").mkdir(exist_ok=True)
            (NPU_DIR / "fxb_config" / "config.json").write_bytes((FP8 / "config.json").read_bytes())
        summary.append(run_step(name, cmd, cwd, env, timeout_s))
        (LOGS / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    render_results(summary)
    log_master("ALL DONE -> qwen35_9b_fp8/RESULTS.md written")


if __name__ == "__main__":
    main()
