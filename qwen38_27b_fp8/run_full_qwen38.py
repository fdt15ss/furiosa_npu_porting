"""Run the whole Qwen3.8-27B FP8 + RNGD pipeline in order and write RESULTS.md.

usage: python run_full_qwen38.py [--force] [--render-only] [--no-dual] [--no-extra] [--dual-only]
--dual-only keeps bench_logs/summary.json and reruns only the TP2 steps (20-27), e.g. after a TP2 patch.
--bench-only keeps bench_logs/summary.json and reruns only the speed benchmarks (13, 14, 17, 18, 18b, 18c, 25, 26, 27) on the
existing FXBs. Before each one it waits until `furiosa-smi ps` shows no other process on the cards.
Everything runs in the conda env `porting` (Python 3.12, furiosa-llm/tcc 2026.5.0b3, furiosa-kernels 2026.4.0).
Large files go to /root/.cache/qwen38_work (NVMe, QWEN38_WORK). The FXB step skips when the .fxb exists (--force rebuilds).

Differences from qwen35_9b_fp8/run_full_qwen35.py:
  - the NPU runs the official Qwen/Qwen3.8-27B-FP8 (mtp.* dropped, prep_fp8.py); the BF16 Qwen/Qwen3.8-27B is the
    CPU reference and is re-quantized in memory to compare with the official FP8 (quant_check.py)
  - 08_build_fxb falls back when a variant fails: f32 snapshots + conv fix -> bf16 snapshots + conv fix
    -> f32 snapshots without conv fix (the qwen36_fp8 build, known to compile)
  - two RNGD cards (skip with --no-dual): the 1-card FXB as 2 data-parallel replicas (throughput with several
    requests in flight), and a DUAL FXB (tp 16, official kernels at num_chip=2) as one tensor-parallel model over both cards
  - extra steps at the end (skip with --no-extra): an FXB without the conv fix, evaluated on the same
    prompts, to check whether the 2026.4 conv-snapshot bug found on the 9B also hits the 27B, and the CPU state probe
"""
from __future__ import annotations

import datetime as dt
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent
NPU_DIR = ROOT / "npu"
LOGS = ROOT / "bench_logs"
WORK = pathlib.Path(os.environ.get("QWEN38_WORK", "/root/.cache/qwen38_work"))
RAW = WORK / "raw"
OFF = WORK / "fp8_official"
FP8 = WORK / "fp8"
BUNDLE = ROOT / "_fxb & compile"
FXB = (BUNDLE if BUNDLE.is_dir() else WORK) / "qwen38-27b-1card-sdk5-p256.fxb"
FXB_NOFIX = WORK / "qwen38-27b-1card-sdk5-p256-noconvfix.fxb"
FXB_DUAL = (BUNDLE if BUNDLE.is_dir() else WORK) / "qwen38-27b-2card-tp16-sdk5-p256.fxb"
ONE_CARD = os.environ.get("ONE_CARD", "npu:4")
TWO_CARDS = os.environ.get("TWO_CARDS", "npu:4,npu:5")
CACHE = BUNDLE / "compile-cache-sdk5" if (BUNDLE / "compile-cache-sdk5").is_dir() else WORK / "compile-cache-sdk5"
SHA256 = BUNDLE / "sha256.json"
ENV = pathlib.Path(os.environ.get("FURIOSA_ENV", "/root/miniconda3/envs/porting"))
PY = str(ENV / "bin" / "python")
sys.path.insert(0, str(ROOT))
from qwen38_27b import FP8_REPO, FP8_REV, REPO, REV  # noqa: E402

DUAL_VARIANTS = [
    ("2장 tp16, f32 스냅샷 + conv 수정, 토큰 분할 없음", {"DUAL": "1", "GDN_SNAP_F32": "1", "GDN_CONV_FIX": "1"}),
    ("2장 tp16, bf16 스냅샷 + conv 수정, 토큰 분할 없음", {"DUAL": "1", "GDN_SNAP_F32": "0", "GDN_CONV_FIX": "1"}),
]
BUILD_VARIANTS = [
    ("f32 스냅샷 + conv 수정", {"GDN_SNAP_F32": "1", "GDN_CONV_FIX": "1"}),
    ("bf16 스냅샷 + conv 수정 (9B 우회)", {"GDN_SNAP_F32": "0", "GDN_CONV_FIX": "1"}),
    ("f32 스냅샷, conv 수정 없음 (qwen36_fp8와 같음)", {"GDN_SNAP_F32": "1", "GDN_CONV_FIX": "0"}),
]


BENCH_STEPS = ("13_prefill_bench", "14_decode_bench", "17_throughput_1card", "18_throughput_dp2",
               "18b_prefill_bench_dp2", "18c_decode_bench_dp2",
               "25_prefill_bench_dual", "26_decode_bench_dual", "27_throughput_tp2")


def npu_users():
    """Processes that `furiosa-smi ps` lists on any card: [(pid, cores, cmd), ...]."""
    try:
        out = subprocess.run(["furiosa-smi", "ps"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    rows = [[c.strip() for c in l.split("|")[1:-1]] for l in out.splitlines() if l.startswith("|")]
    return [r for r in rows if r and r[0].isdigit()]


def wait_free_npu():
    """Block until no process holds a card; log who held them and for how long."""
    users, start = npu_users(), time.time()
    if users:
        log_master(f"cards busy, waiting: {users}")
    while users:
        time.sleep(30); users = npu_users()
    if time.time() - start > 1:
        log_master(f"cards free after {time.time() - start:.0f}s")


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
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            rc = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, 9)
            except ProcessLookupError:
                pass
            proc.wait()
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
        return "skipped" if "\nskip " in "\n" + read_log(name) else s["elapsed_s"]

    chk, smoke, nsmk, cmp_txt = (read_log(n) for n in ("05_check_fp8", "06_cpu_smoke", "09_npu_smoke", "12_compare_eval"))
    prep, qchk, ver = read_log("03_prep_fp8"), read_log("04_quant_check"), read_log("02_verify_shards")
    cos = re.search(r"cosine\s+([\d.]+)\s+rmse\s+([\d.]+)\s+top1 match\s+(True|False)", smoke)
    size = re.search(r"size GB\s+([\d.]+)", chk)
    tens = re.search(r"tensors\s+\d+\s+expected\s+\d+\s+missing\s+\d+\s+extra\s+\d+", chk)
    load_s = re.search(r"loaded in\s+([\d.]+)s", nsmk)
    match = re.search(r"MATCHES_CPU:\s+(True|False)", nsmk)
    ev_n, ev_c, pre, dec = load("eval_npu.json"), load("eval_cpu.json"), load("prefill_bench.json"), load("decode_bench.json")
    fxb_mb = f"{FXB.stat().st_size / 2**20:.1f} MB" if FXB.exists() else "미생성"
    build = [s for s in summary if s["name"].startswith("08_build_fxb")]
    ok = next((s for s in build if s["rc"] == 0), None)

    L = [
        "# Qwen3.8-27B FP8 Furiosa RNGD NPU 실측 결과", "",
        f"측정일: {today}. 모델: `{REPO}` (`{REV}`, CPU 기준), `{FP8_REPO}` (`{FP8_REV}`, NPU 실행).",
        f"환경: conda `porting` (Python 3.12, `furiosa-llm`/`furiosa-tcc 2026.5.0b3`, `furiosa-kernels 2026.4.0`), RNGD 2장(장당 8 PE, 1장 측정은 `{ONE_CARD}`, 2장 측정은 `{TWO_CARDS}`), 작업 디렉터리 `{WORK}`.",
        "", "## 단계별 실행 요약", "", "| 단계 | 상태 | 소요 시간 |", "|---|---|---|",
    ]
    for s in summary:
        st = "성공" if s["rc"] == 0 else ("시간 초과" if s["timed_out"] else f"실패 (exit={s['rc']})")
        t = fmt(step_time(s["name"]))
        if s["name"].startswith("12_compare_eval") and s["rc"] == 1:  # exit 1 = some prompt differs, not a crash
            st, t = f"완료, 불일치 {read_log(s['name']).count(', DIFF')}건 (exit=1)", fmt(s["elapsed_s"])
        if s.get("variant"):
            st += f" — {s['variant']}"
        L.append(f"| `{s['name']}` | {st} | {t} |")
    vline = [l for l in ver.splitlines() if l.startswith("reference")]
    pline = [l for l in prep.splitlines() if l.startswith("kept")]
    qlines = [l for l in qchk.splitlines() if l.startswith(("official fp8", "compared"))]
    L += [
        "", "## 체크포인트와 양자화 검증", "",
        f"- SHA256 (`verify_shards.py`): {vline[0] if vline else '미측정'}",
        f"- NPU용 폴더 (`prep_fp8.py`, 공식 FP8에서 `mtp.*` 제거): {pline[0] if pline else '미측정'}",
        f"- 텐서 구성 (`check_fp8.py`, BF16 원본 기준): {tens.group(0) if tens else '미측정'}, 크기 {size.group(1) + ' GB' if size else '미측정'}",
        "- 공식 FP8과 같은 규칙(qwen35_9b_fp8 `quant_fp8.py`)으로 BF16을 다시 양자화해 비교 (`quant_check.py`):",
        *[f"  - `{l}`" for l in qlines],
        f"- BF16 대비 공식 FP8 logits (`cpu_smoke.py`): {cos.group(0) if cos else '미측정'}",
        "", "## NPU 빌드 및 스모크 테스트", "",
        f"- FXB (`build_fxb.sh`, 256토큰 프리필): 크기 {fxb_mb}, "
        + (f"사용한 변형: {ok.get('variant', '-')}, 이번 실행 {fmt(step_time(ok['name']))}" if ok else "빌드 실패"),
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
    tp1, tpd, tpt = load("throughput_1card.json"), load("throughput_dp2.json"), load("throughput_tp2.json")
    pre2, dec2 = load("prefill_bench_dual.json"), load("decode_bench_dual.json")
    preD, decD = load("prefill_bench_dp2.json"), load("decode_bench_dp2.json")
    dual_build = [s for s in summary if s["name"].startswith("20_build_fxb_dual")]
    dual_ok = next((s for s in dual_build if s["rc"] == 0), None)
    if tp1 or tpd or dual_build:
        L += ["## 카드 2장 구성", "",
              f"- 데이터 병렬(DP2): 1장용 FXB를 `{TWO_CARDS}`에 하나씩 올림 (복제본 2개). 요청 1개는 카드 1장이 처리하므로 지연은 1장과 같습니다.",
              f"- 텐서 병렬(TP2): `DUAL=1`로 빌드한 16 PE FXB (공식 4칩 커널을 2칩으로 바꾸고 토큰 분할 커널은 쓰지 않음)를 두 장에 걸쳐 하나로 올림. "
              + (f"빌드: {dual_ok.get('variant')}, {fmt(step_time(dual_ok['name']))}, "
                 f"{FXB_DUAL.stat().st_size / 2**20:.1f} MB" if dual_ok and FXB_DUAL.exists() else "빌드 실패 (로그: `bench_logs/20_build_fxb_dual*.log`)"), ""]
        rows = [("1장", tp1), ("2장 DP2", tpd), ("2장 TP2", tpt)]
        concs = sorted({int(c) for _, d in rows for c in d}, key=int)
        if concs:
            L += ["### 동시 요청 처리량 (`throughput_bench.py`, 프롬프트 128토큰, 요청당 256토큰 생성)", "",
                  "| 구성 | " + " | ".join(f"동시 {c}" for c in concs) + " |", "|---|" + "---|" * len(concs)]
            for label, d in rows:
                if d:
                    L.append(f"| {label} | " + " | ".join(f"{d[str(c)]['tok_s']:.1f} tok/s" if str(c) in d else "-" for c in concs) + " |")
            L.append("")
        cmp2, smk2 = read_log("23_compare_eval_dual"), read_log("21_npu_smoke_dual")
        m2, l2 = re.search(r"MATCHES_CPU:\s+(True|False)", smk2), re.search(r"loaded in\s+([\d.]+)s", smk2)
        if smk2.strip():
            L += [f"### TP2 정확도", "", f"- 로드 {l2.group(1) + 's' if l2 else '실패'}, CPU 스모크 일치 {m2.group(1) if m2 else '미측정'}", ""]
        if cmp2.strip():
            L += ["```text", *cmp2.strip().splitlines(), "```", ""]
        txt = "\n".join(l for l in read_log("24_cpu_text_check_dual").splitlines() if not l.startswith(("[transformers]", "loaded", "FA8")))
        if txt.strip():
            L += ["CPU teacher-forcing (TP2):", "", "```text", *txt.strip().splitlines(), "```", ""]
        if pre2 or dec2 or preD or decD:
            L += ["### 요청 1개 지연: 1장 vs DP2 vs TP2", "",
                  "DP2는 요청 하나를 카드 한 장이 처리하므로 1장과 같아야 합니다 (`prefill_bench_dp2.json`, `decode_bench_dp2.json`로 확인).", "",
                  "| 항목 | 1장 | 2장 DP2 | 2장 TP2 |", "|---|---|---|---|"]
            cell = lambda d, k, f, u: f"{d[k][f]:.1f} {u}" if k in d else "-"
            for k in pre:
                L.append(f"| 프리필 {pre[k].get('prompt_tokens', k)}토큰 (중앙값) | {pre[k]['median_ms']:.1f} ms | "
                         f"{cell(preD, k, 'median_ms', 'ms')} | {cell(pre2, k, 'median_ms', 'ms')} |")
            for k in dec:
                L.append(f"| 디코드, 프롬프트 {k}토큰 | {dec[k]['decode_tok_s']:.1f} tok/s | "
                         f"{cell(decD, k, 'decode_tok_s', 'tok/s')} | {cell(dec2, k, 'decode_tok_s', 'tok/s')} |")
            L.append("")
    nf_cmp, nf_chk, probe = read_log("32_compare_eval_noconvfix"), read_log("33_cpu_text_check_noconvfix"), read_log("34_cpu_state_probe")
    if nf_cmp.strip() or probe.strip():
        L += ["## 추가: conv 수정 없이 빌드한 FXB (qwen36_fp8와 같은 커널)", "",
              "9B에서 찾은 2026.4 `gdn_prefill` conv 스냅샷 버그가 27B에도 있는지 보기 위해, `GDN_CONV_FIX=0`으로 따로 빌드해 같은 프롬프트로 비교했습니다.", ""]
        if nf_cmp.strip():
            L += ["```text", *nf_cmp.strip().splitlines(), "```", ""]
        txt = "\n".join(l for l in nf_chk.splitlines() if not l.startswith(("[transformers]", "loaded", "FA8")))
        if txt.strip():
            L += ["CPU teacher-forcing (conv 수정 없음):", "", "```text", *txt.strip().splitlines(), "```", ""]
        txt = "\n".join(l for l in probe.splitlines() if not l.startswith(("[transformers]", "loaded")))
        if txt.strip():
            L += ["CPU 상태 실험 (`cpu_state_probe.py`: 프리필 직후 conv 상태를 0으로 만들면 위 출력이 재현되는지):", "",
                  "```text", *txt.strip().splitlines(), "```", ""]
    L += ["## 로그 경로", "",
          "- 전체 로그: `qwen38_27b_fp8/bench_logs/` (`master.log`, `summary.json`, `eval_npu.json`, `eval_cpu.json`, `prefill_bench.json`, `decode_bench.json`)",
          f"- 모델 작업 폴더: `{WORK}`, FXB: `{FXB}`", ""]
    (ROOT / "RESULTS.md").write_text("\n".join(L), encoding="utf-8")


def main():
    LOGS.mkdir(exist_ok=True)
    if "--render-only" in sys.argv:
        render_results(json.loads((LOGS / "summary.json").read_text())); return
    dual_only = "--dual-only" in sys.argv
    if not dual_only:
        (LOGS / "master.log").write_text("", encoding="utf-8")
    for d in (RAW, OFF, FP8):
        d.mkdir(parents=True, exist_ok=True)
    threads = os.environ.get("CPU_THREADS", "20")
    cpu_env = {"HF_HOME": str(WORK / "hfhome"), "HF_HUB_DISABLE_XET": "1", "OMP_NUM_THREADS": threads}
    npu_env = {"PATH": f"{ENV}/bin:{os.environ.get('PATH', '')}", "FURIOSA_ENV": str(ENV), "HF_HOME": str(WORK / "hfhome"), "NPU_DEVICES": ONE_CARD}
    force = "--force" in sys.argv
    verify = [PY, "-I", str(ROOT / "verify_shards.py"), str(RAW), str(OFF), str(WORK / "sha256.json"), str(SHA256)]
    H = 3600
    pre_build = [
        ("01_download_bf16", [PY, "-I", str(ROOT / "download.py"), "bf16", str(RAW)], WORK, cpu_env, 4 * H),
        ("01b_download_fp8", [PY, "-I", str(ROOT / "download.py"), "fp8", str(OFF)], WORK, cpu_env, 3 * H),
        ("02_verify_shards", verify, WORK, cpu_env, H),
        ("03_prep_fp8", [PY, "-I", str(ROOT / "prep_fp8.py"), str(OFF), str(FP8)], WORK, cpu_env, H),
        ("04_quant_check", [PY, "-I", str(ROOT / "quant_check.py"), str(RAW), str(OFF)], WORK, cpu_env, 2 * H),
        ("05_check_fp8", [PY, "-I", str(ROOT / "check_fp8.py"), str(RAW), str(FP8)], WORK, cpu_env, 600),
        ("06_cpu_smoke", [PY, "-I", str(ROOT / "cpu_smoke.py"), str(RAW), str(FP8), "48"], WORK, cpu_env, 2 * H),
        ("07_fxb_dry_run", [str(NPU_DIR / "build_fxb.sh"), str(WORK / "dry.fxb"), str(CACHE)], NPU_DIR, {**npu_env, "DRY_RUN": "1", "FORCE_COMPILE": "1"}, 900),
    ]
    post_build = [
        ("09_npu_smoke", [PY, "-u", str(NPU_DIR / "npu_smoke.py"), str(FP8), str(FXB), str(LOGS / "06_cpu_smoke.log")], NPU_DIR, npu_env, 1800),
        ("10_npu_eval", [PY, "-u", str(NPU_DIR / "npu_eval.py"), str(FP8), str(FXB), str(LOGS / "eval_npu.json")], NPU_DIR, npu_env, 1800),
        ("11_cpu_ref", [PY, "-u", str(NPU_DIR / "cpu_ref.py"), str(FP8), str(LOGS / "eval_cpu.json")], NPU_DIR, cpu_env, 3 * H),
        ("12_compare_eval", [PY, "-u", str(NPU_DIR / "compare_eval.py"), str(LOGS / "eval_npu.json"), str(LOGS / "eval_cpu.json")], NPU_DIR, {}, 300),
        ("12b_cpu_text_check", [PY, "-u", str(NPU_DIR / "cpu_text_check.py"), str(FP8), str(LOGS / "eval_npu.json")], NPU_DIR, cpu_env, 3 * H),
        ("13_prefill_bench", [PY, "-u", str(NPU_DIR / "prefill_bench.py"), str(FP8), str(FXB), str(LOGS / "prefill_bench.json")], NPU_DIR, npu_env, 1800),
        ("14_decode_bench", [PY, "-u", str(NPU_DIR / "decode_bench.py"), str(FP8), str(FXB), str(LOGS / "decode_bench.json")], NPU_DIR, npu_env, H),
        ("15_npu_eval_long", [PY, "-u", str(NPU_DIR / "npu_eval.py"), str(FP8), str(FXB), str(LOGS / "eval_npu_long.json")], NPU_DIR, {**npu_env, "EVAL_SET": "long"}, 1800),
        ("16_cpu_text_check_long", [PY, "-u", str(NPU_DIR / "cpu_text_check.py"), str(FP8), str(LOGS / "eval_npu_long.json")], NPU_DIR, {**cpu_env, "EVAL_SET": "long"}, 4 * H),
    ]
    dp = [
        ("17_throughput_1card", [PY, "-u", str(NPU_DIR / "throughput_bench.py"), str(FP8), str(FXB), str(LOGS / "throughput_1card.json")], NPU_DIR, npu_env, 2 * H),
        ("18_throughput_dp2", [PY, "-u", str(NPU_DIR / "throughput_bench.py"), str(FP8), str(FXB), str(LOGS / "throughput_dp2.json")], NPU_DIR, {**npu_env, "NPU_DEVICES": TWO_CARDS}, 2 * H),
        # One request runs on one replica, so these should equal the 1-card numbers; measured to confirm.
        ("18b_prefill_bench_dp2", [PY, "-u", str(NPU_DIR / "prefill_bench.py"), str(FP8), str(FXB), str(LOGS / "prefill_bench_dp2.json")], NPU_DIR, {**npu_env, "NPU_DEVICES": TWO_CARDS}, 1800),
        ("18c_decode_bench_dp2", [PY, "-u", str(NPU_DIR / "decode_bench.py"), str(FP8), str(FXB), str(LOGS / "decode_bench_dp2.json")], NPU_DIR, {**npu_env, "NPU_DEVICES": TWO_CARDS}, H),
    ]
    dual_env = {**npu_env, "NPU_DEVICES": TWO_CARDS}
    dual = [
        ("21_npu_smoke_dual", [PY, "-u", str(NPU_DIR / "npu_smoke.py"), str(FP8), str(FXB_DUAL), str(LOGS / "06_cpu_smoke.log")], NPU_DIR, dual_env, 1800),
        ("22_npu_eval_dual", [PY, "-u", str(NPU_DIR / "npu_eval.py"), str(FP8), str(FXB_DUAL), str(LOGS / "eval_npu_dual.json")], NPU_DIR, dual_env, 1800),
        ("23_compare_eval_dual", [PY, "-u", str(NPU_DIR / "compare_eval.py"), str(LOGS / "eval_npu_dual.json"), str(LOGS / "eval_cpu.json")], NPU_DIR, {}, 300),
        ("24_cpu_text_check_dual", [PY, "-u", str(NPU_DIR / "cpu_text_check.py"), str(FP8), str(LOGS / "eval_npu_dual.json")], NPU_DIR, cpu_env, 3 * H),
        ("25_prefill_bench_dual", [PY, "-u", str(NPU_DIR / "prefill_bench.py"), str(FP8), str(FXB_DUAL), str(LOGS / "prefill_bench_dual.json")], NPU_DIR, dual_env, 1800),
        ("26_decode_bench_dual", [PY, "-u", str(NPU_DIR / "decode_bench.py"), str(FP8), str(FXB_DUAL), str(LOGS / "decode_bench_dual.json")], NPU_DIR, dual_env, H),
        ("27_throughput_tp2", [PY, "-u", str(NPU_DIR / "throughput_bench.py"), str(FP8), str(FXB_DUAL), str(LOGS / "throughput_tp2.json")], NPU_DIR, dual_env, 2 * H),
    ]
    extra = [
        ("30_build_fxb_noconvfix", [str(NPU_DIR / "build_fxb.sh"), str(FXB_NOFIX), str(CACHE)], NPU_DIR, {**npu_env, "GDN_CONV_FIX": "0", "GDN_SNAP_F32": "1"}, 5 * H),
        ("31_npu_eval_noconvfix", [PY, "-u", str(NPU_DIR / "npu_eval.py"), str(FP8), str(FXB_NOFIX), str(LOGS / "eval_npu_noconvfix.json")], NPU_DIR, npu_env, 1800),
        ("32_compare_eval_noconvfix", [PY, "-u", str(NPU_DIR / "compare_eval.py"), str(LOGS / "eval_npu_noconvfix.json"), str(LOGS / "eval_cpu.json")], NPU_DIR, {}, 300),
        ("33_cpu_text_check_noconvfix", [PY, "-u", str(NPU_DIR / "cpu_text_check.py"), str(FP8), str(LOGS / "eval_npu_noconvfix.json")], NPU_DIR, cpu_env, 3 * H),
        ("34_cpu_state_probe", [PY, "-u", str(NPU_DIR / "cpu_state_probe.py"), str(FP8)], NPU_DIR, cpu_env, 3 * H),
    ]
    summary = []

    def save():
        (LOGS / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        render_results(summary)

    def run_dual():
        built2 = False
        for i, (label, venv) in enumerate(DUAL_VARIANTS):
            name = "20_build_fxb_dual" + ("" if i == 0 else f"_fallback{i}")
            env = {**npu_env, **venv, **({"FORCE_COMPILE": "1"} if force or i else {})}
            r = run_step(name, [str(NPU_DIR / "build_fxb.sh"), str(FXB_DUAL), str(CACHE)], NPU_DIR, env, 6 * H)
            # A skipped build (FXB already there) keeps the label of the variant that built it.
            side = FXB_DUAL.with_name(FXB_DUAL.name + ".variant")
            skipped = r["rc"] == 0 and "\nskip " in "\n" + read_log(name)
            r["variant"] = side.read_text().strip() if skipped and side.is_file() else label
            if r["rc"] == 0 and not skipped:
                side.write_text(label + "\n")
            summary.append(r); save()
            if r["rc"] == 0 and FXB_DUAL.is_file() and FXB_DUAL.stat().st_size > 0:
                built2 = True; break
            if FXB_DUAL.exists() and r["rc"] != 0:
                FXB_DUAL.unlink()
        if built2:
            for name, cmd, cwd, env, timeout_s in dual:
                summary.append(run_step(name, cmd, cwd, env, timeout_s)); save()
        else:
            log_master("dual (tp16) build failed; skipping the TP2 steps")

    if "--bench-only" in sys.argv:
        steps = {st[0]: st for st in post_build + dp + dual if st[0] in BENCH_STEPS}
        summary[:] = json.loads((LOGS / "summary.json").read_text())
        log_master("--bench-only: rerunning " + ", ".join(n for n in BENCH_STEPS))
        for i, st in enumerate(summary):
            if st["name"] not in steps:
                continue
            wait_free_npu()
            r = run_step(*steps[st["name"]])
            after = npu_users()  # a process listed right after the step started while it ran or just after
            if after:
                log_master(f"after {st['name']}: other NPU users {after}")
            r["npu_users_after"] = after
            summary[i] = r; save()
        log_master("BENCH-ONLY DONE -> qwen38_27b_fp8/RESULTS.md written")
        return

    if dual_only:
        # Keep the other steps' results; drop the earlier TP2 entries and put the new ones where they were.
        old = json.loads((LOGS / "summary.json").read_text())
        is_tp2 = lambda s: s["name"][:3] in {f"{n}_" for n in range(20, 28)}
        at = next((i for i, s in enumerate(old) if is_tp2(s)), len(old))
        rest = [s for s in old[at:] if not is_tp2(s)]
        summary[:] = [s for s in old[:at] if not is_tp2(s)]
        log_master("--dual-only: rerunning the TP2 steps (20-27)")
        run_dual()
        summary.extend(rest); save()
        log_master("DUAL-ONLY DONE -> qwen38_27b_fp8/RESULTS.md written")
        return

    for name, cmd, cwd, env, timeout_s in pre_build:
        if name == "07_fxb_dry_run" and (FP8 / "config.json").is_file():
            # The build reads only fxb_config/config.json; it must be the config prep_fp8.py just wrote.
            (NPU_DIR / "fxb_config").mkdir(exist_ok=True)
            shutil.copy(FP8 / "config.json", NPU_DIR / "fxb_config" / "config.json")
        summary.append(run_step(name, cmd, cwd, env, timeout_s)); save()
    # Build with fallbacks. A failed variant leaves no .fxb; its compiled kernels stay in the cache for the next one.
    built = False
    for i, (label, venv) in enumerate(BUILD_VARIANTS):
        name = "08_build_fxb" + ("" if i == 0 else f"_fallback{i}")
        env = {**npu_env, **venv, **({"FORCE_COMPILE": "1"} if force or i else {})}
        r = run_step(name, [str(NPU_DIR / "build_fxb.sh"), str(FXB), str(CACHE)], NPU_DIR, env, 5 * H)
        r["variant"] = label; summary.append(r); save()
        if r["rc"] == 0 and FXB.is_file() and FXB.stat().st_size > 0:
            built = True; break
        if FXB.exists() and r["rc"] != 0:
            FXB.unlink()
    if not built:
        log_master("all build variants failed; NPU steps will fail")
    for name, cmd, cwd, env, timeout_s in post_build:
        summary.append(run_step(name, cmd, cwd, env, timeout_s)); save()
    if "--no-dual" not in sys.argv:
        for name, cmd, cwd, env, timeout_s in dp:
            summary.append(run_step(name, cmd, cwd, env, timeout_s)); save()
        run_dual()
    ok = next((s for s in summary if s["name"].startswith("08_build_fxb") and s["rc"] == 0), None)
    if "--no-extra" not in sys.argv and ok and ok.get("variant") == BUILD_VARIANTS[0][0]:
        for name, cmd, cwd, env, timeout_s in extra:
            summary.append(run_step(name, cmd, cwd, env, timeout_s)); save()
    save()
    log_master("ALL DONE -> qwen38_27b_fp8/RESULTS.md written")


if __name__ == "__main__":
    main()
