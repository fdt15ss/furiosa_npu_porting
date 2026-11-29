# Qwen3.5-9B FP8 양자화 및 Furiosa RNGD NPU 실측 결과

측정일: 2026-11-29. 모델: `Qwen/Qwen3.5-9B` (`c202236235762e1c871ad0ccb60c8ee5ba337b9a`).
환경: conda `porting` (Python 3.12, `furiosa-llm`/`furiosa-tcc 2026.5.0b3`, `furiosa-kernels 2026.4.0`), RNGD 1장(8 PE), 작업 디렉터리 `/root/.cache/qwen35_work`.

## 단계별 실행 요약

| 단계 | 상태 | 소요 시간 |
|---|---|---|
| `01_download` | 성공 | 0.2초 |
| `02_verify_shards` | 성공 | 3.5초 |
| `03_quant_fp8` | 성공 | 51.0초 |
| `04_make_config` | 성공 | 0.3초 |
| `05_check_fp8` | 성공 | 0.0초 |
| `06_cpu_smoke` | 성공 | 25.9초 |
| `07_fxb_dry_run` | 성공 | 4.4초 |
| `08_build_fxb` | 성공 | 건너뜀(기존 .fxb) |
| `09_npu_smoke` | 성공 | 10.2초 |
| `10_npu_eval` | 성공 | 12.2초 |
| `11_cpu_ref` | 성공 | 1.1분 (68.3s) |
| `12_compare_eval` | 완료, 불일치 2건 (exit=1) | 0.0초 |
| `12b_cpu_text_check` | 성공 | 29.3초 |
| `13_prefill_bench` | 성공 | 14.7초 |
| `14_decode_bench` | 성공 | 39.6초 |
| `15_npu_eval_long` | 성공 | 12.3초 |
| `16_cpu_text_check_long` | 성공 | 1.1분 (64.2s) |

## 양자화 및 CPU 검증

- 텐서 구성 (`check_fp8.py`): tensors 960 expected 960 missing 0 extra 0
- FP8 출력 크기: 11.9 GB
- BF16 대비 FP8 logits (`cpu_smoke.py`): cosine 0.9964352250099182 rmse 0.17186321318149567 top1 match True

## NPU 빌드 및 스모크 테스트

- FXB (`build_fxb.sh`, 256토큰 프리필): 크기 104.0 MB, 이번 실행 건너뜀(기존 .fxb) (빈 캐시 첫 빌드 시간은 README 참고)
- NPU 로드 시간 (`npu_smoke.py`): 6s
- CPU 스모크 문자열 일치 (`MATCHES_CPU`): True

## NPU vs CPU 토큰 비교 (`npu_eval.py` vs `cpu_ref.py`)

```text
code: prompt 28 tokens, NPU 25, CPU 25, same prefix 25, MATCH
korean: prompt 26 tokens, NPU 11, CPU 11, same prefix 11, MATCH
reason: prompt 37 tokens, NPU 64, CPU 64, same prefix 64, MATCH
long_200: prompt 203 tokens, NPU 5, CPU 5, same prefix 1, DIFF
  NPU: '11\n'
  CPU: '10<|im_end|>\n<|endoftext|>'
long_500: prompt 503 tokens, NPU 28, CPU 30, same prefix 3, DIFF
  NPU: 'The provided text repeatedly states the same sentence: "The quick brown fox jumps over the lazy dog near the quiet river bank."\n'
  CPU: 'The provided text consists of the sentence "The quick brown fox jumps over the lazy dog near the quiet river bank" repeated multiple times.<|im_end|>\n<|endoftex'
```

| 프롬프트 | 입력 토큰 | NPU 생성 토큰 (시간, tok/s) | CPU 생성 토큰 (시간) |
|---|---|---|---|
| `code` | 28 | 25 (0.30s, 82.1 tok/s) | 25 (8.3s) |
| `korean` | 26 | 11 (0.13s, 85.5 tok/s) | 11 (4.3s) |
| `reason` | 37 | 64 (0.70s, 90.8 tok/s) | 64 (18.9s) |
| `long_200` | 203 | 5 (0.09s, 53.7 tok/s) | 5 (5.1s) |
| `long_500` | 503 | 28 (0.35s, 78.9 tok/s) | 30 (14.7s) |

## CPU teacher-forcing 검사 (`cpu_text_check.py`, NPU 토큰의 CPU 순위와 로짓 차)

```text
code: 28 prompt tokens, 25 NPU tokens
  agree 25/25, largest gap 0.000
korean: 26 prompt tokens, 11 NPU tokens
  agree 11/11, largest gap 0.000
reason: 37 prompt tokens, 64 NPU tokens
  agree 64/64, largest gap 0.000
long_200: 203 prompt tokens, 5 NPU tokens
  pos 1: NPU '1' (rank 0), CPU top '0', gap 0.000 (CPU top logit 21.625)
  agree 4/5, largest gap 0.000
long_500: 503 prompt tokens, 28 NPU tokens
  pos 3: NPU ' repeatedly' (rank 1), CPU top ' consists', gap 0.125 (CPU top logit 24.375)
  agree 27/28, largest gap 0.125
```

## 긴 프롬프트 (`EVAL_SET=long`, 1,000·1,000·1,850토큰) CPU teacher-forcing 검사

```text
long_1k_code: 1000 prompt tokens, 64 NPU tokens
  pos 10: NPU ' tensor' (rank 0), CPU top ' specific', gap 0.000 (CPU top logit 20.875)
  agree 63/64, largest gap 0.000
long_1k_ko: 1000 prompt tokens, 58 NPU tokens
  pos 36: NPU '에' (rank 1), CPU top ' 약', gap 0.125 (CPU top logit 16.500)
  agree 57/58, largest gap 0.125
long_1850: 1850 prompt tokens, 64 NPU tokens
  pos 55: NPU ' an' (rank 2), CPU top ' a', gap 0.750 (CPU top logit 23.750)
  agree 63/64, largest gap 0.750
```

## 프리필 지연 (`prefill_bench.py`, 프리픽스 캐시 미사용)

| 목표 길이 | 실제 토큰 | 중앙값 (ms) | 최소 (ms) |
|---|---|---|---|
| 120 | 119 | 22.2 | 21.9 |
| 250 | 249 | 32.7 | 32.3 |
| 380 | 379 | 49.3 | 49.1 |
| 500 | 499 | 59.4 | 59.3 |
| 1000 | 999 | 112.4 | 111.3 |
| 1500 | 1499 | 166.0 | 164.3 |
| 1900 | 1899 | 209.1 | 208.9 |

## 디코드 처리량 (`decode_bench.py`, 배치 1, `ignore_eos`)

| 프롬프트 토큰 | 생성 토큰 | TTFT (ms) | 전체 (s) | 디코드 tok/s | 전체 tok/s |
|---|---|---|---|---|---|
| 128 | 256 | 24.4 | 2.81 | 91.4 | 91.0 |
| 512 | 256 | 60.3 | 2.85 | 91.5 | 89.9 |
| 1024 | 256 | 112.2 | 2.90 | 91.3 | 88.1 |

## 로그 경로

- 전체 로그: `qwen35_9b_fp8/bench_logs/` (`master.log`, `summary.json`, `eval_npu.json`, `eval_cpu.json`, `prefill_bench.json`, `decode_bench.json`)
- 모델 작업 폴더: `/root/.cache/qwen35_work`, FXB: `/root/kyeongbin/programming/furiosa_npu_porting/qwen35_9b_fp8/_fxb & compile/qwen35-9b-1card-sdk5-p256.fxb`
