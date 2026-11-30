# Qwen3.8-27B FP8 Furiosa RNGD NPU 실측 결과

측정일: 2026-11-30. 모델: `Qwen/Qwen3.8-27B` (`37561816e66b5b9153b1b64c10968c18c1e6f4a0`, CPU 기준), `Qwen/Qwen3.8-27B-FP8` (`c3a462cc3d38cf351f3b26cbd763469eeb74ef81`, NPU 실행).
환경: conda `porting` (Python 3.12, `furiosa-llm`/`furiosa-tcc 2026.5.0b3`, `furiosa-kernels 2026.4.0`), RNGD 2장(장당 8 PE, 1장 측정은 `npu:4`, 2장 측정은 `npu:4,npu:5`), 작업 디렉터리 `/root/.cache/qwen38_work`.

## 단계별 실행 요약

| 단계 | 상태 | 소요 시간 |
|---|---|---|
| `01_download_bf16` | 성공 | 7.4분 (446.1s) |
| `01b_download_fp8` | 성공 | 6.1분 (365.9s) |
| `02_verify_shards` | 성공 | 13.7초 |
| `03_prep_fp8` | 성공 | 1.0초 |
| `04_quant_check` | 성공 | 2.8분 (170.4s) |
| `05_check_fp8` | 성공 | 0.0초 |
| `06_cpu_smoke` | 성공 | 1.1분 (65.3s) |
| `07_fxb_dry_run` | 성공 | 4.4초 |
| `08_build_fxb` | 성공 — f32 스냅샷 + conv 수정 | 29.8분 (1789.5s) |
| `09_npu_smoke` | 성공 | 14.3초 |
| `10_npu_eval` | 성공 | 17.3초 |
| `11_cpu_ref` | 성공 | 2.9분 (172.7s) |
| `12_compare_eval` | 완료, 불일치 1건 (exit=1) | 0.0초 |
| `12b_cpu_text_check` | 성공 | 1.2분 (72.1s) |
| `13_prefill_bench` | 성공 | 24.8초 |
| `14_decode_bench` | 성공 | 1.5분 (90.8s) |
| `15_npu_eval_long` | 성공 | 20.2초 |
| `16_cpu_text_check_long` | 성공 | 2.8분 (167.6s) |
| `17_throughput_1card` | 성공 | 2.1분 (123.8s) |
| `18_throughput_dp2` | 성공 | 1.7분 (101.9s) |
| `20_build_fxb_dual` | 성공 — 2장 tp16, bf16 스냅샷 + conv 수정, 토큰 분할 없음 | 건너뜀(기존 .fxb) |
| `21_npu_smoke_dual` | 성공 | 14.4초 |
| `22_npu_eval_dual` | 성공 | 16.4초 |
| `23_compare_eval_dual` | 성공 | 0.0초 |
| `24_cpu_text_check_dual` | 성공 | 1.3분 (75.2s) |
| `25_prefill_bench_dual` | 성공 | 22.8초 |
| `26_decode_bench_dual` | 성공 | 1.0분 (61.9s) |
| `27_throughput_tp2` | 성공 | 1.6분 (97.9s) |
| `30_build_fxb_noconvfix` | 성공 | 10.3분 (617.7s) |
| `31_npu_eval_noconvfix` | 성공 | 17.3초 |
| `32_compare_eval_noconvfix` | 실패 (exit=1) | 실패/미측정 |
| `33_cpu_text_check_noconvfix` | 성공 | 1.2분 (69.9s) |
| `34_cpu_state_probe` | 성공 | 3.3분 (196.7s) |

## 체크포인트와 양자화 검증

- SHA256 (`verify_shards.py`): reference huggingface api checked 84 bad []
- NPU용 폴더 (`prep_fp8.py`, 공식 FP8에서 `mtp.*` 제거): kept 1584 dropped mtp 22 f32->bf16 0 size GB 30.4 quant {'activation_scheme': 'dynamic', 'fmt': 'e4m3', 'quant_method': 'fp8', 'weight_block_size': [128, 128]} not_convert 882
- 텐서 구성 (`check_fp8.py`, BF16 원본 기준): tensors 1584 expected 1584 missing 0 extra 0, 크기 30.4 GB
- 공식 FP8과 같은 규칙(qwen35_9b_fp8 `quant_fp8.py`)으로 BF16을 다시 양자화해 비교 (`quant_check.py`):
  - `official fp8 (no mtp) 400 rule 400 only official [] only rule []`
  - `compared 400 tensors: scale match 100.0000%, fp8 byte match 98.4085%, rel err ours 0.02647 official 0.02652`
- BF16 대비 공식 FP8 logits (`cpu_smoke.py`): cosine 0.9957115650177002 rmse 0.18369287252426147 top1 match True

## NPU 빌드 및 스모크 테스트

- FXB (`build_fxb.sh`, 256토큰 프리필): 크기 107.9 MB, 사용한 변형: f32 스냅샷 + conv 수정, 이번 실행 29.8분 (1789.5s)
- NPU 로드 시간 (`npu_smoke.py`): 9s
- CPU 스모크 문자열 일치 (`MATCHES_CPU`): True

## NPU vs CPU 토큰 비교 (`npu_eval.py` vs `cpu_ref.py`)

```text
code: prompt 28 tokens, NPU 25, CPU 25, same prefix 25, MATCH
korean: prompt 26 tokens, NPU 11, CPU 11, same prefix 11, MATCH
reason: prompt 37 tokens, NPU 64, CPU 64, same prefix 12, DIFF
  NPU: 'To find the average speed of the train, we use the formula:\n\n$$ \\text{Average Speed} = \\frac{\\text{Total Distance}}{\\text{Total Time}} $$\n\n**Given:**\n*   Total '
  CPU: 'To find the average speed of the train, we use the standard formula for speed:\n\n$$ \\text{Average Speed} = \\frac{\\text{Total Distance}}{\\text{Total Time}} $$\n\n**'
long_200: prompt 203 tokens, NPU 5, CPU 5, same prefix 5, MATCH
long_500: prompt 503 tokens, NPU 30, CPU 30, same prefix 30, MATCH
```

| 프롬프트 | 입력 토큰 | NPU 생성 토큰 (시간, tok/s) | CPU 생성 토큰 (시간) |
|---|---|---|---|
| `code` | 28 | 25 (0.78s, 31.9 tok/s) | 25 (20.5s) |
| `korean` | 26 | 11 (0.35s, 31.3 tok/s) | 11 (15.8s) |
| `reason` | 37 | 64 (1.85s, 34.6 tok/s) | 64 (48.0s) |
| `long_200` | 203 | 5 (0.22s, 22.9 tok/s) | 5 (11.1s) |
| `long_500` | 503 | 30 (1.00s, 30.1 tok/s) | 30 (35.9s) |

## CPU teacher-forcing 검사 (`cpu_text_check.py`, NPU 토큰의 CPU 순위와 로짓 차)

```text
code: 28 prompt tokens, 25 NPU tokens
  agree 25/25, largest gap 0.000
korean: 26 prompt tokens, 11 NPU tokens
  agree 11/11, largest gap 0.000
reason: 37 prompt tokens, 64 NPU tokens
  pos 12: NPU ' formula' (rank 1), CPU top ' standard', gap 0.125 (CPU top logit 25.000)
  agree 63/64, largest gap 0.125
long_200: 203 prompt tokens, 5 NPU tokens
  agree 5/5, largest gap 0.000
long_500: 503 prompt tokens, 30 NPU tokens
  agree 30/30, largest gap 0.000
```

## 긴 프롬프트 (`EVAL_SET=long`, 1,000·1,000·1,850토큰) CPU teacher-forcing 검사

```text
long_1k_code: 1000 prompt tokens, 64 NPU tokens
  pos 9: NPU ' ret' (rank 1), CPU top ' converts', gap 0.125 (CPU top logit 21.625)
  pos 55: NPU ' to' (rank 1), CPU top ' because', gap 0.250 (CPU top logit 25.375)
  agree 62/64, largest gap 0.250
long_1k_ko: 1000 prompt tokens, 61 NPU tokens
  pos 34: NPU '프레' (rank 0), CPU top '동', gap 0.000 (CPU top logit 18.375)
  agree 60/61, largest gap 0.000
long_1850: 1850 prompt tokens, 64 NPU tokens
  agree 64/64, largest gap 0.000
```

## 프리필 지연 (`prefill_bench.py`, 프리픽스 캐시 미사용)

| 목표 길이 | 실제 토큰 | 중앙값 (ms) | 최소 (ms) |
|---|---|---|---|
| 120 | 119 | 63.2 | 63.1 |
| 250 | 249 | 83.6 | 82.6 |
| 380 | 379 | 142.6 | 142.5 |
| 500 | 499 | 163.2 | 163.1 |
| 1000 | 999 | 320.8 | 320.0 |
| 1500 | 1499 | 477.4 | 474.4 |
| 1900 | 1899 | 614.9 | 614.6 |

## 디코드 처리량 (`decode_bench.py`, 배치 1, `ignore_eos`)

| 프롬프트 토큰 | 생성 토큰 | TTFT (ms) | 전체 (s) | 디코드 tok/s | 전체 tok/s |
|---|---|---|---|---|---|
| 128 | 256 | 66.7 | 7.38 | 34.9 | 34.7 |
| 512 | 256 | 164.6 | 7.49 | 34.8 | 34.2 |
| 1024 | 256 | 322.7 | 7.67 | 34.7 | 33.4 |

## 카드 2장 구성

- 데이터 병렬(DP2): 1장용 FXB를 `npu:4,npu:5`에 하나씩 올림 (복제본 2개). 요청 1개는 카드 1장이 처리하므로 지연은 1장과 같습니다.
- 텐서 병렬(TP2): `DUAL=1`로 빌드한 16 PE FXB (공식 4칩 커널을 2칩으로 바꾸고 토큰 분할 커널은 쓰지 않음)를 두 장에 걸쳐 하나로 올림. 빌드: 2장 tp16, bf16 스냅샷 + conv 수정, 토큰 분할 없음, 건너뜀(기존 .fxb), 187.2 MB

### 동시 요청 처리량 (`throughput_bench.py`, 프롬프트 128토큰, 요청당 256토큰 생성)

| 구성 | 동시 1 | 동시 2 | 동시 4 | 동시 8 |
|---|---|---|---|---|
| 1장 | 34.7 tok/s | 41.8 tok/s | 76.3 tok/s | 131.6 tok/s |
| 2장 DP2 | 34.8 tok/s | 70.0 tok/s | 84.1 tok/s | 154.1 tok/s |
| 2장 TP2 | 55.3 tok/s | 54.8 tok/s | 97.4 tok/s | 161.0 tok/s |

### TP2 정확도

- 로드 9s, CPU 스모크 일치 True

```text
code: prompt 28 tokens, NPU 25, CPU 25, same prefix 25, MATCH
korean: prompt 26 tokens, NPU 11, CPU 11, same prefix 11, MATCH
reason: prompt 37 tokens, NPU 64, CPU 64, same prefix 64, MATCH
long_200: prompt 203 tokens, NPU 5, CPU 5, same prefix 5, MATCH
long_500: prompt 503 tokens, NPU 30, CPU 30, same prefix 30, MATCH
```

CPU teacher-forcing (TP2):

```text
code: 28 prompt tokens, 25 NPU tokens
  agree 25/25, largest gap 0.000
korean: 26 prompt tokens, 11 NPU tokens
  agree 11/11, largest gap 0.000
reason: 37 prompt tokens, 64 NPU tokens
  agree 64/64, largest gap 0.000
long_200: 203 prompt tokens, 5 NPU tokens
  agree 5/5, largest gap 0.000
long_500: 503 prompt tokens, 30 NPU tokens
  agree 30/30, largest gap 0.000
```

### 요청 1개 지연: 1장 vs DP2 vs TP2

DP2는 요청 하나를 카드 한 장이 처리하므로 1장과 같아야 합니다 (`prefill_bench_dp2.json`, `decode_bench_dp2.json`로 확인).

| 항목 | 1장 | 2장 DP2 | 2장 TP2 |
|---|---|---|---|
| 프리필 119토큰 (중앙값) | 63.2 ms | 64.3 ms | 44.9 ms |
| 프리필 249토큰 (중앙값) | 83.6 ms | 85.2 ms | 69.3 ms |
| 프리필 379토큰 (중앙값) | 142.6 ms | 143.7 ms | 110.1 ms |
| 프리필 499토큰 (중앙값) | 163.2 ms | 164.0 ms | 135.1 ms |
| 프리필 999토큰 (중앙값) | 320.8 ms | 321.8 ms | 265.8 ms |
| 프리필 1499토큰 (중앙값) | 477.4 ms | 477.5 ms | 395.4 ms |
| 프리필 1899토큰 (중앙값) | 614.9 ms | 614.5 ms | 502.5 ms |
| 디코드, 프롬프트 128토큰 | 34.9 tok/s | 34.8 tok/s | 55.9 tok/s |
| 디코드, 프롬프트 512토큰 | 34.8 tok/s | 34.9 tok/s | 55.9 tok/s |
| 디코드, 프롬프트 1024토큰 | 34.7 tok/s | 34.9 tok/s | 55.8 tok/s |

## 추가: conv 수정 없이 빌드한 FXB (qwen36_fp8와 같은 커널)

9B에서 찾은 2026.4 `gdn_prefill` conv 스냅샷 버그가 27B에도 있는지 보기 위해, `GDN_CONV_FIX=0`으로 따로 빌드해 같은 프롬프트로 비교했습니다.

```text
code: prompt 28 tokens, NPU 25, CPU 25, same prefix 25, MATCH
korean: prompt 26 tokens, NPU 11, CPU 11, same prefix 11, MATCH
reason: prompt 37 tokens, NPU 64, CPU 64, same prefix 12, DIFF
  NPU: 'To find the average speed of the train, we use the formula:\n\n$$ \\text{Average Speed} = \\frac{\\text{Total Distance}}{\\text{Total Time}} $$\n\n**Given:**\n*   Total '
  CPU: 'To find the average speed of the train, we use the standard formula for speed:\n\n$$ \\text{Average Speed} = \\frac{\\text{Total Distance}}{\\text{Total Time}} $$\n\n**'
long_200: prompt 203 tokens, NPU 5, CPU 5, same prefix 5, MATCH
long_500: prompt 503 tokens, NPU 30, CPU 30, same prefix 30, MATCH
```

CPU teacher-forcing (conv 수정 없음):

```text
code: 28 prompt tokens, 25 NPU tokens
  agree 25/25, largest gap 0.000
korean: 26 prompt tokens, 11 NPU tokens
  agree 11/11, largest gap 0.000
reason: 37 prompt tokens, 64 NPU tokens
  pos 12: NPU ' formula' (rank 1), CPU top ' standard', gap 0.125 (CPU top logit 25.000)
  agree 63/64, largest gap 0.125
long_200: 203 prompt tokens, 5 NPU tokens
  agree 5/5, largest gap 0.000
long_500: 503 prompt tokens, 30 NPU tokens
  agree 30/30, largest gap 0.000
```

CPU 상태 실험 (`cpu_state_probe.py`: 프리필 직후 conv 상태를 0으로 만들면 위 출력이 재현되는지):

```text
/root/miniconda3/envs/porting/lib/python3.12/site-packages/torch/nn/modules/module.py:1787: FutureWarning: `past_key_values` is deprecated and will be removed in version 5.40.0 for `Qwen3_5ForCausalLM.forward`. Use `cache` instead.
  return forward_call(*args, **kwargs)
code      none      [71093, 12305, 198, 727, 9637, 3773, 1104] '```python\ndef reverse_string(s'
code      ssm_bf16  [71093, 12305, 198, 727, 9637, 3773, 1104] '```python\ndef reverse_string(s'
code      conv_zero [71093, 12305, 198, 727, 9637, 3773, 1104] '```python\ndef reverse_string(s'
korean    none      [178031, 148928, 154735, 159951, 16072, 159301, 151396] '대한민국의 수도는 서울입니다'
korean    ssm_bf16  [178031, 148928, 154735, 159951, 16072, 159301, 151396] '대한민국의 수도는 서울입니다'
korean    conv_zero [178031, 148928, 154735, 159951, 16072, 159301, 151396] '대한민국의 수도는 서울입니다'
reason    none      [1206, 1423, 279, 5289, 4478, 314, 279] 'To find the average speed of the'
reason    ssm_bf16  [1206, 1423, 279, 5289, 4478, 314, 279] 'To find the average speed of the'
reason    conv_zero [1206, 1423, 279, 5289, 4478, 314, 279] 'To find the average speed of the'
long_200  none      [16, 17, 248046, 198, 248044, 248045, 248045] '12<|im_end|>\n<|endoftext|><|im_start|><|im_start|>'
long_200  ssm_bf16  [16, 17, 248046, 198, 248044, 248045, 248045] '12<|im_end|>\n<|endoftext|><|im_start|><|im_start|>'
long_200  conv_zero [16, 17, 248046, 198, 248044, 248045, 248045] '12<|im_end|>\n<|endoftext|><|im_start|><|im_start|>'
long_500  none      [760, 1414, 16661, 314, 279, 11316, 328] 'The text consists of the sentence "'
long_500  ssm_bf16  [760, 1414, 16661, 314, 279, 11316, 328] 'The text consists of the sentence "'
long_500  conv_zero [760, 1414, 16661, 314, 279, 11316, 328] 'The text consists of the sentence "'
```

## 로그 경로

- 전체 로그: `qwen38_27b_fp8/bench_logs/` (`master.log`, `summary.json`, `eval_npu.json`, `eval_cpu.json`, `prefill_bench.json`, `decode_bench.json`)
- 모델 작업 폴더: `/root/.cache/qwen38_work`, FXB: `/root/kyeongbin/programming/furiosa_npu_porting/qwen38_27b_fp8/_fxb & compile/qwen38-27b-1card-sdk5-p256.fxb`
