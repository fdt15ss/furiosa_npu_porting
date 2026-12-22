# Qwen3.5-9B를 RNGD 1장에서 FP8로 실행

`Qwen/Qwen3.5-9B`(BF16)를 블록 FP8로 바꾸고, RNGD 카드 1장(8 PE)에서 텍스트 추론과 벤치마크를 실행하는 절차입니다. [qwen36_fp8](../qwen36_fp8/README.md)(Qwen3.6-27B)의 방식을 그대로 따르고, 9B에서 새로 생긴 문제 3개를 추가로 고쳤습니다.

**현재 상태 (2026-11-29):** 짧은 프롬프트 5개 중 3개가 CPU와 토큰까지 같습니다. 나머지 2개도 NPU가 고른 토큰은 모두 CPU의 1·2위였고, 로짓 차는 0.000(CPU에서도 동점)과 0.125입니다. 1,000~1,850토큰 프롬프트 3개에서는 NPU 토큰 186개 중 183개가 CPU 1위와 같았고, 최대 로짓 차는 0.75입니다. 생성 속도는 약 91 토큰/초(배치 1), 1,000토큰 프리필은 112 ms입니다. 비공식 패치와 베타 SDK를 쓰는 구성이고, 텍스트만 시험했습니다.

## 한눈에 보기

| 항목 | 값 |
|---|---|
| FP8 크기, BF16 대비 logits 코사인 | 11.9 GB, 0.9964 |
| FXB 크기, NPU 로드 | 104 MB, 6초 |
| 생성 속도 (배치 1) | 91 tok/s |
| 프리필 999토큰 / 1,899토큰 | 112 ms / 209 ms |
| 짧은 프롬프트 5개 CPU 일치 | 3개 (나머지는 동점·로짓 차 0.125) |
| 긴 프롬프트 3개 CPU 1위 일치 | 183/186 토큰, 최대 로짓 차 0.75 |

27B 포팅 위에 더한 수정 3가지 ([자세히](#27b에서-바꾼-점)):

1. **9B 설정 주입:** SDK에 9B 항목이 없어 27B FP8 커널로 가므로, 빌드 프로세스 안에서 커널용 hf_config를 9B 것으로 바꿉니다.
2. **`gdn_prefill` 컴파일 우회:** 9B 크기에서는 F32 청크 스냅샷이 컴파일되지 않아, 스냅샷만 BF16으로 두고 루프 뒤에 F32로 바꿉니다.
3. **conv 캐시 버그 수정:** 오른쪽 패딩된 프롬프트에서 첫 디코드가 0인 conv 상태를 받던 문제를 고쳤습니다. 수정 전에는 5개 모두 CPU와 달랐습니다.

## 대상 모델

- 모델: `Qwen/Qwen3.5-9B`, 커밋 `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, Apache-2.0
- 구조: `Qwen3_5ForConditionalGeneration`. Gated DeltaNet 24층 + full attention 8층, hidden 4096, 비전 인코더 27층
- 27B와 다른 점: hidden 5120 → 4096, 층 64 → 32, 값 헤드 48 → 32, q 헤드 24 → 16. 텐서 이름 패턴은 27B와 완전히 같습니다(9B에만 있는 패턴 0개).

## 실행

conda 환경 `porting`(Python 3.12) 하나로 양자화, CPU 비교, 빌드, NPU 실행을 모두 합니다.

```bash
/root/miniconda3/bin/conda create -y -n porting --override-channels -c conda-forge python=3.12
/root/miniconda3/envs/porting/bin/pip install "furiosa-llm==2026.5.0b3" "furiosa-tcc==2026.5.0b3" "furiosa-kernels==2026.4.0" cbor2 --extra-index-url https://download.pytorch.org/whl/cpu
```

```bash
./run.sh              # 다운로드 → FP8 → CPU 검증 → FXB 빌드 → NPU 평가 → 벤치마크 → RESULTS.md
./run.sh --force      # FXB가 있어도 다시 빌드
./run.sh --render-only
```

작업 폴더는 `/root/.cache/qwen35_work`(`QWEN35_WORK`로 변경)이고 약 31 GB를 씁니다(원본 19 GB, FP8 11.9 GB). qwen36_fp8과 같이 FXB와 컴파일 캐시는 `_fxb & compile/`에 둡니다.

| 파일 | 내용 | git |
|---|---|---|
| `_fxb & compile/qwen35-9b-1card-sdk5-p256.fxb` | 최종 FXB (104 MB, conv 수정 포함) | 제외 (`*.fxb`) |
| `_fxb & compile/compile-cache-sdk5/` | 컴파일러 캐시 (57 MB). 있으면 재빌드 약 9분 | 제외 |
| `_fxb & compile/sha256.json` | 원본 4개 파일의 SHA256 | 포함 |

이 폴더가 있으면 `build_fxb.sh`와 `run.sh`가 기본으로 씁니다. FXB가 이미 있으면 빌드를 건너뜁니다. NPU 스크립트는 기본으로 첫 번째 카드 1장을 씁니다(`NPU_DEVICES=npu:5`처럼 지정 가능). `devices`를 주지 않으면 furiosa-llm이 보이는 카드마다 복제본을 올리므로 1장 측정이 아니게 됩니다.

| 순서 | 파일 | 하는 일 |
|---|---|---|
| 1 | `download.py` | 커밋을 고정해 다운로드 (HTTP, 2분 52초) |
| 2 | `verify_shards.py` | 4개 파일 SHA256 검증 (`_fxb & compile/sha256.json`) |
| 3 | `quant_fp8.py` | FP8 변환, `mtp.*` 제거, F32 텐서를 BF16으로 |
| 4 | `make_config.py` | 공식 27B FP8 스키마의 `quantization_config` 삽입 |
| 5 | `check_fp8.py` | 텐서 구성과 형식 확인 |
| 6 | `cpu_smoke.py` | BF16과 FP8의 logits 비교, 문장 생성 |
| 7-8 | `npu/build_fxb.sh` | 패치한 `fxb build` (드라이런, 실제 빌드) |
| 9-12b | `npu/npu_smoke.py`, `npu_eval.py`, `cpu_ref.py`, `compare_eval.py`, `cpu_text_check.py` | NPU와 CPU의 토큰 비교 |
| 13-14 | `npu/prefill_bench.py`, `npu/decode_bench.py` | 프리필 지연, 디코드 처리량 |
| 15-16 | `EVAL_SET=long` | 1,000~1,850토큰 프롬프트 비교 |

### GPU와 비교 (선택)

8비트(Q8_0, 12 GB GPU). `--cpu-min-fps 0`이면 표준 라이브러리만 있는 Python으로 돌아갑니다. 결과는 [RESULTS_LOCAL_GPU_Q8.md](RESULTS_LOCAL_GPU_Q8.md)에 있습니다.

```bash
ollama pull qwen3.5:9b-q8_0                                   # 8비트 GGUF, 10.4 GB
python -u bench_gpu.py --tag 9b-q8_0 --cpu-min-fps 0 --out RESULTS_LOCAL_GPU_Q8.md
```

4비트(Q4_K_M, 8 GB 노트북 GPU, 참고용):

```bash
ollama pull qwen3.5:9b                                        # 4비트 GGUF, 6.6 GB
conda run -n yolo26-local python -u bench_gpu.py --smoke      # 동작 확인만, 결과 저장 안 함
conda run -n yolo26-local python -u bench_gpu.py              # 본 측정 -> RESULTS_LOCAL_GPU.md, bench_logs_local/<host>/
```

`yolo26-local` 환경은 [yolo26/README.md](../yolo26/README.md)를 따라 만듭니다. FP8 모델(11.9 GB)은 8 GB GPU에 들어가지 않아 노트북 GPU는 Q4_K_M으로 잽니다. 결과는 [RESULTS_LOCAL_GPU.md](RESULTS_LOCAL_GPU.md)에 있습니다.

## 양자화 방식

Qwen은 Qwen3.5-9B의 FP8을 공개하지 않았습니다. 그래서 같은 구조인 공식 `Qwen/Qwen3.6-27B-FP8`의 규칙을 그대로 적용했습니다([qwen35_9b.py](qwen35_9b.py)).

- **FP8 대상:** 텍스트 디코더의 Linear 200개. `linear_attn.{in_proj_qkv, in_proj_z, out_proj}`, `self_attn.{q,k,v,o}_proj`, `mlp.{gate,up,down}_proj`
- **형식:** E4M3, 128×128 블록, `weight_scale_inv = 블록 절댓값 최대 / 448` (BF16)
- **BF16 유지:** 임베딩, LM head, norm, `conv1d`, `in_proj_a/b`, 비전 인코더 전체
- **`modules_to_not_convert`:** 공식 목록과 같은 규칙으로 9B 층 수에 맞게 새로 만듭니다(563개).
- **`mtp.*` 제거:** 27B 포팅 대상도 MTP 가중치가 없었고, 빌드에서도 MTP는 쓰지 않습니다.
- **F32 → BF16:** 9B 원본은 `A_log`와 `linear_attn.norm.weight` 48개가 F32입니다. 27B 체크포인트는 모두 BF16이고, NPU 로더는 F32를 거부합니다(`element size mismatch ... A_log ... (kernel 'txt_lin_in')`). CPU 비교 스크립트는 원래 모든 가중치를 BF16으로 올려 쓰므로 기준값에는 영향이 없습니다.

결과: 텐서 960개(FP8 200, BF16 760), 11.9 GB. BF16 대비 logits 코사인 **0.9964**, 상위 5개 토큰 순서까지 동일합니다(27B는 0.9819).

## 결과 (2026-11-29)

상세 표는 [RESULTS.md](RESULTS.md)에 있습니다.

| 항목 | Qwen3.5-9B (이 폴더) | Qwen3.6-27B ([qwen36_fp8](../qwen36_fp8/RESULTS.md)) |
|---|---|---|
| FP8 크기 | 11.9 GB | 30.4 GB |
| FXB 크기 | 104 MB | 107 MB |
| 빈 캐시 빌드 | 약 48분 (아래 참고) | 53.8분 |
| NPU 로드 | 6초 | 15초 |
| 짧은 프롬프트 5개 CPU 일치 | 3개 (나머지 2개는 동점·0.125 차) | 4개 |
| 긴 프롬프트 최대 로짓 차 | 0.75 | 1.875 |
| 디코드 (배치 1) | **91 tok/s** | 31~35 tok/s |
| 프리필 999토큰 | **112 ms** | 315 ms |
| 프리필 1,899토큰 | **209 ms** | 606 ms |

디코드 속도는 프롬프트 길이 128·512·1,024에서 91.3~91.5 tok/s로 거의 같습니다(256토큰 생성, 3회 중앙값). 프리필은 256토큰 청크마다 약 27 ms가 걸립니다.

| 프롬프트 | NPU 답 | CPU와 비교 |
|---|---|---|
| `code` (28토큰) | `def reverse_string(s: str) -> str:` | 25토큰 일치 |
| `korean` (26) | 대한민국의 수도는 서울입니다. | 11토큰 일치 |
| `reason` (37) | 평균 속력 계산 | 64토큰 일치 |
| `long_200` (203) | `11` | 2번째 토큰 다름. CPU 1·2위 로짓이 21.625로 동점 |
| `long_500` (503) | 같은 문장 반복이라고 요약 | 4번째 토큰 다름. CPU 2위, 로짓 차 0.125 |

프롬프트 8개로 한 시험이며, 모델 품질이나 장시간 안정성을 평가한 것은 아닙니다.

## 27B에서 바꾼 점

[npu/fxb_single_card.py](npu/fxb_single_card.py)는 [27B 패치](../qwen36_fp8/npu/fxb_single_card.py)(1칩 축소, SDK 2026.5 연결, `g`/`beta`/SSM F32 정렬, 버킷 제한)를 그대로 쓰고, 아래 3가지를 더합니다. SDK 파일은 바꾸지 않습니다.

### 1. 27B 커널에 9B 설정 넣기

furiosa-llm 레지스트리는 `architecture + hidden_size + intermediate_size + quant_method`로 커널을 고릅니다. Qwen3.5-9B 항목은 없어서 가장 가까운 항목으로 갑니다.

- BF16 그대로: `Qwen3.5-0.8B` 항목(`qwen3_5_0d8b_w16a16`). 이 커널은 `furiosa-kernels` 2026.4에 없습니다.
- FP8(`quant_method: fp8`): `Qwen3.6-27B-FP8` 항목(`qwen3_6_27b_w8fa8fdkv16_*`). 커널이 있습니다.

27B 진입점은 커널을 `QWEN3_6_27B_HF_CONFIG`로 만들기 때문에, 빌드 프로세스 안에서 이 값을 9B config(`npu/fxb_config/config.json`, 환경 변수 `MODEL_CONFIG`)로 바꿉니다. 커널 빌더는 config에서 차원을 계산하므로 다른 변경은 필요 없습니다. 27B 설정 위에 9B 값을 덮어써서 `output_gate_type`처럼 커널용 사본에만 있는 키는 그대로 둡니다.

### 2. `gdn_prefill` 컴파일 실패 우회

첫 빌드(47.7분)에서 109개 중 `txt_gdn_prefill` 4개만 실패했습니다.

```
Compilation failed: loop-carried state T584 aliases a dynamically-addressed IndexAccess output;
a carried state must have a loop-invariant base address
```

27B 패치는 청크 루프 안의 SSM 스냅샷(`snaps_ssm[i] = snap_state`)을 F32로 바꿉니다. 그러면 `snap_state`가 carried state의 F32→F32 항등 복사가 되고, 9B 크기(값 헤드 32)에서는 컴파일러가 이를 동적 인덱스 쓰기와 별칭으로 묶습니다. 27B(값 헤드 48)는 통과합니다. TC 4가지를 단독 컴파일해 비교했습니다.

| 변형 | 결과 |
|---|---|
| carried state로 acc 버퍼를 yield | 실패 (같은 오류) |
| 스냅샷이 copy 뒤의 acc를 읽음 | 실패 |
| 위 둘을 함께 | 실패 |
| **루프 안 스냅샷은 BF16(원래 커널대로), 루프 뒤 F32로 바꿔 캐시에 scatter** | 성공 (451초) |

carried state는 루프 안에서 F32 그대로입니다. 반올림은 청크 경계 스냅샷에서 한 번만 생깁니다. CPU에서 프리필 직후 SSM 상태를 BF16으로 반올림해도 첫 디코드 로짓은 최대 0.16만 바뀌었고, 토큰은 그대로였습니다(`npu/cpu_state_probe.py`). `GDN_SNAP_F32=1`이면 27B 방식으로 빌드합니다.

### 3. conv 캐시 스냅샷 수정 (정확도 버그)

컴파일이 통과한 뒤 NPU 출력은 자연스러웠지만 CPU와 **5개 모두** 1~10번째 토큰에서 갈라졌습니다. `korean`은 `대한는 서울입니다.`로 "민국의 수도"를 건너뛰었고, 이 토큰은 CPU 순위 3,303위(로짓 차 19.6)였습니다. 갈라지는 곳은 대부분 프리필 직후의 첫 디코드 토큰이었고, 그 뒤 디코드는 다시 정확했습니다.

- **원인 확인:** CPU에서 프리필 직후 conv 상태(최근 3토큰)를 0으로 만들면 `korean`과 `long_500`의 수정 전 NPU 출력이 토큰까지 그대로 재현됩니다(`대한는 서울입니다.<|im_end|>`, `The text repeatedly states that a quick`). 나머지 3개는 CPU에서 첫 7토큰이 바뀌지 않았습니다. 이 프롬프트들의 수정 전 차이는 로짓 차 0.25~0.875로 작았고, 수정 뒤에는 `code`·`reason`도 일치합니다. 로그는 `bench_logs/diag_cpu_state_probe.log`에 있습니다.
- **원인:** 2026.4 `gated_delta_prefill`은 각 청크(32토큰)의 마지막 3칸을 conv 스냅샷으로 저장합니다. 2026.5 런타임은 프롬프트를 버킷 안에서 오른쪽으로 패딩합니다. 그래서 프롬프트가 청크 경계에서 끝나지 않으면, 마지막 3칸은 마스크된 패딩(0)입니다. 공식 0.8B FXB의 `gdn_prefill` EDF도 입력 시그니처가 같아서(길이 입력 없음), 공식 커널은 마스크로 마지막 실제 토큰을 찾는 것으로 보입니다.
- **수정:** 청크 c의 스냅샷을 "청크 끝과 실제 길이 L 중 작은 쪽에서 끝나는 3토큰"으로 바꿨습니다. 마스크를 청크 끝까지 자른 뒤 차분을 구하면 마지막 실제 토큰의 one-hot이 됩니다. 그 위치를 기준으로 `cat[conv_init | x]`를 1~3칸 민 텐서와 einsum해서 3토큰을 고릅니다. 0/1 선택이라 BF16에서도 정확합니다. 빌드 프로세스 안에서 설치된 `gdn_prefill.py` 소스의 해당 블록만 바꾼 사본을 임시 모듈로 올려 씁니다. `GDN_CONV_FIX=0`이면 수정 전 커널로 빌드합니다.
- **효과:** 짧은 프롬프트 CPU 일치가 0개에서 3개로, `korean` 최대 로짓 차가 19.6에서 0으로 줄었습니다.

| 프롬프트 | 수정 전 | 수정 후 |
|---|---|---|
| `code` | 8번째 토큰부터 다름 (`(s):`) | 일치 |
| `korean` | 2번째부터 다름 (`대한는`, CPU 3,303위) | 일치 |
| `reason` | 11번째부터 다름 | 일치 |
| `long_200` | 2번째 (CPU 4위, 0.875) | 2번째 (CPU 동점) |
| `long_500` | 2번째 (0.5) | 4번째 (0.125) |

이 버그는 27B에도 같은 커널이 쓰이므로 [qwen36_fp8](../qwen36_fp8/README.md)에도 있었을 가능성이 높습니다. 27B의 "긴 프롬프트가 1~20번째 토큰에서 갈라짐"과 관련이 있을 수 있지만, 27B로는 확인하지 않았습니다.

### 빌드 시간

| 빌드 | 시간 | 결과 |
|---|---|---|
| 1차 (빈 캐시, 동시 4개) | 47.7분 | 105/109, `gdn_prefill` 4개 실패 |
| 2차 (스냅샷 우회) | 8.4분 | 109/109 |
| 3차 (conv 수정) | 8.7분 | 109/109, 최종 FXB |

지금 스크립트로 빈 캐시에서 빌드하면 약 48분으로 예상합니다(1차 빌드와 같은 커널 수, `gdn_prefill`은 5분 안팎이라 병렬로 끝남). 직접 재 보지는 않았습니다. 1차 빌드 중 한 번 잰 컨테이너 메모리는 93 GiB였습니다(같이 돌던 CPU 기준값 생성 17 GiB 포함, 한도 200 GiB).

## 제한 사항

| 항목 | 내용 |
|---|---|
| 입력 | 텍스트만 시험. 비전 커널은 빌드되지만(256패치까지 진짜 커널) 이미지·동영상은 확인하지 않았습니다. |
| 동시 처리 | 배치 1만 시험. `gdn_decode` 배치 2 이상은 배치 1 커널로 대체된 상태입니다. |
| 컨텍스트 | 2,048토큰, 프리필은 256토큰 단위 |
| 샘플링 | 호스트에서 수행 (NPU 샘플링 끔) |
| SSM 스냅샷 | 청크 경계 스냅샷만 BF16 (위 2번) |
| 지원 여부 | Furiosa 공식 지원 구성이 아닙니다. 27B용 커널을 9B 설정으로 생성한 것입니다. |

## 파일

- `qwen35_9b.py`: 저장소, 커밋, FP8 대상 규칙
- `run.sh`, `run_full_qwen35.py`: 전체 실행과 RESULTS.md 생성
- `npu/fxb_single_card.py`, `npu/build_fxb.sh`: 패치한 빌드
- `npu/npu_common.py`: NPU 1장으로 `LLM` 생성 (`max_io_memory_mb`, 디코드 배칭 프로파일링 끔, 호스트 샘플링)
- `npu/cpu_state_probe.py`: 프리필 직후 SSM/conv 상태를 바꿔 첫 디코드 토큰을 보는 CPU 실험
- `_fxb & compile/`: FXB, 컴파일 캐시, SHA256 목록 (위 표)
- `bench_gpu.py`: GPU(llama.cpp) 비교 측정
- `bench_logs/`: 단계별 로그. `*_noconvfix*`는 conv 수정 전, `08_build_fxb_attempt1_gdn_fail.log`은 1차 빌드 로그입니다.
