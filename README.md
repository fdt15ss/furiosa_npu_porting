# FuriosaAI RNGD NPU 포팅 및 벤치마크 실험

FuriosaAI RNGD NPU(장당 8 PE, 펌웨어 `2026.4.0`. 2026-11-29부터 2장) 환경에서 비전 모델(YOLO / D-FINE)과 LLM/VLM(Qwen3.6-27B FP8, Qwen3.5-9B FP8, Qwen3.8-27B FP8)을 구동하기 위한 포팅 코드와 실측 결과 모음입니다.

## 디렉터리 구성

| 디렉터리 | 대상 모델 | 핵심 도구 / SDK | 요약 문서 |
|---|---|---|---|
| [yolo26/](yolo26/README.md) | YOLO11n-Pose, YOLO26n-Pose, YOLO26n, YOLO26n-seg, D-FINE nano | `furiosa-torch` 2026.3.0, `ultralytics` 8.4.202, `transformers` 5.22.1 | [yolo26/README.md](yolo26/README.md), [yolo26/RESULTS.md](yolo26/RESULTS.md) |
| [yoloe26/](yoloe26/README.md) | YOLOE-26n-det / YOLOE-26n-seg (Open-Vocabulary, fused text prompt) | `furiosa-torch` 2026.3.0, `ultralytics` 8.4.202, `clip` 1.0 | [yoloe26/README.md](yoloe26/README.md), [yoloe26/RESULTS.md](yoloe26/RESULTS.md) |
| [qwen36_fp8/](qwen36_fp8/README.md) | `Logics-MLLM/Logics-SWE-Qwen3.6-27B` (BF16 → Block FP8) | `furiosa-llm` / `furiosa-tcc` 2026.5.0b3, `furiosa-kernels` 2026.4.0 | [qwen36_fp8/README.md](qwen36_fp8/README.md), [qwen36_fp8/RESULTS.md](qwen36_fp8/RESULTS.md) |
| [qwen35_9b_fp8/](qwen35_9b_fp8/README.md) | `Qwen/Qwen3.5-9B` (BF16 → Block FP8) | conda `porting` (Python 3.12): `furiosa-llm` / `furiosa-tcc` 2026.5.0b3, `furiosa-kernels` 2026.4.0 | [qwen35_9b_fp8/README.md](qwen35_9b_fp8/README.md), [qwen35_9b_fp8/RESULTS.md](qwen35_9b_fp8/RESULTS.md) |
| [qwen38_27b_fp8/](qwen38_27b_fp8/README.md) | `Qwen/Qwen3.8-27B-FP8` (공식 FP8), RNGD 1장 / 2장(DP2, TP2) | conda `porting` (Python 3.12): `furiosa-llm` / `furiosa-tcc` 2026.5.0b3, `furiosa-kernels` 2026.4.0 | [qwen38_27b_fp8/README.md](qwen38_27b_fp8/README.md), [qwen38_27b_fp8/RESULTS.md](qwen38_27b_fp8/RESULTS.md) |

## 최신 실측 요약 (2026-11-26 ~ 2026-11-30)

### 1. Vision 모델 (`yolo26/`)
- **YOLO26n Detection (1-PE 복제 8코어):** `raw` **1239.9 FPS**, `full`(후처리 포함) **810.2 FPS** (CPU 12스레드 21.2~21.3 FPS 대비 약 38배). 4채널 패딩(`pad4`) 적용 시 1-PE 단일 스트림 **284.6 FPS**(`p50 2.82ms`), 8 PE 복제 **1458.6 FPS**.
- **YOLO26n 2-PE Fusion (`pad4`):** 단일 스트림 지연 최소 **`p50 2.29ms` (`435.2 FPS` / copy 포함 `335.4 FPS`)**. 3채널 그대로 2-PE 컴파일 시 입력 DMA 병목으로 `86.73ms`까지 느려지던 문제를 4채널 0-패딩으로 해소.
- **YOLO26n-Pose / YOLO11n-Pose:** `full` 8코어 **822.9 FPS** / **542.8 FPS**, CPU 대비 박스 오차 `0.13~0.68px`.
- **YOLO26n-seg (2-그래프 분리):** `full` 8코어 **261.2 FPS**, 마스크 IoU `0.991~0.998`.
- **D-FINE nano (하이브리드):** Backbone+Encoder NPU + Decoder CPU로 8코어 **110.1 FPS** (`bus`/`zidane` 박스 오차 `0.70~1.17px`).

### 2. Open-Vocabulary Vision 모델 (`yoloe26/`, 2026-11-27)
- **YOLOE-26n Detection (COCO 80 클래스 텍스트 임베딩 융합):** `raw` 8코어 **946.3 FPS** / `full` 8코어 **601.0 FPS** (CPU 12스레드 20.7~20.8 FPS 대비 약 29배), 영상 1코어 **62.9 FPS**, CPU 대비 `same_count 13/13` (`min_cos 0.99879`).
- **YOLOE-26n 1-PE / 2-PE Fusion (`pad4`):** `2-PE pad4` 단일 스트림 최소 지연 **`p50 2.36ms` (`421.9 FPS` / copy 포함 `236.0 FPS`)**, 3채널 2-PE(`97.36ms`) DMA 병목 해소; `1-PE pad4` 8코어 복제 시 **979.0 FPS**.
- **YOLOE-26n-seg (2-그래프 분리):** `raw` 8코어 **677.6 FPS** / `full` 8코어 **251.8 FPS**, 영상 1코어 **51.5 FPS**, `bus` 마스크 IoU `0.9970` (`zidane` `0.9396`), 영상 `same_count 13/13` (`min_cos 0.99760`).

### 3. Qwen3.6-27B FP8 (`qwen36_fp8/`)
- **양자화 정확도:** 공식 FP8 스키마(E4M3, 128×128 블록)와 1,584개 텐서 구성 일치 (`30.4 GB`), `cpu_smoke.py` 기준 BF16 대비 logits 코사인 유사도 **0.9819**, Top-1 일치.
- **1칩(8 PE) FXB 빌드 & 추론:** 빌드 `53.8분` (`107.3 MB`, 256토큰 프리필), NPU 로드 `15s`, 생성 속도 **30.7~34.9 tok/s** (CPU 대비 5개 프롬프트 중 4개 토큰까지 완전 일치, `reason`은 19토큰까지 일치 후 동일 의미의 서식 차이로 분기).
- **프리필 지연 (프리픽스 캐시 미사용):** 119토큰 `62.5 ms`, 249토큰 `81.9 ms`, 499토큰 `159.7 ms`, 999토큰 `314.9 ms`, 1,899토큰 `606.4 ms`.

### 4. Qwen3.5-9B FP8 (`qwen35_9b_fp8/`, 2026-11-29)
- **양자화:** 공식 Qwen3.6-27B-FP8 규칙(E4M3, 128×128 블록)으로 Linear 200개를 FP8로 변환 (`11.9 GB`), BF16 대비 logits 코사인 **0.9964**, Top-5 일치.
- **1칩(8 PE) FXB:** 27B 커널에 9B config를 주입해 109/109 컴파일 (`104 MB`), NPU 로드 `6s`. 생성 속도 **91 tok/s** (배치 1), 프리필 999토큰 **112 ms**, 1,899토큰 **209 ms**.
- **정확도:** 짧은 프롬프트 5개 중 3개 토큰까지 일치, 나머지 2개는 CPU 동점·로짓 차 0.125. 1,000~1,850토큰 3개에서 NPU 토큰 183/186이 CPU 1위와 같음 (최대 로짓 차 0.75).
- **추가 수정:** 9B 크기에서 실패하는 `gdn_prefill` F32 스냅샷 우회, 오른쪽 패딩 프롬프트에서 conv 캐시 스냅샷이 0이 되던 커널 버그 수정 (수정 전 5개 모두 CPU와 불일치).

### 5. Qwen3.8-27B FP8, 카드 1장 / 2장 (`qwen38_27b_fp8/`, 2026-11-30)
- **공식 FP8:** `Qwen/Qwen3.8-27B-FP8`에서 `mtp.*`만 제거 (`30.4 GB`). BF16 대비 logits 코사인 **0.9957**, Top-1 일치. 같은 규칙으로 BF16을 다시 양자화하면 스케일 100%, FP8 바이트 98.41% 일치.
- **1장 (8 PE):** FXB `107.9 MB`, 빌드 29.8분. 디코드 **34.9 tok/s**, 프리필 999토큰 **321 ms**, 1,899토큰 **615 ms**. 짧은 프롬프트 5개 중 4개 토큰까지 일치(나머지 1개는 로짓 차 0.125), 긴 프롬프트 3개에서 NPU 토큰 186/189가 CPU 1위와 같음.
- **2장 TP2 (16 PE, 모델 하나를 두 장에 나눔):** FXB `187.2 MB`. 디코드 **55.9 tok/s**(1장의 1.6배), 프리필 999토큰 **266 ms**, 1,899토큰 **503 ms**. 짧은 프롬프트 5개 모두 CPU와 토큰까지 일치.
- **2장 DP2 (카드마다 1장용 FXB 복제):** 요청 1개는 1장과 같고, 동시 요청 2개에서 **70.0 tok/s**(1장 41.8, TP2 54.8). 동시 요청 8개는 1장 131.6, DP2 154.1, TP2 **161.0 tok/s**.
- **TP2에서 고친 것:** 칩 수 4 → 2, Chip 힌트가 남은 문장에 맞춘 RoPE 패치, BF16 SSM 스냅샷. 그리고 2칩에서 logits가 모두 NaN이 되는 토큰 분할(`*_t_shard`) 커널을 쓰지 않도록 했습니다.
- **conv 캐시 버그:** 9B에서 찾은 버그는 27B 출력에 영향이 없었습니다(수정 없는 FXB도 토큰이 같음).

## 공통 NPU 포팅 주안점

1. **컨테이너 메모리 한도:** 호스트 전체 RAM(`free`의 1 TB)이 아니라 컨테이너 cgroup 한도(`/sys/fs/cgroup/memory.max`)가 기준입니다. 27B 작업 당시 80 GiB였고, 2026-11-29 기준 200 GiB입니다. 대용량 그래프·FXB 컴파일은 순차 실행하거나 메모리 초과 연산(`Proto26`, `s512` 프리필)을 분리/제한해야 합니다.
2. **컴파일러 미지원 연산 우회 및 그래프 분할:** NPU 컴파일러가 지원하지 않는 연산(`NMS`, `grid_sampler`, `ConvTranspose2d`, `max_pool2d(stride=1)`, `F.pad`)은 동등한 지원 연산(`1×1 Conv + PixelShuffle`, `cat + relu`)으로 치환하거나 CPU 구간으로 분리합니다.
3. **데이터 레이아웃 및 DMA/타입 정렬:** `yolo26`·`yoloe26` 2-PE에서의 3ch→4ch 패딩(`pad4`), `qwen36_fp8`에서의 `g`/`beta`/SSM `bf16→f32` 변환 및 `T=1`/`T=8` EDSL 패치처럼, 컴파일러와 런타임이 요구하는 텐서 형상·타입을 경계에서 맞춰주는 것이 성능과 정합성의 핵심입니다.
4. **멀티칩 커널의 칩 수 맞추기:** RNGD 카드 1장이 칩 1개입니다. 공식 4칩 전제 커널은 단일 카드에서 `num_chip=1`, `Chip` 힌트 제거, `all_reduce → reshape`로 동작합니다(`qwen36_fp8`). 카드 2장 TP(tp 16)에서는 `num_chip=2`로 바꾸고 힌트와 `all_reduce`를 남깁니다(`qwen38_27b_fp8`). 2칩에서는 공식 토큰 분할 커널이 컴파일·실행되지만 NaN을 냅니다. 그래서 1장처럼 broadcast 커널만 써야 합니다. 정확도가 깨질 때는 logprob을 찍어 NaN인지부터 보고, 의심 패치를 하나씩 뺀 진단용 FXB를 만들어 범위를 좁혔습니다.
5. **레지스트리에 없는 모델 크기:** furiosa-llm은 `architecture + hidden_size + intermediate_size + quant_method`가 가장 가까운 항목의 커널로 빌드합니다(`qwen35_9b_fp8`는 27B FP8 항목으로 감). 커널 빌더가 config에서 차원을 계산하므로, 빌드 프로세스 안에서 커널이 쓰는 hf_config만 대상 모델 것으로 바꾸면 됩니다. 같은 커널이라도 크기가 바뀌면 컴파일러 동작이 달라질 수 있습니다(9B의 `gdn_prefill` 별칭 오류).
6. **커널·런타임 버전 계약:** 2026.4 커널을 2026.5 런타임에 쓰면 입출력 시그니처가 같아도 의미가 어긋날 수 있습니다. 런타임이 프롬프트를 오른쪽으로 패딩하는데 2026.4 `gdn_prefill`은 청크 끝 3칸을 conv 캐시로 저장해, 첫 디코드가 0인 conv 상태를 받았습니다. CPU에서 상태를 같은 식으로 망가뜨려 NPU 출력이 재현되는지 보는 방법이 원인 특정에 효과적이었습니다(`qwen35_9b_fp8/npu/cpu_state_probe.py`). Qwen3.8-27B(`qwen38_27b_fp8`)에서는 수정이 있든 없든 출력이 같아 영향이 없었습니다. `qwen36_fp8`의 긴 프롬프트 분기는 다른 원인일 가능성이 큽니다.
7. **여러 카드가 보일 때:** `LLM(devices=...)`를 주지 않으면 보이는 카드마다 복제본을 올립니다. 1장 측정에는 장치를 지정해야 합니다(`qwen35_9b_fp8/npu/npu_common.py`). 1장용 FXB를 2장에 주면 DP2, tp 16 FXB를 주면 TP2가 됩니다.
8. **카드를 같이 쓰는 경우:** 다른 사람이 같은 카드에 `furiosa-llm serve`를 띄우면 NPU 단계가 `EBUSY`로 바로 실패합니다. 실패만 할 뿐 측정값이 흐려지지는 않았습니다(다시 잰 값이 1% 이내로 같음). 측정 전에는 `furiosa-smi ps`를 확인하고, 다른 사람의 프로세스는 건드리지 않습니다(`qwen38_27b_fp8`의 `--bench-only`는 카드가 빌 때까지 기다립니다).
