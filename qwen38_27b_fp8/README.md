# Qwen3.8-27B를 RNGD에서 FP8로 실행 (카드 1장 / 2장)

`Qwen/Qwen3.8-27B`를 공식 FP8(`Qwen/Qwen3.8-27B-FP8`)로 RNGD에서 실행하고 벤치마크하는 절차입니다. [qwen35_9b_fp8](../qwen35_9b_fp8/README.md)의 파이프라인과 패치를 그대로 쓰고, RNGD 카드 2장(npu4, npu5) 구성을 더했습니다.

**현재 상태 (2026-11-30):** 카드 1장, 2장 데이터 병렬(DP2), 2장 텐서 병렬(TP2)이 모두 동작합니다.
- **정확도:** 짧은 프롬프트 5개에서 1장은 4개, TP2는 5개 모두 CPU와 토큰까지 같습니다. 1장에서 다른 1개는 12번째 토큰에서 갈렸고, 로짓 차는 0.125입니다. 긴 프롬프트(1,000~1,850토큰) 3개에서 1장의 NPU 토큰 189개 중 186개가 CPU 1위와 같았고, 최대 로짓 차는 0.25입니다.
- **속도 (요청 1개):** 디코드는 1장 34.9 tok/s, TP2 55.9 tok/s입니다. 1,000토큰 프리필은 1장 321 ms, TP2 266 ms입니다.

비공식 패치와 베타 SDK를 쓰는 구성이고, 텍스트만 시험했습니다.

## 한눈에 보기

| 항목 | 1장 | 2장 DP2 | 2장 TP2 |
|---|---|---|---|
| FXB | `qwen38-27b-1card-sdk5-p256.fxb`, 107.9 MB | 1장과 같은 FXB | `qwen38-27b-2card-tp16-sdk5-p256.fxb`, 187.2 MB |
| 빌드 시간 | 29.8분 | - | 89.6분 (앞선 TP2 시도의 컴파일 캐시 사용) |
| NPU 로드 | 9초 | 9초 | 9초 |
| 디코드 (요청 1개, 프롬프트 128토큰) | 34.9 tok/s | 34.8 tok/s | **55.9 tok/s** |
| 프리필 999토큰 / 1,899토큰 | 320.8 / 614.9 ms | 321.8 / 614.5 ms | **265.8 / 502.5 ms** |
| 동시 요청 2 / 4 / 8개 (전체 tok/s) | 41.8 / 76.3 / 131.6 | **70.0** / 84.1 / 154.1 | 54.8 / **97.4** / **161.0** |
| 짧은 프롬프트 5개 CPU 일치 | 4개 (나머지 1개는 로짓 차 0.125) | 1장과 같은 FXB | 5개 |
| CPU teacher-forcing (짧은 프롬프트) | 134/135 토큰 | - | 135/135 토큰 |
| 긴 프롬프트 3개 CPU 1위 일치 | 186/189 토큰, 최대 로짓 차 0.25 | - | 측정 안 함 |

속도 수치는 2026-11-30에 다시 측정한 값입니다. 첫 측정과의 차이는 1% 이내였습니다. 공식 FP8의 정확도는 다음과 같습니다.
- **BF16 대비 logits** (`cpu_smoke.py`): 코사인 0.9957, Top-1 일치
- **BF16을 같은 규칙으로 다시 양자화한 결과와 비교:** 스케일은 100% 일치하고, FP8 바이트는 98.41% 일치합니다.

자세한 값은 [RESULTS.md](RESULTS.md)에 있습니다.

### 어떤 구성을 쓸까

| 상황 | 추천 |
|---|---|
| 요청 1개의 지연 | TP2: 디코드 1.6배, 프리필 17~30% 빠름 |
| 동시 요청 2개 | DP2: 카드마다 요청을 따로 처리합니다. |
| 동시 요청 4개 이상 | TP2가 DP2보다 조금 빠릅니다(4개 97 vs 84, 8개 161 vs 154 tok/s). |

동시 요청에서 출력이 맞는지 확인했습니다. 같은 프롬프트 4개를 하나씩 보낼 때와 한 번에 보낼 때, 1장과 TP2 모두 greedy 출력 토큰이 같았습니다. 이번 FXB의 GDN 디코드 커널은 배치 1뿐인데(`DEC_MAX=1`), 동시 요청 수에 따라 처리량이 늘어나는 이유는 분석하지 않았습니다.

## 대상 모델

| 항목 | 값 |
|---|---|
| BF16 (CPU 기준, 재양자화 비교) | `Qwen/Qwen3.8-27B`, 커밋 `37561816e66b5b9153b1b64c10968c18c1e6f4a0`, Apache-2.0, 55.6 GB |
| FP8 (NPU 실행) | `Qwen/Qwen3.8-27B-FP8`, 커밋 `c3a462cc3d38cf351f3b26cbd763469eeb74ef81`, 30.9 GB |
| 구조 | `Qwen3_5ForConditionalGeneration`, Gated DeltaNet 48층 + full attention 16층, hidden 5120 |

config는 Qwen3.6-27B와 같습니다(`transformers_version`만 다름). 그래서 furiosa-llm 레지스트리가 Qwen3.6-27B-FP8 커널을 크기 그대로 고르고, 9B처럼 크기가 어긋나지 않습니다. 텐서 이름과 FP8 대상(텍스트 Linear 400개, MTP 7개)도 Qwen3.6-27B-FP8과 같습니다.

## 9B 폴더와 다른 점

1. **공식 FP8 사용:** Qwen이 FP8을 공개해서 직접 양자화하지 않습니다. 공식 FP8에서 `mtp.*`만 뺍니다(`prep_fp8.py`, 나머지 파일은 하드링크). 대신 `quant_check.py`가 BF16을 9B와 같은 규칙(E4M3, 128×128 블록, `amax / 448`)으로 다시 양자화하고, 공식 FP8과 스케일·바이트 일치율을 비교합니다.
2. **SSM 스냅샷:** 1장에서는 qwen36_fp8처럼 F32 스냅샷이 컴파일됩니다(칩당 값 헤드 48). 2장에서는 칩당 헤드가 24로 줄어 9B와 같은 컴파일 오류가 나므로, 9B 방식(BF16 스냅샷)을 씁니다.
3. **conv 캐시 수정:** 9B에서 찾은 2026.4 `gdn_prefill` 버그의 수정(`GDN_CONV_FIX=1`)을 넣어 빌드합니다. 27B에서는 이 버그가 출력에 영향을 주지 않았습니다.
   - 수정 없이 빌드한 FXB(`30`~`33` 단계)도 같은 프롬프트에서 토큰이 완전히 같았습니다.
   - CPU에서 프리필 직후 conv 상태를 0으로 만들어도 출력이 같았습니다(`34_cpu_state_probe`).
   - 수정은 해가 없으므로 그대로 둡니다.
4. **카드 2장:** DP2와 TP2를 측정합니다(아래).

## 카드 2장 구성

| 구성 | FXB | 방식 |
|---|---|---|
| 1장 | `qwen38-27b-1card-sdk5-p256.fxb` (tp 8) | `NPU_DEVICES=npu:4`. 9B와 같은 1칩 축소 커널 |
| 2장 DP2 (데이터 병렬) | 위와 같은 1장용 FXB | `NPU_DEVICES=npu:4,npu:5`. furiosa-llm이 카드마다 복제본을 올립니다(`2 DP group(s), TP=8`). 요청 1개는 카드 1장이 처리합니다. |
| 2장 TP2 (텐서 병렬) | `qwen38-27b-2card-tp16-sdk5-p256.fxb` (tp 16) | `DUAL=1`로 빌드. 모델 하나를 두 장에 나눠 올립니다(`1 DP group(s), TP=16`). |

`LLM(devices=[...])`는 FXB의 PE 수로 병렬 방식을 정합니다. 1장용 FXB를 2장에 주면 DP2가 되고, tp 16 FXB를 주면 TP2가 됩니다([npu/npu_common.py](npu/npu_common.py)). 두 카드는 PCIe 스위치로 연결돼 있습니다(`furiosa-smi topo`: `Bridge`).

### TP2를 동작시키기까지 고친 것

공식 Qwen3.6-27B 커널은 4칩 TP를 전제로 합니다. RNGD 카드 1장은 칩 1개라서, 컴파일러는 tp 16(카드 2장)을 2칩으로 봅니다. [npu/fxb_single_card.py](npu/fxb_single_card.py)의 `DUAL=1` 경로에서 다음 네 가지를 고쳤습니다. 1장용 FXB의 TCL은 이 수정 전과 바이트 단위로 같습니다.

| 문제 | 증상 | 수정 |
|---|---|---|
| 칩 수 | 커널 34개 모두 `inter_chip_axes.volume() (4) != global_config().num_chips() (2)` | `num_chip=2`(1장용은 1). Chip 배치 힌트와 칩 간 `all_reduce`는 공식 커널대로 둡니다. 비전 커널도 `num_chips=2`로 바꿉니다. |
| T=1 RoPE 패치 | `full_in_broadcast` T=1: `axis T2 is undefined` | 1장용 `tile_rotary`가 `@ context(operator = { Chip: ... })`가 붙은 문장을 찾지 못했습니다. 이 구문까지 맞추도록 고쳤고, 일부만 바뀌면 커널 생성 단계에서 바로 멈추게 했습니다(`pad_rope`도 같음). |
| F32 SSM 스냅샷 | `gated_delta_prefill`: `loop-carried state ... aliases a dynamically-addressed IndexAccess output` (9B와 같은 오류) | BF16 스냅샷(`GDN_SNAP_F32=0`). 파이프라인의 두 번째 빌드 변형입니다. |
| 토큰 분할 커널 | 빌드와 실행은 되지만 logits가 첫 토큰부터 모두 NaN. 출력은 `!!!!`(토큰 0) | 토큰 분할(`*_t_shard`) 커널을 쓰지 않고 1장처럼 broadcast 커널만 씁니다. `DUAL_TSHARD=1`로 다시 켤 수 있습니다. |

NaN의 원인은 진단용 빌드로 찾았습니다.
- conv 수정만 빼고 빌드한 FXB는 여전히 NaN이었습니다.
- 토큰 분할만 끈 FXB는 CPU와 같은 토큰을 냈습니다.

진단 스크립트(logprob 출력)는 커밋하지 않았습니다. 생성된 TCL은 `TCL_DUMP=<dir>`로 컴파일 없이 확인할 수 있습니다.

## 실행

conda 환경 `porting`(Python 3.12)을 씁니다. 설치는 [qwen35_9b_fp8](../qwen35_9b_fp8/README.md#실행)과 같습니다.

```bash
./start_bg.sh            # 백그라운드 실행 (SSH나 Claude를 닫고 PC를 꺼도 서버에서 계속 돎)
tail -f bench_logs/master.log
```

```bash
kill -- -$(cat bench_logs/runner.pid)   # 중지
```

```bash
./run.sh                 # 포그라운드 실행
./run.sh --render-only   # bench_logs/summary.json으로 RESULTS.md만 다시 생성
./run.sh --no-dual --no-extra   # 1장 측정만
./start_bg.sh --dual-only       # TP2 단계(20~27)만 다시 실행, 나머지 결과는 유지
./start_bg.sh --bench-only      # 기존 FXB로 속도 벤치마크(13, 14, 17, 18, 18b, 18c, 25, 26, 27)만 다시 측정
```

`start_bg.sh`는 `setsid nohup`으로 터미널 세션과 분리해 실행합니다. 그래서 SSH 연결이 끊겨도 종료되지 않지만, 컨테이너나 서버를 재시작하면 멈춥니다. 다시 실행하면 다운로드는 이어서 받고, FXB가 있으면 빌드를 건너뜁니다. 빌드를 건너뛰어도 TP2 FXB를 만든 변형 이름은 `<fxb>.variant` 파일에서 읽어 결과에 남깁니다.

**카드를 다른 사람과 같이 쓰는 경우:** 이 서버의 npu4, npu5에서는 다른 사람이 `furiosa-llm serve`를 띄우기도 합니다. 2026-11-30에는 Qwen3-Embedding-8B와 Llama-3.1-8B 서버가 떴습니다. 그동안 NPU 단계는 `EBUSY: Device or resource busy`로 바로 실패합니다. 실행 전에는 `furiosa-smi ps`로 비어 있는지 확인하세요. `--bench-only`는 단계마다 카드가 빌 때까지 기다리고, 그동안 카드를 쓰던 프로세스를 `master.log`에 남깁니다.

작업 폴더는 `/root/.cache/qwen38_work`(`QWEN38_WORK`로 변경)이고 약 90 GB를 씁니다. 공식 FP8 원본 30.9 GB와 NPU용 폴더는 대부분 하드링크로 공유합니다.

| 파일 | 내용 | git |
|---|---|---|
| `_fxb & compile/qwen38-27b-1card-sdk5-p256.fxb` | 1장용 FXB (107.9 MB, F32 스냅샷 + conv 수정) | 제외 (`*.fxb`) |
| `_fxb & compile/qwen38-27b-2card-tp16-sdk5-p256.fxb` | TP2 FXB (187.2 MB, BF16 스냅샷 + conv 수정, 토큰 분할 없음) | 제외 (`*.fxb`) |
| `_fxb & compile/qwen38-27b-2card-tp16-sdk5-p256.fxb.variant` | TP2 FXB를 만든 빌드 변형 이름 | 포함 |
| `_fxb & compile/compile-cache-sdk5/` | 컴파일러 캐시 (142 MB, 1장·2장 공용) | 제외 |
| `_fxb & compile/sha256.json` | 두 체크포인트의 SHA256 | 포함 |

| 순서 | 파일 | 하는 일 |
|---|---|---|
| 01, 01b | `download.py` | BF16, 공식 FP8을 커밋 고정으로 다운로드 |
| 02 | `verify_shards.py` | 두 체크포인트의 SHA256 검증 (HF LFS 해시, 이후 `_fxb & compile/sha256.json`) |
| 03 | `prep_fp8.py` | 공식 FP8에서 `mtp.*` 제거, `vision_token_id` 제거 |
| 04 | `quant_check.py` | BF16 재양자화와 공식 FP8 비교 |
| 05 | `check_fp8.py` | 텐서 구성 확인 |
| 06 | `cpu_smoke.py` | BF16과 FP8 logits 비교, 문장 생성 |
| 07-08 | `npu/build_fxb.sh` | 1장용 FXB 드라이런, 빌드 (실패 시 다른 변형으로 다시 빌드) |
| 09-16 | `npu/npu_smoke.py`, `npu_eval.py`, `cpu_ref.py`, `compare_eval.py`, `cpu_text_check.py`, `prefill_bench.py`, `decode_bench.py` | 1장: CPU와 토큰 비교, 프리필 지연, 디코드 처리량, 긴 프롬프트 |
| 17-18c | `npu/throughput_bench.py`, `prefill_bench.py`, `decode_bench.py` | 동시 요청 처리량(1장, DP2), DP2의 요청 1개 지연 |
| 20-27 | `DUAL=1 npu/build_fxb.sh` 외 | 2장 TP2: 빌드, CPU 비교, 프리필, 디코드, 처리량 |
| 30-34 | `GDN_CONV_FIX=0` 빌드, `npu/cpu_state_probe.py` | conv 수정 없는 FXB와 비교, CPU 상태 실험 |

전체 실행 시간은 다운로드 13.5분, 1장 빌드 29.8분, CPU 비교 단계 각 1~3분이었습니다. TP2 빌드는 앞선 시도의 캐시가 있어도 89.6분이 걸렸습니다. 캐시가 비어 있을 때는 재 보지 않았지만 2시간 이상으로 봅니다.

## 제한 사항

| 항목 | 내용 |
|---|---|
| 입력 | 텍스트만 시험합니다. 비전 커널은 빌드되지만 확인하지 않습니다. |
| 컨텍스트 | 2,048토큰, 프리필은 256토큰 단위 |
| TP2 | 짧은 프롬프트 5개로만 정확도를 확인했습니다. 긴 프롬프트(1,000토큰 이상)는 TP2로 재지 않았습니다. 토큰 분할 커널이 2칩에서 NaN을 내는 원인(커널, 컴파일러, 런타임 중 어디인지)은 찾지 않았습니다. |
| 동시 처리 | GDN 디코드 커널은 배치 1만 빌드했습니다. 동시 요청 4개에서 출력이 같은 것은 확인했지만, 처리량이 늘어나는 방식은 분석하지 않았습니다. |
| 지원 여부 | Furiosa 공식 지원 구성이 아닙니다. |
