# Qwen3.5-9B 로컬 GPU 측정 (RNGD 비교용)

측정일: 2026-12-23 01:46. GPU `NVIDIA GeForce RTX 3060`, llama.cpp (`1.2.0-dev (build 1, commit 22089e2be)`, Ollama에 포함된 `llama-server`), 모델 `qwen3.5:9b-q8_0` GGUF Q8_0, 전체 33/33개 층 GPU, GPU 메모리 10071 MiB.

**둘 다 8비트이지만 형식은 다릅니다.** NPU는 FP8(11.9 GB), GPU는 정수 기반 Q8_0(9.5 GB)입니다. 가중치 크기가 비슷해 4비트 비교보다 조건이 가깝습니다.

프롬프트 길이·반복·계산식은 `npu/prefill_bench.py`, `npu/decode_bench.py`와 같습니다(배치 1, 캐시 미사용, `ignore_eos`). GPU 시간에는 localhost HTTP 왕복이 포함됩니다. NPU 수치는 [RESULTS.md](RESULTS.md)의 2026-11-29 측정값입니다.

CPU 속도 확인은 쓰지 않았습니다. 전체 20개 항목의 반복 측정 최저/최고 비율은 가장 나쁜 항목이 0.97입니다(1에 가까울수록 안정).

## 디코드 처리량

| 프롬프트 토큰 | ubatch | GPU TTFT (ms) | GPU 디코드 tok/s | GPU 전체 tok/s | NPU 디코드 tok/s | NPU/GPU 디코드 | NPU/GPU 전체 |
|---|---|---|---|---|---|---|---|
| 128 | 512 | 125.9 | 36.5 | 36.0 | 91.4 | 2.50배 | 2.53배 |
| 128 | 2048 | 123.5 | 36.5 | 36.0 | 91.4 | 2.50배 | 2.52배 |
| 512 | 512 | 295.8 | 36.5 | 35.1 | 91.5 | 2.51배 | 2.56배 |
| 512 | 2048 | 295.5 | 36.5 | 35.2 | 91.5 | 2.50배 | 2.56배 |
| 1024 | 512 | 558.1 | 36.4 | 33.8 | 91.3 | 2.51배 | 2.61배 |
| 1024 | 2048 | 529.2 | 36.4 | 34.0 | 91.3 | 2.51배 | 2.59배 |

## 프리필 지연 (중앙값)

| 토큰 | GPU ubatch 512 (ms) | GPU ubatch 2048 (ms) | NPU (ms) | NPU가 빠른 정도 (GPU 최선 대비) |
|---|---|---|---|---|
| 119 | 128.8 | 122.4 | 22.2 | 5.52배 |
| 249 | 180.4 | 181.2 | 32.7 | 5.53배 |
| 379 | 235.2 | 234.9 | 49.3 | 4.77배 |
| 499 | 287.8 | 294.5 | 59.4 | 4.85배 |
| 999 | 541.1 | 526.7 | 112.4 | 4.69배 |
| 1499 | 774.6 | 754.2 | 166.0 | 4.54배 |
| 1899 | 959.4 | 939.3 | 209.1 | 4.49배 |

## 답변 확인 (NPU 평가 프롬프트, greedy)

모델이 정상 동작하는지만 봅니다. 양자화가 달라 토큰이 갈라질 수 있고, 정확도 비교는 아닙니다.

| 프롬프트 | 입력 토큰 | NPU와 같은 앞부분 | GPU 답변 앞부분 |
|---|---|---|---|
| `code` | 28 | 23 / 25 | ```python def reverse_string(s: str) -> str:     return s[::-1] ``` |
| `korean` | 26 | 9 / 11 | 대한민국의 수도는 서울입니다. |
| `reason` | 37 | 64 / 64 | To find the average speed of the train, we can use the standard formula for spee |
| `long_200` | 203 | 3 / 5 | 11 |
| `long_500` | 503 | 3 / 28 | The provided text consists of the sentence "The quick brown fox jumps over the l |

재실행: `python -u bench_gpu.py --port 18099 --tag 9b-q8_0 --cpu-min-fps 0 --out RESULTS_LOCAL_GPU_Q8.md`
