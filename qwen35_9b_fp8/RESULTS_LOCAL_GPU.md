# Qwen3.5-9B 로컬 GPU 측정 (RNGD 비교용)

측정일: 2026-12-22 22:50. GPU `NVIDIA GeForce RTX 4060 Laptop GPU`, llama.cpp (`1.2.0-dev (build 1, commit 3ea58b123)`, Ollama에 포함된 `llama-server`), 모델 `qwen3.5:9b` GGUF Q4_K_M, 전체 34/34개 층 GPU, GPU 메모리 5347 MiB.

**정밀도가 다릅니다.** NPU는 FP8(11.9 GB), GPU는 4비트(Q4_K_M)입니다. FP8 모델은 8 GB GPU에 들어가지 않습니다. 디코드는 토큰마다 가중치를 모두 읽으므로 4비트인 GPU가 더 유리한 조건입니다.

프롬프트 길이·반복·계산식은 `npu/prefill_bench.py`, `npu/decode_bench.py`와 같습니다(배치 1, 캐시 미사용, `ignore_eos`). GPU 시간에는 localhost HTTP 왕복이 포함됩니다. NPU 수치는 [RESULTS.md](RESULTS.md)의 2026-11-29 측정값입니다.

측정마다 앞뒤로 CPU 속도를 확인하고 느려졌거나 흔들리면 다시 측정합니다. 전체 20개 중 재측정 0개, 끝까지 기준 미달 0개(⚠ 표시, 신뢰하지 말 것).

## 디코드 처리량

| 프롬프트 토큰 | ubatch | GPU TTFT (ms) | GPU 디코드 tok/s | GPU 전체 tok/s | NPU 디코드 tok/s | NPU/GPU 디코드 | NPU/GPU 전체 |
|---|---|---|---|---|---|---|---|
| 128 | 512 | 137.0 | 44.9 | 44.0 | 91.4 | 2.04배 | 2.07배 |
| 128 | 2048 | 121.0 | 45.0 | 44.2 | 91.4 | 2.03배 | 2.06배 |
| 512 | 512 | 300.3 | 44.8 | 42.7 | 91.5 | 2.04배 | 2.10배 |
| 512 | 2048 | 294.7 | 44.8 | 42.7 | 91.5 | 2.04배 | 2.10배 |
| 1024 | 512 | 551.6 | 44.7 | 40.9 | 91.3 | 2.04배 | 2.16배 |
| 1024 | 2048 | 539.3 | 44.6 | 40.9 | 91.3 | 2.05배 | 2.15배 |

## 프리필 지연 (중앙값)

| 토큰 | GPU ubatch 512 (ms) | GPU ubatch 2048 (ms) | NPU (ms) | NPU가 빠른 정도 (GPU 최선 대비) |
|---|---|---|---|---|
| 119 | 118.7 | 119.5 | 22.2 | 5.36배 |
| 249 | 177.3 | 178.1 | 32.7 | 5.43배 |
| 379 | 232.3 | 229.3 | 49.3 | 4.65배 |
| 499 | 282.2 | 290.6 | 59.4 | 4.75배 |
| 999 | 554.0 | 536.8 | 112.4 | 4.78배 |
| 1499 | 801.9 | 781.5 | 166.0 | 4.71배 |
| 1899 | 968.2 | 981.6 | 209.1 | 4.63배 |

## 답변 확인 (NPU 평가 프롬프트, greedy)

모델이 정상 동작하는지만 봅니다. 양자화가 달라 토큰이 갈라질 수 있고, 정확도 비교는 아닙니다.

| 프롬프트 | 입력 토큰 | NPU와 같은 앞부분 | GPU 답변 앞부분 |
|---|---|---|---|
| `code` | 28 | 23 / 25 | ```python def reverse_string(s: str) -> str:     return s[::-1] ``` |
| `korean` | 26 | 9 / 11 | 대한민국의 수도는 서울입니다. |
| `reason` | 37 | 10 / 64 | To find the average speed of the train, we use the standard formula relating dis |
| `long_200` | 203 | 1 / 5 | 1 |
| `long_500` | 503 | 1 / 28 | The text repeatedly states the same sentence: "The quick brown fox jumps over th |

재실행: `python -u bench_gpu.py`
