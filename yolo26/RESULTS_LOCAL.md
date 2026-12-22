# 로컬 CPU / GPU 기준 측정 (RNGD 비교용)

측정일: 2026-12-22 10:08. 호스트 `DESKTOP-han12`, Windows-10-10.0.26300-SP0, CPU `Intel64 Family 6 Model 186 Stepping 2, GenuineIntel` (기본 10 threads), GPU `NVIDIA GeForce RTX 4060 Laptop GPU`, Python 3.11.18, torch 2.10.0+cu128 (CUDA 12.8), ultralytics 8.4.202, transformers 5.22.1.

`bus.jpg` 640×640 반복, 전처리 제외. `raw`는 추론 + 출력 CPU 복사, `full`은 CPU 후처리(디코드·NMS·마스크) 포함. 단일 프로세스·단일 스트림.

| 모델 | 대상 | raw FPS | raw p50 (ms) | full FPS | full p50 (ms) |
|---|---|---|---|---|---|
| yolo26n | cpu | 27.1 | 36.57 | 26.4 | 37.99 |
| yolo26n | cpu-1t | 11.4 | 87.72 | 11.1 | 89.68 |
| yolo26n | cuda | 128.2 | 7.66 | 96.6 | 9.79 |
| yolo26n | cuda-fp16 | 106.9 | 8.63 | 83.7 | 10.72 |
| yolo26n-seg | cpu | 17.3 | 58.62 | 18.0 | 54.18 |
| yolo26n-seg | cpu-1t | 7.4 | 135.59 | 6.8 | 146.07 |
| yolo26n-seg | cuda | 103.0 | 9.60 | 45.0 | 22.08 |
| yolo26n-seg | cuda-fp16 | 93.8 | 10.52 | 39.7 | 24.68 |
| yolo11n-pose | cpu | 23.8 | 41.61 | 21.0 | 47.59 |
| yolo11n-pose | cpu-1t | 8.8 | 105.91 | 9.3 | 104.70 |
| yolo11n-pose | cuda | 117.9 | 7.70 | 78.4 | 11.06 |
| yolo11n-pose | cuda-fp16 | 107.2 | 8.56 | 77.0 | 11.54 |
| yolo26n-pose | cpu | 19.5 | 51.51 | 18.2 | 54.85 |
| yolo26n-pose | cpu-1t | 6.8 | 130.00 | 8.0 | 117.98 |
| yolo26n-pose | cuda | 105.6 | 8.63 | 92.2 | 10.59 |
| yolo26n-pose | cuda-fp16 | 94.5 | 9.48 | 82.9 | 11.21 |
| dfine-nano | cpu | 11.2 | 88.70 | 11.3 | 87.50 |
| dfine-nano | cpu-1t | 5.4 | 185.11 | 5.0 | 192.79 |
| dfine-nano | cuda | 32.6 | 22.07 | 11.6 | 77.05 |
| dfine-nano | cuda-fp16 | 11.5 | 83.88 | 11.1 | 87.96 |

NPU 결과는 [RESULTS.md](RESULTS.md) 참고. 재실행: `python -u bench_local.py`
