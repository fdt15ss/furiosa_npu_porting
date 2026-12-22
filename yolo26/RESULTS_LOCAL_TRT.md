# 로컬 GPU TensorRT 측정 (RNGD 비교용)

> **주의: FPS 표는 재측정 필요.** 측정 중 노트북이 간헐적으로 스로틀링됨(측정 후에도 CPU 성능 30~53%). 정확도 표는 유효. FPS는 실제보다 낮게 나온 값이라 하한으로만 볼 것. 특히 full(CPU 후처리 포함)은 비교에 쓰지 말 것.

측정일: 2026-12-22 16:51. GPU `NVIDIA GeForce RTX 4060 Laptop GPU`, TensorRT 11.5.0.63, torch 2.10.0+cu128 (CUDA 12.8). 엔진 입력 배치 1~16 (최적화 기준 8), 입출력은 fp32 텐서. `fp32` 엔진은 TensorRT 기본값이라 TF32 연산을 쓸 수 있음.

NPU와 같은 원시 출력 그래프(ultralytics end2end 아님), 후처리는 `bench_local.py`와 같은 CPU 코드. FPS는 초당 이미지 수, `batch=N`은 한 프로세스가 N장씩, `streams=N`은 배치 1·CPU 1스레드 프로세스 N개.

## PyTorch fp32 (CUDA) 대비 정확도 (배치 1, `bus.jpg`)

| 모델 | 정밀도 | 출력 최소 코사인 | 검출 수 (PyTorch / TensorRT) |
|---|---|---|---|
| yolo26n | fp16 | 0.99998 | 5 / 5 |
| yolo26n | fp32 | 1.0 | 5 / 5 |
| yolo26n-seg | fp16 | 0.99996 | 5 / 5 |
| yolo26n-seg | fp32 | 0.99999 | 5 / 5 |
| yolo11n-pose | fp16 | 0.99998 | 4 / 4 |
| yolo11n-pose | fp32 | 1.0 | 4 / 4 |
| yolo26n-pose | fp16 | 0.99998 | 4 / 4 |
| yolo26n-pose | fp32 | 1.0 | 4 / 4 |
| dfine-nano | fp16 | 0.99995 | 5 / 5 |
| dfine-nano | fp32 | 1.0 | 5 / 5 |

## FPS

| 모델 | 정밀도 | 구성 | raw FPS | full FPS | 비고 | GPU 상태 |
|---|---|---|---|---|---|---|
| yolo26n | fp16 | batch=1 | 216.1 | 82.6 | 2.73 / 12.24 ms per batch | 720 MHz 57 C 9 W |
| yolo26n | fp16 | batch=2 | 221.1 | 124.8 | 8.46 / 16.25 ms per batch | 1140 MHz 57 C 15 W |
| yolo26n | fp16 | batch=4 | 333.2 | 152.0 | 10.10 / 26.36 ms per batch | 990 MHz 56 C 12 W |
| yolo26n | fp16 | batch=8 | 590.5 | 193.0 | 11.71 / 41.43 ms per batch | 795 MHz 56 C 14 W |
| yolo26n | fp16 | batch=16 | 407.6 | 216.7 | 33.05 / 73.94 ms per batch | 870 MHz 56 C 19 W |
| yolo26n | fp32 | batch=1 | 112.4 | 83.0 | 8.25 / 12.22 ms per batch | 1215 MHz 56 C 18 W |
| yolo26n | fp32 | batch=2 | 228.5 | 133.4 | 8.24 / 14.44 ms per batch | 1455 MHz 58 C 21 W |
| yolo26n | fp32 | batch=4 | 391.6 | 175.9 | 9.13 / 21.89 ms per batch | 2040 MHz 61 C 32 W |
| yolo26n | fp32 | batch=8 | 455.1 | 199.9 | 16.55 / 40.17 ms per batch | 1800 MHz 62 C 32 W |
| yolo26n | fp32 | batch=16 | 428.6 | 195.9 | 36.69 / 83.02 ms per batch | 2430 MHz 67 C 47 W |
| yolo26n | fp16 | streams=1 | 109.7 | 36.1 | 프로세스당 109.7~109.7 / 36.1~36.1 | 480 MHz 54 C 6 W |
| yolo26n | fp16 | streams=2 | 244.7 | 124.1 | 프로세스당 122.2~122.5 / 62.0~62.1 | 2430 MHz 56 C 22 W |
| yolo26n | fp16 | streams=4 | 359.6 | 258.8 | 프로세스당 88.9~91.3 / 64.5~64.9 | 2430 MHz 60 C 35 W |
| yolo26n | fp16 | streams=8 | 379.2 | 84.1 | 프로세스당 47.3~47.6 / 10.2~10.7 | 600 MHz 57 C 10 W |
| yolo26n-seg | fp16 | batch=1 | 41.9 | 9.8 | 20.53 / 89.55 ms per batch | 210 MHz 54 C 4 W |
| yolo26n-seg | fp16 | batch=2 | 145.5 | 40.1 | 12.72 / 48.40 ms per batch | 450 MHz 53 C 7 W |
| yolo26n-seg | fp16 | batch=4 | 263.6 | 42.3 | 13.58 / 93.75 ms per batch | 495 MHz 53 C 7 W |
| yolo26n-seg | fp16 | batch=8 | 303.0 | 46.4 | 22.41 / 175.61 ms per batch | 555 MHz 53 C 7 W |
| yolo26n-seg | fp16 | batch=16 | 369.1 | 52.3 | 40.59 / 302.57 ms per batch | 450 MHz 53 C 12 W |
| yolo26n-seg | fp32 | batch=1 | 92.0 | 35.8 | 10.46 / 27.92 ms per batch | 855 MHz 54 C 8 W |
| yolo26n-seg | fp32 | batch=2 | 148.2 | 40.6 | 12.58 / 49.45 ms per batch | 765 MHz 54 C 8 W |
| yolo26n-seg | fp32 | batch=4 | 216.7 | 38.8 | 16.51 / 103.83 ms per batch | 420 MHz 54 C 12 W |
| yolo26n-seg | fp32 | batch=8 | 164.2 | 45.6 | 43.46 / 175.67 ms per batch | 525 MHz 54 C 13 W |
| yolo26n-seg | fp32 | batch=16 | 238.3 | 49.6 | 64.21 / 326.38 ms per batch | 900 MHz 56 C 17 W |
| yolo26n-seg | fp16 | streams=1 | 84.1 | 10.6 | 프로세스당 84.1~84.1 / 10.6~10.6 | 210 MHz 51 C 3 W |
| yolo26n-seg | fp16 | streams=2 | 214.2 | 33.1 | 프로세스당 107.0~107.3 / 16.6~16.6 | 420 MHz 52 C 5 W |
| yolo26n-seg | fp16 | streams=4 | 306.1 | 68.0 | 프로세스당 76.1~77.1 / 17.0~17.1 | 600 MHz 52 C 8 W |
| yolo26n-seg | fp16 | streams=8 | 284.2 | 64.4 | 프로세스당 35.3~35.8 / 7.6~8.6 | 240 MHz 52 C 4 W |
| yolo11n-pose | fp16 | batch=1 | 87.8 | 60.1 | 8.60 / 16.68 ms per batch | 495 MHz 51 C 7 W |
| yolo11n-pose | fp16 | batch=2 | 204.1 | 90.9 | 8.68 / 21.91 ms per batch | 825 MHz 52 C 12 W |
| yolo11n-pose | fp16 | batch=4 | 369.2 | 112.2 | 9.89 / 35.11 ms per batch | 735 MHz 53 C 9 W |
| yolo11n-pose | fp16 | batch=8 | 536.3 | 118.0 | 13.48 / 68.02 ms per batch | 480 MHz 54 C 12 W |
| yolo11n-pose | fp16 | batch=16 | 490.3 | 131.3 | 27.98 / 122.73 ms per batch | 675 MHz 54 C 13 W |
| yolo11n-pose | fp32 | batch=1 | 118.6 | 58.0 | 8.16 / 17.00 ms per batch | 915 MHz 54 C 13 W |
| yolo11n-pose | fp32 | batch=2 | 193.2 | 85.5 | 9.12 / 23.29 ms per batch | 1005 MHz 54 C 13 W |
| yolo11n-pose | fp32 | batch=4 | 369.2 | 102.4 | 9.70 / 39.41 ms per batch | 960 MHz 55 C 15 W |
| yolo11n-pose | fp32 | batch=8 | 301.6 | 111.9 | 22.82 / 72.30 ms per batch | 960 MHz 56 C 20 W |
| yolo11n-pose | fp32 | batch=16 | 354.6 | 128.1 | 41.86 / 123.89 ms per batch | 1470 MHz 58 C 25 W |
| yolo11n-pose | fp16 | streams=1 | 98.8 | 38.6 | 프로세스당 98.8~98.8 / 38.6~38.6 | 285 MHz 52 C 3 W |
| yolo11n-pose | fp16 | streams=2 | 241.1 | 93.0 | 프로세스당 120.2~120.9 / 46.5~46.6 | 885 MHz 53 C 13 W |
| yolo11n-pose | fp16 | streams=4 | 359.0 | 156.3 | 프로세스당 89.5~90.2 / 38.9~39.2 | 2430 MHz 55 C 22 W |
| yolo11n-pose | fp16 | streams=8 | 303.8 | 161.6 | 프로세스당 37.6~38.3 / 20.1~20.4 | 450 MHz 53 C 19 W |
| yolo26n-pose | fp16 | batch=1 | 98.6 | 69.9 | 8.02 / 14.14 ms per batch | 645 MHz 52 C 8 W |
| yolo26n-pose | fp16 | batch=2 | 169.5 | 117.0 | 8.50 / 17.16 ms per batch | 885 MHz 53 C 12 W |
| yolo26n-pose | fp16 | batch=4 | 300.8 | 171.7 | 9.51 / 23.28 ms per batch | 885 MHz 53 C 13 W |
| yolo26n-pose | fp16 | batch=8 | 644.9 | 212.3 | 10.58 / 37.77 ms per batch | 870 MHz 54 C 14 W |
| yolo26n-pose | fp16 | batch=16 | 630.8 | 222.8 | 20.55 / 72.66 ms per batch | 900 MHz 55 C 19 W |
| yolo26n-pose | fp32 | batch=1 | 111.3 | 91.2 | 8.71 / 10.12 ms per batch | 1635 MHz 56 C 21 W |
| yolo26n-pose | fp32 | batch=2 | 249.6 | 140.5 | 7.66 / 13.21 ms per batch | 2055 MHz 59 C 30 W |
| yolo26n-pose | fp32 | batch=4 | 412.6 | 214.2 | 8.81 / 17.31 ms per batch | 2430 MHz 67 C 48 W |
| yolo26n-pose | fp32 | batch=8 | 507.8 | 367.7 | 15.28 / 20.41 ms per batch | 2415 MHz 69 C 55 W |
| yolo26n-pose | fp32 | batch=16 | 404.1 | 217.4 | 38.08 / 72.32 ms per batch | 2265 MHz 66 C 55 W |
| yolo26n-pose | fp16 | streams=1 | 110.6 | 48.1 | 프로세스당 110.6~110.6 / 48.2~48.2 | 210 MHz 55 C 3 W |
| yolo26n-pose | fp16 | streams=2 | 248.8 | 288.4 | 프로세스당 123.4~125.5 / 143.4~145.0 | 2430 MHz 62 C 40 W |
| yolo26n-pose | fp16 | streams=4 | 334.9 | 208.9 | 프로세스당 80.9~85.4 / 52.1~52.3 | 2430 MHz 59 C 24 W |
| yolo26n-pose | fp16 | streams=8 | 351.6 | 216.8 | 프로세스당 43.6~44.3 / 26.9~27.2 | 480 MHz 55 C 14 W |
| dfine-nano | fp16 | batch=1 | 101.2 | 113.3 | 7.85 / 8.74 ms per batch | 1260 MHz 55 C 17 W |
| dfine-nano | fp16 | batch=2 | 234.3 | 218.3 | 7.48 / 9.26 ms per batch | 1755 MHz 57 C 25 W |
| dfine-nano | fp16 | batch=4 | 501.9 | 348.8 | 7.27 / 11.48 ms per batch | 2250 MHz 60 C 39 W |
| dfine-nano | fp16 | batch=8 | 787.1 | 489.7 | 9.36 / 16.36 ms per batch | 2415 MHz 66 C 56 W |
| dfine-nano | fp16 | batch=16 | 845.9 | 510.0 | 17.95 / 31.36 ms per batch | 2415 MHz 64 C 58 W |
| dfine-nano | fp32 | batch=1 | 130.0 | 121.7 | 7.21 / 8.50 ms per batch | 2415 MHz 64 C 41 W |
| dfine-nano | fp32 | batch=2 | 286.2 | 228.6 | 6.38 / 8.67 ms per batch | 2415 MHz 68 C 53 W |
| dfine-nano | fp32 | batch=4 | 372.0 | 278.6 | 10.22 / 14.40 ms per batch | 2415 MHz 71 C 67 W |
| dfine-nano | fp32 | batch=8 | 404.4 | 287.0 | 19.35 / 27.05 ms per batch | 2415 MHz 72 C 69 W |
| dfine-nano | fp32 | batch=16 | 385.7 | 284.0 | 41.09 / 56.41 ms per batch | 2415 MHz 72 C 68 W |
| dfine-nano | fp16 | streams=1 | 295.1 | 292.0 | 프로세스당 295.1~295.1 / 292.0~292.0 | 2430 MHz 59 C 34 W |
| dfine-nano | fp16 | streams=2 | 246.7 | 243.7 | 프로세스당 123.3~123.3 / 121.6~122.1 | 2430 MHz 60 C 39 W |
| dfine-nano | fp16 | streams=4 | 246.0 | 244.6 | 프로세스당 61.2~61.7 / 61.1~61.2 | 2430 MHz 61 C 23 W |
| dfine-nano | fp16 | streams=8 | 242.7 | 223.5 | 프로세스당 30.2~30.5 / 27.1~28.3 | 2415 MHz 64 C 31 W |

재실행: `python -u bench_trt.py`. PyTorch eager는 [RESULTS_LOCAL_GPU.md](RESULTS_LOCAL_GPU.md), NPU는 [RESULTS.md](RESULTS.md).
