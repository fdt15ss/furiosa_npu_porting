# 로컬 GPU TensorRT 측정 (RNGD 비교용)

측정일: 2026-12-22 17:53. GPU `NVIDIA GeForce RTX 4060 Laptop GPU`, TensorRT 11.5.0.63, torch 2.10.0+cu128 (CUDA 12.8). 엔진 입력 배치 1~16 (최적화 기준 8), 입출력은 fp32 텐서. `fp32` 엔진은 TensorRT 기본값이라 TF32 연산을 쓸 수 있음.

측정마다 앞뒤로 CPU 속도(YOLO26n CPU 추론, 기준 20 FPS 이상)를 확인하고, 느려졌거나 측정 중 속도가 흔들리면 회복을 기다려 그 항목만 다시 측정함. 전체 140회 중 재측정 1회, 끝까지 기준 미달 0회(⚠ 표시, 신뢰하지 말 것).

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
| yolo26n | fp16 | batch=1 | 395.4 | 264.5 | 2.35 / 3.44 ms per batch | 1605 MHz 58 C 23 W |
| yolo26n | fp16 | batch=2 | 667.1 | 408.6 | 2.80 / 4.36 ms per batch | 2430 MHz 54 C 27 W |
| yolo26n | fp16 | batch=4 | 941.8 | 541.5 | 3.97 / 6.76 ms per batch | 2430 MHz 58 C 26 W |
| yolo26n | fp16 | batch=8 | 1103.9 | 607.2 | 7.05 / 12.58 ms per batch | 2430 MHz 61 C 32 W |
| yolo26n | fp16 | batch=16 | 1084.0 | 638.7 | 14.56 / 24.54 ms per batch | 2430 MHz 63 C 23 W |
| yolo26n | fp32 | batch=1 | 319.7 | 222.8 | 2.81 / 3.88 ms per batch | 2430 MHz 63 C 27 W |
| yolo26n | fp32 | batch=2 | 478.7 | 342.8 | 3.93 / 5.43 ms per batch | 2415 MHz 64 C 28 W |
| yolo26n | fp32 | batch=4 | 592.0 | 425.2 | 6.70 / 9.30 ms per batch | 2415 MHz 66 C 31 W |
| yolo26n | fp32 | batch=8 | 581.2 | 417.1 | 13.67 / 18.65 ms per batch | 2415 MHz 67 C 24 W |
| yolo26n | fp32 | batch=16 | 534.9 | 387.6 | 29.76 / 40.03 ms per batch | 2415 MHz 68 C 24 W |
| yolo26n | fp16 | streams=1 | 354.9 | 241.0 | 프로세스당 354.9~354.9 / 241.0~241.0 | 2325 MHz 62 C 22 W |
| yolo26n | fp16 | streams=2 | 374.3 | 293.4 | 프로세스당 186.9~187.4 / 144.2~149.2 | 2430 MHz 62 C 23 W |
| yolo26n | fp16 | streams=4 | 354.5 | 353.9 | 프로세스당 85.7~91.1 / 87.7~89.2 | 2430 MHz 62 C 23 W |
| yolo26n | fp16 | streams=8 | 349.6 | 335.0 | 프로세스당 42.2~45.0 / 40.1~43.3 | 2430 MHz 64 C 23 W |
| yolo26n-seg | fp16 | batch=1 | 286.5 | 134.3 | 2.94 / 7.01 ms per batch | 1020 MHz 61 C 16 W |
| yolo26n-seg | fp16 | batch=2 | 444.6 | 165.9 | 4.01 / 11.61 ms per batch | 915 MHz 61 C 15 W |
| yolo26n-seg | fp16 | batch=4 | 593.1 | 181.9 | 6.35 / 21.42 ms per batch | 1320 MHz 62 C 17 W |
| yolo26n-seg | fp16 | batch=8 | 681.0 | 188.8 | 11.60 / 41.67 ms per batch | 855 MHz 61 C 14 W |
| yolo26n-seg | fp16 | batch=16 | 684.3 | 208.2 | 23.02 / 76.28 ms per batch | 1035 MHz 62 C 16 W |
| yolo26n-seg | fp32 | batch=1 | 216.4 | 124.7 | 4.11 / 7.52 ms per batch | 2430 MHz 64 C 28 W |
| yolo26n-seg | fp32 | batch=2 | 321.6 | 158.2 | 5.90 / 12.26 ms per batch | 2415 MHz 66 C 31 W |
| yolo26n-seg | fp32 | batch=4 | 377.8 | 161.9 | 10.46 / 24.10 ms per batch | 2415 MHz 66 C 26 W |
| yolo26n-seg | fp32 | batch=8 | 373.9 | 171.1 | 21.26 / 46.33 ms per batch | 2415 MHz 67 C 28 W |
| yolo26n-seg | fp32 | batch=16 | 346.8 | 164.6 | 45.82 / 95.84 ms per batch | 2415 MHz 67 C 24 W |
| yolo26n-seg | fp16 | streams=1 | 288.8 | 65.9 | 프로세스당 288.8~288.8 / 65.9~65.9 | 465 MHz 60 C 8 W |
| yolo26n-seg | fp16 | streams=2 | 323.1 | 117.1 | 프로세스당 161.3~161.8 / 58.3~58.8 | 930 MHz 59 C 13 W |
| yolo26n-seg | fp16 | streams=4 | 326.5 | 201.1 | 프로세스당 80.4~83.3 / 49.3~50.9 | 2430 MHz 63 C 23 W |
| yolo26n-seg | fp16 | streams=8 | 330.3 | 249.5 | 프로세스당 40.3~42.1 / 28.0~33.6 | 2430 MHz 64 C 24 W |
| yolo11n-pose | fp16 | batch=1 | 361.9 | 224.8 | 2.42 / 3.98 ms per batch | 2430 MHz 64 C 25 W |
| yolo11n-pose | fp16 | batch=2 | 587.0 | 337.6 | 3.07 / 5.57 ms per batch | 2430 MHz 65 C 26 W |
| yolo11n-pose | fp16 | batch=4 | 833.9 | 419.4 | 4.51 / 8.92 ms per batch | 2415 MHz 65 C 33 W |
| yolo11n-pose | fp16 | batch=8 | 958.9 | 465.0 | 8.21 / 16.82 ms per batch | 2415 MHz 66 C 31 W |
| yolo11n-pose | fp16 | batch=16 | 954.5 | 451.9 | 16.66 / 34.52 ms per batch | 2415 MHz 67 C 24 W |
| yolo11n-pose | fp32 | batch=1 | 295.5 | 214.7 | 3.06 / 4.46 ms per batch | 2415 MHz 67 C 27 W |
| yolo11n-pose | fp32 | batch=2 | 442.1 | 288.5 | 4.33 / 6.67 ms per batch | 2415 MHz 67 C 29 W |
| yolo11n-pose | fp32 | batch=4 | 499.2 | 318.8 | 7.96 / 12.07 ms per batch | 2415 MHz 68 C 30 W |
| yolo11n-pose | fp32 | batch=8 | 486.3 | 313.6 | 16.35 / 24.97 ms per batch | 2415 MHz 68 C 24 W |
| yolo11n-pose | fp32 | batch=16 | 462.4 | 304.4 | 34.42 / 51.53 ms per batch | 2415 MHz 68 C 24 W |
| yolo11n-pose | fp16 | streams=1 | 386.6 | 203.9 | 프로세스당 386.6~386.6 / 203.9~203.9 | 1185 MHz 62 C 17 W |
| yolo11n-pose | fp16 | streams=2 | 392.9 | 279.9 | 프로세스당 195.0~197.9 / 138.7~141.3 | 2430 MHz 63 C 24 W |
| yolo11n-pose | fp16 | streams=4 | 384.3 | 365.0 | 프로세스당 95.2~97.1 / 89.6~93.3 | 2415 MHz 64 C 23 W |
| yolo11n-pose | fp16 | streams=8 | 395.9 | 367.8 | 프로세스당 49.1~50.0 / 45.0~46.8 | 2415 MHz 65 C 24 W |
| yolo26n-pose | fp16 | batch=1 | 360.3 | 267.4 | 2.36 / 3.46 ms per batch | 2415 MHz 65 C 25 W |
| yolo26n-pose | fp16 | batch=2 | 599.9 | 381.0 | 2.92 / 4.45 ms per batch | 2415 MHz 65 C 27 W |
| yolo26n-pose | fp16 | batch=4 | 890.8 | 561.1 | 4.17 / 6.53 ms per batch | 2415 MHz 67 C 28 W |
| yolo26n-pose | fp16 | batch=8 | 1051.2 | 663.8 | 7.48 / 11.89 ms per batch | 2415 MHz 68 C 26 W |
| yolo26n-pose | fp16 | batch=16 | 1027.2 | 657.7 | 15.48 / 24.00 ms per batch | 2415 MHz 68 C 32 W |
| yolo26n-pose | fp32 | batch=1 | 277.8 | 222.5 | 3.16 / 4.18 ms per batch | 2415 MHz 68 C 35 W |
| yolo26n-pose | fp32 | batch=2 | 413.5 | 323.6 | 4.65 / 5.85 ms per batch | 2415 MHz 68 C 35 W |
| yolo26n-pose | fp32 | batch=4 | 484.1 | 377.8 | 8.17 / 10.34 ms per batch | 2415 MHz 69 C 34 W |
| yolo26n-pose | fp32 | batch=8 | 492.2 | 376.7 | 16.20 / 20.63 ms per batch | 2415 MHz 69 C 24 W |
| yolo26n-pose | fp32 | batch=16 | 460.5 | 365.5 | 34.76 / 43.22 ms per batch | 2415 MHz 69 C 25 W |
| yolo26n-pose | fp16 | streams=1 | 361.1 | 223.0 | 프로세스당 361.1~361.1 / 223.0~223.0 | 1275 MHz 63 C 15 W |
| yolo26n-pose | fp16 | streams=2 | 344.3 | 298.0 | 프로세스당 171.9~172.5 / 148.0~150.0 | 2430 MHz 63 C 24 W |
| yolo26n-pose | fp16 | streams=4 | 329.8 | 337.9 | 프로세스당 79.8~84.3 / 83.2~85.0 | 2430 MHz 63 C 23 W |
| yolo26n-pose | fp16 | streams=8 | 292.9 | 319.7 | 프로세스당 34.1~37.9 / 38.6~41.5 | 2430 MHz 65 C 24 W |
| dfine-nano | fp16 | batch=1 | 308.7 | 305.3 | 2.86 / 3.03 ms per batch | 2430 MHz 65 C 26 W |
| dfine-nano | fp16 | batch=2 | 501.8 | 496.5 | 3.76 / 3.80 ms per batch | 2415 MHz 66 C 34 W |
| dfine-nano | fp16 | batch=4 | 797.5 | 690.1 | 4.88 / 5.63 ms per batch | 2415 MHz 68 C 31 W |
| dfine-nano | fp16 | batch=8 | 917.4 | 795.9 | 8.62 / 9.86 ms per batch | 2415 MHz 68 C 24 W |
| dfine-nano | fp16 | batch=16 | 866.8 | 765.7 | 18.42 / 20.48 ms per batch | 2415 MHz 69 C 24 W |
| dfine-nano | fp32 | batch=1 | 234.5 | 229.5 | 4.01 / 4.27 ms per batch | 2415 MHz 69 C 28 W |
| dfine-nano | fp32 | batch=2 | 340.2 | 317.9 | 5.77 / 6.24 ms per batch | 2415 MHz 69 C 39 W |
| dfine-nano | fp32 | batch=4 | 377.8 | 356.4 | 10.46 / 11.09 ms per batch | 2415 MHz 69 C 25 W |
| dfine-nano | fp32 | batch=8 | 395.9 | 371.9 | 20.25 / 21.26 ms per batch | 2415 MHz 69 C 24 W |
| dfine-nano | fp32 | batch=16 | 374.4 | 354.2 | 42.73 / 45.07 ms per batch | 2325 MHz 69 C 23 W |
| dfine-nano | fp16 | streams=1 | 299.7 | 285.3 | 프로세스당 299.7~299.7 / 285.3~285.3 | 585 MHz 62 C 9 W |
| dfine-nano | fp16 | streams=2 | 246.5 | 240.1 | 프로세스당 122.8~123.6 / 119.6~120.4 | 2430 MHz 61 C 23 W |
| dfine-nano | fp16 | streams=4 | 244.0 | 241.2 | 프로세스당 60.8~61.1 / 60.0~60.6 | 2430 MHz 61 C 23 W |
| dfine-nano | fp16 | streams=8 | 237.9 | 229.1 | 프로세스당 29.4~30.0 / 27.8~29.0 | 2415 MHz 64 C 23 W |

재실행: `python -u bench_trt.py`. PyTorch eager는 [RESULTS_LOCAL_GPU.md](RESULTS_LOCAL_GPU.md), NPU는 [RESULTS.md](RESULTS.md).
