# 로컬 GPU 확장 측정 (배치·병렬 프로세스, RNGD 8코어 비교용)

> **주의:** 측정 끝 무렵 스로틀링이 걸림(종료 직후 CPU YOLO26n 5.2 FPS, 정상은 약 27). 마지막 `dfine-nano` streams=4, 8 행은 신뢰하지 말 것. 모델별 최고 FPS는 같은 날 오전 측정(`20261222-104038-gpu-scale.json`)과 비슷함.

측정일: 2026-12-22 17:24. GPU `NVIDIA GeForce RTX 4060 Laptop GPU`, torch 2.10.0+cu128 (CUDA 12.8), fp32, PyTorch eager.

FPS는 초당 이미지 수. `batch=N`은 한 프로세스가 N장씩 추론, `streams=N`은 배치 1·CPU 1스레드 프로세스 N개(NPU 스크립트의 코어당 1프로세스와 같은 방식). `raw`는 추론 + 출력 CPU 복사, `full`은 CPU 후처리 포함. GPU 상태는 각 측정 직후 SM 클럭·온도·전력.

| 모델 | 구성 | raw FPS | full FPS | 비고 | GPU 상태 |
|---|---|---|---|---|---|
| yolo26n | batch=1 | 122.6 | 110.2 | 7.11 / 9.10 ms per batch | 1935 MHz 62 C 27 W |
| yolo26n | batch=2 | 251.0 | 194.6 | 7.21 / 10.26 ms per batch | 2415 MHz 68 C 48 W |
| yolo26n | batch=4 | 431.8 | 310.3 | 8.51 / 12.56 ms per batch | 2415 MHz 73 C 62 W |
| yolo26n | batch=8 | 433.2 | 301.8 | 18.33 / 26.05 ms per batch | 2370 MHz 75 C 65 W |
| yolo26n | batch=16 | 397.6 | 273.0 | 40.13 / 56.87 ms per batch | 2415 MHz 74 C 62 W |
| yolo26n | batch=32 | 369.2 | 262.3 | 86.18 / 120.27 ms per batch | 2385 MHz 76 C 25 W |
| yolo26n | streams=1 | 140.5 | 108.9 | 프로세스당 140.5~140.5 / 108.9~108.9 | 1875 MHz 65 C 27 W |
| yolo26n | streams=2 | 232.5 | 199.8 | 프로세스당 116.0~116.5 / 99.7~100.1 | 2415 MHz 65 C 43 W |
| yolo26n | streams=4 | 238.3 | 231.2 | 프로세스당 58.1~61.6 / 55.7~58.6 | 2415 MHz 68 C 25 W |
| yolo26n | streams=8 | 238.1 | 234.6 | 프로세스당 29.2~30.2 / 28.9~29.9 | 2415 MHz 69 C 41 W |
| yolo26n-seg | batch=1 | 98.4 | 71.6 | 8.97 / 13.75 ms per batch | 1605 MHz 67 C 24 W |
| yolo26n-seg | batch=2 | 174.2 | 105.7 | 10.42 / 18.69 ms per batch | 2145 MHz 68 C 34 W |
| yolo26n-seg | batch=4 | 286.6 | 140.4 | 13.41 / 28.01 ms per batch | 2415 MHz 72 C 48 W |
| yolo26n-seg | batch=8 | 281.4 | 142.9 | 28.37 / 55.64 ms per batch | 2415 MHz 73 C 50 W |
| yolo26n-seg | batch=16 | 261.4 | 134.4 | 60.95 / 117.15 ms per batch | 2415 MHz 72 C 50 W |
| yolo26n-seg | batch=32 | 247.1 | 131.4 | 129.15 / 243.08 ms per batch | 2415 MHz 71 C 49 W |
| yolo26n-seg | streams=1 | 114.3 | 47.0 | 프로세스당 114.3~114.3 / 47.0~47.0 | 900 MHz 62 C 15 W |
| yolo26n-seg | streams=2 | 188.5 | 92.6 | 프로세스당 93.3~95.2 / 46.3~46.3 | 2415 MHz 67 C 40 W |
| yolo26n-seg | streams=4 | 196.0 | 151.7 | 프로세스당 48.5~49.4 / 37.8~38.0 | 2415 MHz 71 C 51 W |
| yolo26n-seg | streams=8 | 192.7 | 179.7 | 프로세스당 23.5~24.5 / 22.0~23.6 | 2415 MHz 70 C 54 W |
| yolo11n-pose | batch=1 | 125.6 | 105.5 | 7.03 / 9.45 ms per batch | 1995 MHz 68 C 29 W |
| yolo11n-pose | batch=2 | 256.9 | 181.3 | 7.03 / 10.89 ms per batch | 2415 MHz 73 C 49 W |
| yolo11n-pose | batch=4 | 373.1 | 262.8 | 10.30 / 14.97 ms per batch | 2400 MHz 75 C 59 W |
| yolo11n-pose | batch=8 | 371.8 | 255.3 | 21.40 / 30.97 ms per batch | 2145 MHz 75 C 57 W |
| yolo11n-pose | batch=16 | 346.5 | 235.2 | 45.92 / 67.34 ms per batch | 2055 MHz 73 C 52 W |
| yolo11n-pose | batch=32 | 322.8 | 223.5 | 99.29 / 142.64 ms per batch | 2130 MHz 75 C 55 W |
| yolo11n-pose | streams=1 | 145.0 | 101.6 | 프로세스당 145.0~145.0 / 101.6~101.6 | 1965 MHz 65 C 25 W |
| yolo11n-pose | streams=2 | 232.5 | 186.5 | 프로세스당 115.9~116.6 / 92.9~93.6 | 2415 MHz 67 C 47 W |
| yolo11n-pose | streams=4 | 241.0 | 228.9 | 프로세스당 59.1~61.5 / 55.3~58.0 | 2415 MHz 68 C 24 W |
| yolo11n-pose | streams=8 | 238.4 | 230.3 | 프로세스당 29.2~30.3 / 28.2~29.6 | 2415 MHz 71 C 48 W |
| yolo26n-pose | batch=1 | 108.1 | 105.2 | 8.14 / 9.37 ms per batch | 2310 MHz 71 C 37 W |
| yolo26n-pose | batch=2 | 228.2 | 182.9 | 7.98 / 10.92 ms per batch | 2415 MHz 73 C 51 W |
| yolo26n-pose | batch=4 | 347.3 | 283.3 | 10.90 / 13.88 ms per batch | 2175 MHz 74 C 54 W |
| yolo26n-pose | batch=8 | 361.0 | 276.5 | 22.18 / 28.33 ms per batch | 1920 MHz 75 C 57 W |
| yolo26n-pose | batch=16 | 340.2 | 259.0 | 47.14 / 60.37 ms per batch | 1920 MHz 72 C 48 W |
| yolo26n-pose | batch=32 | 318.9 | 249.9 | 101.03 / 127.04 ms per batch | 1920 MHz 74 C 60 W |
| yolo26n-pose | streams=1 | 129.1 | 103.3 | 프로세스당 129.1~129.1 / 103.3~103.3 | 1995 MHz 67 C 30 W |
| yolo26n-pose | streams=2 | 203.3 | 183.2 | 프로세스당 101.1~102.2 / 90.8~92.3 | 2415 MHz 67 C 50 W |
| yolo26n-pose | streams=4 | 209.3 | 207.7 | 프로세스당 51.8~52.7 / 50.4~54.2 | 2415 MHz 69 C 25 W |
| yolo26n-pose | streams=8 | 207.2 | 201.9 | 프로세스당 24.9~26.7 / 25.1~25.6 | 2415 MHz 70 C 45 W |
| dfine-nano | batch=1 | 47.4 | 48.1 | 19.73 / 20.69 ms per batch | 1755 MHz 67 C 26 W |
| dfine-nano | batch=2 | 88.2 | 95.3 | 21.19 / 21.07 ms per batch | 2415 MHz 71 C 50 W |
| dfine-nano | batch=4 | 148.0 | 148.6 | 26.37 / 26.32 ms per batch | 2370 MHz 75 C 64 W |
| dfine-nano | batch=8 | 166.1 | 161.4 | 47.48 / 47.98 ms per batch | 2190 MHz 74 C 65 W |
| dfine-nano | batch=16 | 171.1 | 166.2 | 93.31 / 95.12 ms per batch | 2040 MHz 75 C 64 W |
| dfine-nano | batch=32 | 170.7 | 166.9 | 187.12 / 191.79 ms per batch | 2100 MHz 75 C 66 W |
| dfine-nano | streams=1 | 50.0 | 51.2 | 프로세스당 50.0~50.0 / 51.2~51.2 | 1710 MHz 62 C 23 W |
| dfine-nano | streams=2 | 88.1 | 87.5 | 프로세스당 43.9~44.1 / 43.6~44.0 | 2415 MHz 64 C 46 W |
| dfine-nano | streams=4 | 48.4 | 46.8 | 프로세스당 12.1~12.2 / 11.7~11.7 | 2430 MHz 59 C 24 W |
| dfine-nano | streams=8 | 45.1 | 43.2 | 프로세스당 5.6~5.7 / 5.3~5.4 | 210 MHz 53 C 6 W |

재실행: `python -u bench_local.py --gpu-scale`. 단일 스트림 비교는 [RESULTS_LOCAL.md](RESULTS_LOCAL.md), NPU는 [RESULTS.md](RESULTS.md).
