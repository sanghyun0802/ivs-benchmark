# 인계 요약

실험 완료. 코드는 프로젝트 루트의 ivs/에 있고 전체 재실행 명령은 README.md 첫 부분에 있다.

- Windows 11 Home, Core Ultra 7 356H, RTX 5060 Laptop GPU 8151 MiB, 드라이버 591.74. uv 0.13.13, Python 3.12.16, PyTorch 2.9.1+cu128, Ultralytics 8.4.230, TensorRT 10.16.1.11, FFmpeg/FFprobe 9.1, MediaMTX 1.22.1. 드라이버 유지 및 uv sync --locked --check 통과.
- CUDA 행렬곱에서 85344.0을 확인했다. TensorRT FP16 탐지 1–4장과 Seg 한 장 실행 및 실제 마스크 생성 검증 완료. 모델 엔진과 가중치 해시는 assets/models/verification.json, 도구·Python 패키지 버전은 results/environment.json과 uv.lock에 있다.
- 6채널 RTSP는 2048×1536 25 FPS를 H.264 코덱 복사로 독립 송출하고 CPU로 디코딩했다. 코덱 복사로 영상 시작 위치를 돌려 FFmpeg 초기 seek·loop 타임스탬프 문제를 해결했다. 1채널 구독에서 실제 보행자 통과를 잡도록 기준선을 콘텐츠 x=74%로 변경했다. 이전 결과와 변경 이유는 BENCHMARK_SPEC.md에 남겼다.
- 1채널 cam01/원본 71번/반복 0에서 보행자 마스크 2,120픽셀. 기준선 근처 34프레임에서 동일 트랙 이벤트 1회. 실제 RTSP 기록에서 이벤트 프레임을 제외해도 후속 프레임으로 대체되지 않음을 확인했다.
- 무제한 동일 입력 탐지에서 A 346.32, B 235.09, C2 362.85, C4 539.48 FPS. 각 3,600장 완료.
- 실시간 조건별 3회, 총 24회, 60.063–60.205초. 탐지만 A/C2/C4는 매회 9,000장 완료. Seg 조건 C2/C4는 세 번째 반복에서 각각 2장이 종료 뒤 완료됐다. 모든 구조, 모든 Seg 반복에서 예정 6건을 전부 완료했다. B는 2·3회차에 모든 프레임을 수신하고도 탐지 큐가 가득 차 프레임을 폐기했다.
- A 대비 C2/C4 GPU 사용률 차이는 탐지만 −7.48/−9.19 %p, 탐지+Seg −6.32/−8.31 %p. 탐지+Seg에서 양쪽이 전량 완료한 두 반복은 −5.27/−7.56 %p다. A와 C의 가장 느린 카메라 p95 평균 및 범위는 결과 요약에 있다.
- 실제 송출 시작 시차와 배치 대기는 Windows 스케줄링·프로세스 시작 비용에 따라 변했다. 8 ms 지정에서 C4 수집 p95는 약 11 ms였고 cam01→cam06 FFmpeg 시작 호출 시차는 66.9–149.1 ms였다. 신뢰할 수 있는 송출 절대 시각을 확보하지 않아 지연 지표는 디코더 반환을 기준으로 한다.
- 미해결 오류 없음. 수동 송출 시작과 종료로 MediaMTX 1개와 FFmpeg 6개의 생성 및 정리를 검증했다.

## 후속 실험 목록

| 상태 | 실험 | 확인할 내용 |
|---|---|---|
| 완료 | 카메라별 엔진과 공유 엔진·카메라 간 배치 비교 | 6대 × 25 FPS에서 A/B/C2/C4의 GPU 사용률, VRAM, 처리량, 누락, 지연을 비교했다. |
| 다음 · 미실험 | C4 배치 대기시간 0·2·4·8 ms 교차 비교 | 기존 8 ms 실측을 기준으로 전체 작업량과 GPU 절감을 유지하면서 탐지 p95를 줄일 수 있는지 확인한다. |
| 미실험 | INT8 | FP16 기준과 처리량, GPU 사용률, VRAM, 출력 차이를 비교한다. |
| 미실험 | 모델 크기 변경 | nano 기준과 처리 비용 및 탐지·이벤트 결과 차이를 비교한다. |
| 미실험 | 탐지 프레임 간격 변경 | 매 프레임 탐지 기준과 비교해 처리 비용 및 기준선 이벤트 누락을 확인한다. |
| 미실험 | RTSP 해상도 변경 | 2048×1536 기준과 비교해 수신·디코딩·추론 비용 및 이벤트 결과 차이를 확인한다. |

## 최신 파일

- results/20261209-ivs-main/RESULTS_KO.md
- results/20261209-ivs-main/realtime-runs.csv
- results/20261209-ivs-main/realtime-cameras.csv
- results/20261209-ivs-main/output-checks.csv
- results/20261209-ivs-main/functional/cam01_71.jpg
- results/20261209-ivs-main/baseline/events.json
- results/rtsp-wrap-check-remux/gap-replay.json
- results/system-inventory.json
