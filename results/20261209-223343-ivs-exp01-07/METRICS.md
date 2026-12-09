# 지표 정의

## 실행과 프레임

| 지표 | 정의 | 원자료 |
|---|---|---|
| scheduled, eligible | 채널별 예정 1,500 ID와 그중 탐지 간격을 적용해 탐지할 ID. 기준 프레임 간격 1이면 같은 수다. | frames.csv, run.json |
| received, not_received, received_after_cutoff | 측정 종료 시각까지 디코더가 반환한 예정 ID, 디코더 반환 기록이 없는 ID, 반환이 종료 시각보다 늦은 ID. | frames.csv |
| intentional_skip, ipc_drop, queue_drop | 지정 간격으로 제외한 수신 프레임, IPC 슬롯이 없어 버린 프레임, 탐지 FIFO에 공간이 없어 버린 프레임. 서로 겹치지 않는다. | frames.csv |
| done, completed_after, unfinished_after_drain | 컷오프까지 완료한 탐지, 컷오프 뒤 완료한 탐지, 큐를 비운 뒤에도 완료 기록이 없는 탐지. | frames.csv |
| queued_at_cutoff, in_flight_at_cutoff | 폐기되지 않은 예정 탐지 중 컷오프에서 미착수, 진행 중. 종료 후 완료 및 최종 미완료의 합과 대조한다. | frames.csv |
| completion_pct, received_pct | 각각 종료까지 탐지 완료 ÷ 예정 탐지, 종료까지 수신 ÷ 전체 예정 ID의 백분율. | frames.csv |
| detect_fps, received_fps, duration_s | 공통 실측 구간 초당 완료·수신 프레임과 구간 길이. 시작은 첫 채널 측정 진입, 종료는 마지막 채널의 경계와 60초 중 더 늦은 시각이다. | frames.csv, run.json |
| batch_1~4, batch_1~4_pct | 측정 구간에 제출한 탐지 배치의 실제 크기별 횟수와 비중. | batches.csv |
| batch_collect_wait_p95_ms, batch_oldest_age_p95_ms | 워커가 첫 준비 프레임을 인식한 후 배치 수집 시간과 가장 오래 기다린 멤버의 디코더 반환→제출 지연. | batches.csv |

## 시간과 자원

- `detection_p50/p95/p99_ms`는 디코더 반환 직후부터 탐지 결과의 CPU 반환과 추적 완료까지다. `worst_camera_p95_ms`는 각 실행에서 카메라별 p95의 최댓값이다. 분위수는 끝까지 완료한 프레임으로 NumPy 선형 보간을 사용한다.
- `predecode_detection_p50/p95/p99_ms`와 `worst_camera_predecode_p95_ms`의 시작은 디멀티플렉서가 내준 동일 PTS 패킷을 디코더에 넘기기 직전이다. `decode_window_p95_ms`는 그 시각부터 디코더 반환까지라 내부 대기와 GPU 경로의 호스트 다운로드를 포함한다. `decode_call_p95_ms`는 해당 출력이 반환된 디코더 호출의 호출 시간이다. 두 값은 지연이 있는 하드웨어 디코더에서 달라질 수 있다.
- `preprocess_p95_ms`는 640×640 호스트 BGR 변환·리사이즈·패딩 수행 시간이다. 실험 6은 추론 측 배치에서, 실험 7은 수신 프로세스에서 잰다. `ipc_metadata_p50/p95/p99_ms`는 공유 슬롯 기록 이후 메타데이터 발송 직전부터 추론 측 수신까지이며, 공유 슬롯에 대한 두 방향 메모리 복사는 포함 범위 밖이다. 모든 호스트 시각은 Windows의 시스템 공통 성능 카운터로 측정했다.
- `packet_matched_n`은 수신 프레임 중 PTS로 원본 압축 패킷 크기를 연결한 수다. `payload_per_camera_mbps`는 채널별 연결된 압축 H.264 패킷 바이트를 예정 측정 초로 나눈 Mbit/s의 채널 평균이다. TCP/IP·RTP 헤더와 네트워크 재전송은 포함 범위 밖이다. 영상 파일 컨테이너 속도는 각 변환본 FFprobe 자료에 있다.
- `gpu_pct`, `host_cpu_pct`, `nvdec_pct`는 약 200 ms 간격의 장치 전체 사용률 표본 평균이다. `vram_peak_mib`와 `gpu_temp_peak_c`는 같은 구간의 표본 최댓값이다. NVDEC은 실험 7에서 수집했으며 빈 값과 NVML 오류는 gpu.csv에서 확인할 수 있다.
- NVML 호출이 실패한 시각은 해당 실행의 `gpu-errors.csv`에 저장한다. 측정 구간에 예정된 장치 표본의 90% 미만이 유효하면 실행을 검산 대상에서 제외하고 오류를 기록한다.

## 이벤트와 검출 표본

- `seg_planned`, `seg_done`, `seg_nonempty`, `seg_after_cutoff`, `seg_queue_drop`은 고정 작업의 예정, 기한 내 완료, 비어 있지 않은 마스크, 종료 후 완료, Seg 큐 폐기다. `seg_p95_ms`는 종료까지 완료한 작업의 디코더 반환→Seg 출력 시간이다.
- `manual_event_*`는 수동 보행자 통과와 같은 카메라·루프의 클래스 0 추적 이벤트를 비교한다. 소스 프레임 73에서 ±5프레임인 탐지 중 가장 가까운 한 건을 매칭하고, 같은 창의 다른 건은 중복, 창 밖은 별도 출력으로 센다. 종료 이후의 출력은 독립 상태다. `manual_event_offset_mean_frames`는 매칭된 검출 ID에서 기준 ID를 뺀 값의 평균이다.
- `sample_scheduled`와 `sample_scored`는 수동 표본 전체와 종료 내 탐지 결과가 있는 표본이다. `sample_positive_detected`와 `sample_empty_false_person`은 각각 사람이 있는/없는 표본의 클래스 0 출력 유무다. `sample_manual_box_hits`는 IoU 0.5 이상인 수동 박스를 센다. 수동 박스와 겹치는 최적 관측 박스의 IoU·신뢰도를 저장한다. 영상 한 편의 표본이며 데이터셋 mAP의 분모와 범위가 다르다.
- `paired-output.csv`는 같은 반복·카메라·절대 ID의 클래스 0 출력을 기준 조건과 짝지은 표다. 동일 개체 수, 클래스, IoU ≥0.90, 신뢰도 차이 ≤0.05를 만족한 출력만 일치다. 출력이 없는 예정 표본은 성능·간격의 상태와 함께 읽는다.

## 집계와 추적

- 각 실행의 지표·단위·표본 수·원자료 상대 경로는 `metrics.csv`에 기록한다. 카메라별 지연의 표본 수는 해당 지연에 포함한 프레임 수다. 카운트 행은 집계 대상 모집단 크기, 자원 행은 해당 시계열 표본 수, 최장 카메라 지연 행은 기여한 카메라 수다.
- 실험별 표와 `graph-data.csv`는 반복값의 산술평균과 최소·최대 및 실행 ID를 담는다. 반복의 시간 표본을 합쳐 분위수를 다시 구하지 않는다. `paired-deltas.csv`는 같은 반복 번호끼리 비교하고 두 실행의 탐지 및 Seg 완료량 일치를 표시한다. 비율 지표의 차이는 %p다.
- `exp07-capacity.csv`가 실험 7 용량 그래프의 반복별 입력이다. 폐기 표시는 탐지 FIFO와 IPC 슬롯 폐기의 합에서 첫 관측 채널 수를 표시한다. 수신 누락과 종료 후 완료를 별도 열로 확인한다.
- 빈 값은 해당 지표의 계측 범위 밖이거나 표본이 없는 경우다. 상태와 오류 사유는 `status.csv`, 원자료 파일별 SHA-256은 `artifacts.csv`에 있다.
