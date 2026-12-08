# Windows 다중 카메라 IVS 벤치마크

프로젝트 루트에서 PowerShell로 실행한다. 준비가 끝난 환경에서 사용하는 명령이다.

**1채널 검증**

```powershell
& .\.venv\Scripts\python.exe -u -m ivs verify
```

**전체 벤치마크 실행**

```powershell
& .\.venv\Scripts\python.exe -u -m ivs suite
```

전체 실행은 1채널 검증, A/B/C2/C4 무제한 처리량, 기준 이벤트 생성, 6채널 24회 측정 및 한국어 결과 생성 순서다. 실행 ID와 로그 경로가 콘솔에 표시된다. 같은 실행 폴더를 `suite --output results/<실행 폴더>`로 지정하면 검증된 결과를 재사용하고 나머지를 실행한다. 설정을 변경했다면 새 실행 폴더를 사용한다.

## 환경을 처음 준비할 때

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
```

이 프로세스에만 PowerShell 실행 정책을 적용한다. Windows x64에서 프로젝트의 `.tools`에 uv, FFmpeg/FFprobe, MediaMTX를 두고 uv의 사용자 영역 Python 3.12.16과 프로젝트 `.venv`를 사용한다. `pyproject.toml`과 `uv.lock`으로 설치 버전을 고정했다. CUDA용 PyTorch와 TensorRT 런타임은 용량이 수 GiB며 처음 다운로드에 시간이 걸린다. 기존 NVIDIA 드라이버를 사용한다. VS Code의 Python 인터프리터에서 프로젝트의 `.venv\Scripts\python.exe`를 선택한다.

`build`는 실제 CUDA 행렬곱, ONNX 변환, FP16 TensorRT 빌드, 탐지 배치 1~4 및 Seg 배치 1 실행을 검증한다. 엔진은 현재 GPU와 TensorRT에서 빌드하며, 다른 장치에서 재실험할 때는 해당 장치용 엔진을 생성한다. `assets/models/verification.json`에 엔진 및 체크포인트 해시와 출력 텐서 크기가 있다. `*.layers.json`은 TensorRT 레이어 점검 결과다. `results/environment.json`에 Python과 도구 버전을 저장한다.

[현재 PC의 GPU 및 기존 NVIDIA 도구 확인 결과](results/system-inventory.json)

## 로컬 송출

1채널 및 전체 벤치마크는 필요한 송출기를 직접 시작하고 정리한다. 송출만 띄워 별도로 확인할 때는 다음 명령을 사용한다.

```powershell
& .\.venv\Scripts\python.exe -m ivs publishers-start --channels 6
& .\.venv\Scripts\python.exe -m ivs publishers-stop
```

RTSP 주소는 `rtsp://127.0.0.1:8554/cam01`부터 `cam06`까지다. 변환본의 채널별 시작 위치는 0–5초이며 GOP 경계 기준으로 영상의 순서만 돌려 `.runtime/`에 코덱 복사본을 만든다. FFmpeg `-re -stream_loop -1 -c copy`로 채널별 독립 송출하고 `setts` 비트스트림 필터로 패킷 PTS/DTS를 25 FPS로 연속 부여한다. 종료 명령은 프로젝트가 기록한 PID, 시작 시각, 실행 파일 경로가 모두 일치하는 프로세스만 정리한다.

## 영상과 모델

| 구분 | 해상도 | FPS | 영상 정보 |
|---|---:|---:|---|
| Intel 원본 | 768×432 | 12 | H.264, 53.916667초, 실제 디코딩 647프레임 |
| 로컬 RTSP | 2048×1536 | 25 | H.264 yuv420p, 53.92초, 1,348프레임 |
| YOLO26 입력 | 640×640 | 25 입력/채널 | FP16 TensorRT 연산, letterbox, 공통 임계값 |

- Intel IoT DevKit의 `person-bicycle-car-detection.mp4`를 `assets/source/`에 그대로 보존했다. CC BY 4.0으로 제공된다. [Intel 원본 영상 및 라이선스](https://github.com/intel-iot-devkit/sample-videos)
- FFmpeg를 사용해 25 FPS, Lanczos 2048×1152, 상하 192 px 검정 패딩, libx264 CRF 20, 25프레임 GOP, B 프레임 0으로 한 번 변환했다. `assets/video.json`에 FFprobe 결과, 변환 명령과 양쪽 해시가 있다.
- 상단 패딩에 프레임 위치 마커와 반전 마커를 넣었다. RTSP 수신마다 RTP PTS의 프레임 차이와 마커 위치가 맞는지 검사한다. 프레임 ID는 독립 RTSP 연결의 카메라, 변환본 원본 위치, 반복 회차로 구성한다. 마커를 넣은 상단 패딩과 검사 기준선 사이에는 실제 영상 경계가 있다.
- 기준선은 콘텐츠 내부 x=74%, 콘텐츠 높이 1.5–98%다. 객체 박스 하단 중앙이 좌→우로 교차하는 것을 카메라별 클래스/IoU 추적으로 판정한다. 트랙 ID당 이벤트를 한 번 기록하고 영상 루프가 바뀌면 추적 상태를 초기화한다.
- `yolo26n.pt`와 `yolo26n-seg.pt`는 Ultralytics가 공개한 가중치를 사용한다. Seg는 같은 이벤트 프레임에서 검사 마스크 생성 비용을 측정한다. [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/)

## 실행 결과

현재 PC의 24회 실측을 확인할 수 있다. [한국어 결과 요약](results/20261209-ivs-main/RESULTS_KO.md) · [반복별 실측 CSV](results/20261209-ivs-main/realtime-runs.csv) · [1채널 이벤트 프레임](results/20261209-ivs-main/functional/cam01_71.jpg)

- `results/<실행 폴더>/RESULTS_KO.md` 한 파일에 실측 조건, 반복 통계, 출력 확인, 해석을 정리한다.
- 실행별 `frames.csv`, `batches.csv`, `gpu.csv`, `run.json`은 원시 수신·완료·샘플·배치 값이다. `realtime-cameras.csv`에서 카메라별 실제 수신 속도와 p50/p95/p99를 확인한다.
- `functional/`은 이벤트 JPG, 마스크 배열, 이벤트와 기준선 근처 트랙 기록이다. `baseline/events.json`은 6채널 고정 재생 이벤트 목록이다. 단계 상태와 최신 경로는 `HANDOFF.md`에 기록한다.
