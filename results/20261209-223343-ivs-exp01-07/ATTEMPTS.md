# 재실행 기록

| 실행 | 처리 | 보존 위치 |
|---|---|---|
| 실험 1 `r1-A-seg` 첫 측정 | 최초 측정 구간에 실험 6 영상 준비와 수동 확인용 이미지 생성이 겹쳤다. 해당 조건을 재측정해 검산에 사용했다. | `exp01/attempts/r1-A-seg-overlap/`, `exp01/attempts/r1-A-seg-overlap.log`, `exp01-recheck.log` |
| 실험 1 `r3-B-detect` 첫 측정 | NVML이 `Unknown Error`를 반환했고 측정 구간 GPU 표본이 0건이었다. 확인 과정에서 Windows Modern Standby 상태 전환을 확인했다. 시스템과 디스플레이에 실행 중 전원 요청을 유지하고 해당 조건을 재측정했다. | `exp01/attempts/r3-B-detect-nvml/`, `exp01/attempts/r3-B-detect-nvml.log`, `power-events-recheck.json` |
| 실험 3 INT8 준비 첫 시도 | ONNX Runtime에 포함된 형태 추론이 한글 작업 경로의 중간 ONNX 파일을 생성하지 못했다. 네이티브 형태 추론과 양자화에 ASCII 임시 경로를 적용했다. | [준비 로그](prepare-int8.log) |
| 실험 3 INT8 준비 두 번째 시도 | ONNX Runtime의 중간 출력 제한 옵션이 해당 배수에 도달할 때 MinMax 표본을 버렸다. 제한 옵션을 제거한 뒤 같은 보정 영상의 192장을 사용해 엔진을 빌드했다. | [준비 로그](prepare-int8.log), [보정·엔진 검증](inputs/yolo26n-int8.json), [재실행 로그](campaign-retry-int8.log) |
| 실험 4 small 준비 첫 시도 | YOLO26s ONNX 내보내기는 성공했다. TensorRT의 `set_shape()`가 성공 시에도 `None`을 반환하는 API여서 빌드 전 검증이 잘못 실패했다. 프로파일 등록 결과를 검증하도록 수정했다. | `prepare-small.log`, `exp04/r*-small-fp16.log` |
| 실험 5 `r2-stride-1` 이후 일부 실험 5·6 실행 | FFmpeg 종료 대기 타임아웃이 다른 송출기와 MediaMTX 정리까지 차단했다. RTSP 포트 점유로 후속 일부 조건이 시작되지 못했다. PID·시작 시간·실행 파일을 확인해 이번 회차의 잔여 송출기를 정리했다. 정리 시 모든 소유 프로세스에 먼저 종료 신호를 보내고 원자료를 저장하도록 수정한 뒤 영향을 받은 반복을 재실행했다. | [송출기 확인 자료](exp05/failed-r2-stride-1-003458-298226/orphan-processes.json), [초기 종료 타임아웃 로그](exp05/failed-r2-stride-1.log-003458-300228), [실험 6 첫 1024 시도](exp06/failed-r1-rtsp-1024-004218-482643/run.json) |
| 실험 7 `r2-nvdec-10ch` 첫 시도 | NVDEC 초기화 중 여러 채널에서 `avcodec_send_packet()` 외부 라이브러리 오류가 발생했다. 재시도에서는 첫 유효 출력까지의 초기화 호출을 직렬화했다. 8초 워밍업 뒤에는 동일한 병렬 경로를 사용했고 15,000장을 완료했다. | [첫 시도 원자료](exp07/failed-r2-nvdec-10ch-004625-818516/run.json), [첫 시도 로그](exp07/failed-r2-nvdec-10ch.log-004625-820519), [재시도](exp07/r2-nvdec-10ch/run.json) |
| 실험 7 `r3-cpu-10ch` 첫 시도 | MediaMTX 시작 메시지와 RTSP 수신 대기 시작이 39초 벌어져 준비 단계가 타임아웃을 소모했다. 기록 구간은 37.533초였다. 송출기 시작을 마친 시각부터 완료를 기다리도록 변경한 뒤 15,000장을 완료했다. | [첫 원자료](exp07/failed-r3-cpu-10ch-004905-641993/run.json), [첫 로그](exp07/failed-r3-cpu-10ch.log-004905-642993), [재시도](exp07/r3-cpu-10ch/run.json) |
| 실험 7 `r3-nvdec-10ch` 첫 시도 | 두 채널의 `avcodec_send_packet()` 외부 라이브러리 오류로 중단했다. 초기화 호출을 직렬화한 재시도에서 15,000장을 완료했다. | [첫 시도 원자료](exp07/failed-r3-nvdec-10ch-005047-203208/run.json), [첫 시도 로그](exp07/failed-r3-nvdec-10ch.log-005047-203208), [재시도](exp07/r3-nvdec-10ch/run.json) |
