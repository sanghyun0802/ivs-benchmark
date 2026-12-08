import collections
import csv
from statistics import mean

import numpy as np
from scipy.optimize import linear_sum_assignment

from .common import read_json, write_csv, write_json


ORDER = ("A", "B", "C2", "C4")
SUM_FIELDS = ("expected", "received", "done", "receive_loss", "queue_drops", "queued_at_end", "in_flight_at_end",
              "completed_after_end", "missed_at_end", "events", "events_done", "events_missed", "events_no_mask",
              "events_after_end", "events_receive_loss", "events_seg_queue_drops")


def read_csv(path):
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def stamp(row, key):
    return float(row[key]) if row[key] else float("inf")


def percentile(values, p):
    return float(np.percentile(values, p)) if len(values) else None


def latencies(rows, key):
    values = [(float(row[key]) - float(row["received"]))*1000 for row in rows]
    return {f"p{p}_ms": percentile(values, p) for p in (50, 95, 99)} | {"n": len(values)}


def realtime_stats(folder):
    meta = read_json(folder / "run.json")
    if meta["errors"]:
        raise ValueError(f"{folder.name} {meta['errors']}")
    rows = read_csv(folder / "frames.csv")
    gpu = read_csv(folder / "gpu.csv")
    batches = read_csv(folder / "batches.csv")
    end, start = meta["measure_end"], meta["measure_start"]
    channels = collections.defaultdict(list)
    identities = set()
    for row in rows:
        absolute = int(row["absolute"])
        key = row["camera"], absolute
        if key in identities or divmod(absolute, meta["frame_count"]) != (int(row["loop"]), int(row["source"])):
            raise ValueError(f"{folder.name}: duplicate or invalid frame identity {key}")
        identities.add(key)
        channels[row["camera"]].append(row)
    assert len(rows) == sum(b-a for a, b in zip(meta["start_ids"], meta["end_ids"], strict=True))
    seen_batch = {}
    for batch in batches:
        parts = [key.split(":") for key in batch["frames"].split("|")]
        if len(parts) != int(batch["size"]) or len({camera for camera, _ in parts}) != len(parts):
            raise ValueError(f"{folder.name}: invalid batch {batch['batch_id']}")
        for camera, index in parts:
            item = camera, int(index)
            if item in seen_batch:
                raise ValueError(f"{folder.name}: duplicate batch member {item}")
            seen_batch[item] = batch["batch_id"]
    cameras = []
    for index, (camera, sub) in enumerate(channels.items()):
        received = [row for row in sub if stamp(row, "received") <= end]
        completed = [row for row in received if stamp(row, "det_end") <= end]
        dropped = sum(int(row["queue_drop"]) for row in received)
        queued = sum(stamp(row, "det_start") > end and not int(row["queue_drop"]) for row in received)
        active = sum(stamp(row, "det_start") <= end < stamp(row, "det_end") for row in received)
        after = sum(end < stamp(row, "det_end") < float("inf") for row in received)
        events = [row for row in sub if int(row["seg_planned"])]
        event_done = [row for row in events if stamp(row, "seg_end") <= end]
        clocks = [float(row["received"]) for row in received]
        assert len(received) == len(completed) + dropped + queued + active
        assert completed == sorted(completed, key=lambda row: float(row["det_end"]))
        for row in event_done:
            assert stamp(row, "received") <= stamp(row, "det_end") <= stamp(row, "seg_start")
        cameras.append({
            "run": folder.name, "camera": camera, "expected": len(sub), "received": len(received),
            "received_span_fps": (len(clocks)-1)/(clocks[-1]-clocks[0]) if len(clocks) > 1 else None,
            "done": len(completed), "fps": len(completed)/(end-start),
            "receive_loss": len(sub)-len(received), "queue_drops": dropped, "queued_at_end": queued,
            "in_flight_at_end": active, "completed_after_end": after, "missed_at_end": len(sub)-len(completed),
            **latencies(completed, "det_end"),
            "events": len(events), "events_done": len(event_done), "events_missed": len(events)-len(event_done),
            "events_no_mask": sum(int(row["mask_count"]) == 0 for row in event_done),
            "events_after_end": sum(end < stamp(row, "seg_end") < float("inf") for row in events),
            "events_receive_loss": sum(stamp(row, "received") == float("inf") for row in events),
            "events_seg_queue_drops": sum(int(row["seg_drop"]) for row in events),
            "events_p95_ms": latencies(event_done, "seg_end")["p95_ms"],
            "window_start_id": meta["start_ids"][index], "window_end_id": meta["end_ids"][index],
        })
    completed = [row for row in rows if stamp(row, "det_end") <= end]
    events = [row for row in rows if stamp(row, "seg_end") <= end]
    assert all(seen_batch.get((row["camera"], int(row["absolute"]))) == row["batch_id"] for row in completed)
    worst = max(cameras, key=lambda camera: camera["p95_ms"] or -1)
    measured_batches = [row for row in batches if start <= float(row["submit_time"]) <= end]
    sizes = collections.Counter(int(row["size"]) for row in measured_batches)
    assert round(end-start, 4) >= meta["target_seconds"]
    sums = {key: sum(row[key] for row in cameras) for key in SUM_FIELDS}
    return {
        "run": folder.name, "arch": meta["arch"], "mode": meta["mode"], "duration_s": end-start,
        **sums, "fps": len(completed)/(end-start), "receive_fps": sums["received"]/(end-start),
        "worst_camera": worst["camera"], "worst_p95_ms": worst["p95_ms"], **latencies(completed, "det_end"),
        "events_p95_ms": latencies(events, "seg_end")["p95_ms"], "events_p95_n": len(events),
        "gpu_mean_pct": mean(float(row["gpu_util_pct"]) for row in gpu),
        "peak_vram_mib": max(float(row["vram_used_mib"]) for row in gpu),
        "cpu_mean_pct": mean(float(row["cpu_util_pct"]) for row in gpu),
        "peak_gpu_temp_c": max(float(row["gpu_temp_c"]) for row in gpu),
        "gpu_samples": len(gpu), "batch_count": len(measured_batches),
        **{f"batch_{i}": sizes[i] for i in range(1, 5)},
        "collect_p95_ms": percentile([float(row["collect_wait_ms"]) for row in measured_batches], 95),
        "oldest_batch_age_p95_ms": percentile([float(row["oldest_age_ms"]) for row in measured_batches], 95),
    }, cameras


def compare_output(run, task, key, first, second, masks_a=None, masks_b=None):
    a, b = np.asarray(first), np.asarray(second)
    minimum = delta = mask_iou = None
    matched = 0
    if len(a) and len(b):
        intersection = np.maximum(0, np.minimum(a[:, None, 2:4], b[None, :, 2:4])
                                  - np.maximum(a[:, None, :2], b[None, :, :2])).prod(axis=2)
        areas_a = (a[:, 2:4] - a[:, :2]).prod(axis=1)
        areas_b = (b[:, 2:4] - b[:, :2]).prod(axis=1)
        iou = intersection / np.maximum(areas_a[:, None] + areas_b[None, :] - intersection, 1e-9)
        same = a[:, None, 5] == b[None, :, 5]
        rows, cols = linear_sum_assignment(1 - np.where(same, iou, -10))
        valid = same[rows, cols]
        rows, cols = rows[valid], cols[valid]
        matched = len(rows)
        if matched:
            minimum = float(np.min(iou[rows, cols]))
            delta = float(np.max(np.abs(a[rows, 4] - b[cols, 4])))
            if masks_a is not None:
                am = np.unpackbits(masks_a[rows], axis=-1).astype(bool)
                bm = np.unpackbits(masks_b[cols], axis=-1).astype(bool)
                union = np.logical_or(am, bm).sum(axis=(1, 2))
                shared = np.logical_and(am, bm).sum(axis=(1, 2))
                mask_iou = float(np.min(np.divide(shared, union, out=np.ones_like(union, dtype=float), where=union > 0)))
    status = len(a) == len(b) == matched and (minimum is None or minimum >= .90 and delta <= .05)
    status &= mask_iou is None or mask_iou >= .90
    return {"run": run, "task": task, "frame": key, "a_count": len(a), "test_count": len(b),
            "status": "match" if status else "difference", "min_box_iou": minimum,
            "max_score_delta": delta, "min_mask_iou": mask_iou}


def output_checks(folder, metrics):
    rows = []
    for entry in metrics:
        run = entry["run"]
        if entry["arch"] == "A":
            continue
        repeat, _, mode = run.split("-")
        control, target = (folder / f"{repeat}-A-{mode}"), (folder / run)
        if not (control / "outputs.json").exists():
            continue
        a, b = [read_json(path / "outputs.json") for path in (control, target)]
        for key in sorted(a.keys() | b.keys()):
            result = compare_output(run, "detect", key, a.get(key, []), b.get(key, []))
            if key not in a or key not in b:
                result["status"] = "missing"
            rows.append(result)
        paths = [path / "seg-samples.npz" for path in (control, target)]
        if all(path.is_file() for path in paths):
            with np.load(paths[0]) as a, np.load(paths[1]) as b:
                ids = {k.removesuffix("_boxes") for k in set(a.files) | set(b.files) if k.endswith("_boxes")}
                for key in sorted(ids):
                    boxes, masks = f"{key}_boxes", f"{key}_masks"
                    if boxes in a and boxes in b:
                        rows.append(compare_output(run, "seg", key, a[boxes], b[boxes], a[masks], b[masks]))
                    else:
                        row = compare_output(run, "seg", key, a.get(boxes, []), b.get(boxes, []))
                        row["status"] = "missing"
                        rows.append(row)
    return rows


def span(values, digits=1):
    values = [v for v in values if v is not None]
    if not values:
        return "—"
    return f"{mean(values):.{digits}f} [{min(values):.{digits}f}–{max(values):.{digits}f}]"


def result_table(group, segmentation):
    headers = ["구조", "반복", "GPU %", "최대 VRAM MiB", "완료 FPS", "프레임 미완료", "최장 카메라 p95 ms"]
    keys = ["gpu_mean_pct", "peak_vram_mib", "fps", "missed_at_end", "worst_p95_ms"]
    if segmentation:
        headers += ["예정 Seg", "완료 Seg", "누락 Seg", "마스크 p95 ms"]
        keys += ["events", "events_done", "events_missed", "events_p95_ms"]
    lines = [table_row(headers), table_row(["---"] + ["---:"]*(len(headers)-1))]
    for arch in ORDER:
        rows = group[arch]
        lines.append(table_row([arch, len(rows), *[span([row[key] for row in rows], 2 if key == "fps" else 1)
                                                    for key in keys]]))
    return lines


def table_row(values):
    return "| " + " | ".join(map(str, values)) + " |"


def report(folder):
    manifest = read_json(folder / "manifest.json")
    env = read_json(folder / "environment.json")
    baseline = read_json(folder / "baseline" / "events.json")
    functional = read_json(folder / "functional" / "functional.json")
    settings = manifest["settings"]
    folders = sorted(path for path in folder.glob("r[0-9]*-*") if (path / "run.json").is_file())
    metrics, cameras = [], []
    launch_staggers = []
    for path in folders:
        per_run, per_camera = realtime_stats(path)
        metrics.append(per_run)
        cameras.extend(per_camera)
        launch_staggers.append(read_json(path / "run.json")["publisher_launch_stagger_ms"][-1])
    checks = output_checks(folder, metrics)
    throughput = [read_json(folder / f"throughput-{arch}" / "throughput.json") for arch in ORDER]
    write_csv(folder / "realtime-runs.csv", metrics)
    write_csv(folder / "realtime-cameras.csv", cameras)
    write_csv(folder / "output-checks.csv", checks)
    write_csv(folder / "throughput.csv", throughput)
    write_json(folder / "summary.json", {"realtime": metrics, "throughput": throughput})
    content = [
        "# Windows 6채널 IVS 벤치마크 결과", "",
        f"실행 폴더 {folder.name} · {env['nvidia_smi']} · Python {env['python'].split()[0]} · "
        f"PyTorch {env['packages']['torch']} · TensorRT {env['tensorrt']} · CUDA {env['cuda']}.", "",
        "6대 × 25 FPS(예정 150 FPS)에서 카메라별 엔진의 GPU 사용률·VRAM·지연을 공유 및 카메라 간 배치와 비교했다.", "",
    ]
    groups = {mode: {arch: [row for row in metrics if row["mode"] == mode and row["arch"] == arch]
                     for arch in ORDER} for mode in ("detect", "seg")}
    for mode, title in (("detect", "탐지만"), ("seg", "탐지 + 이벤트 Seg")):
        group = groups[mode]
        content.extend([f"## {title}", "", *result_table(group, mode == "seg"), ""])
        if not all(len(runs) == settings["repeats"] for runs in group.values()):
            content.extend(["계획한 반복 수를 채우지 못했다.", ""])
            continue
        for arch in ("C2", "C4"):
            c = [row["gpu_mean_pct"] for row in group[arch]]
            a = [row["gpu_mean_pct"] for row in group["A"]]
            b = [row["gpu_mean_pct"] for row in group["B"]]
            work = all((x["done"], x["events_done"]) == (y["done"], y["events_done"])
                       for x, y in zip(group["A"], group[arch], strict=True))
            delta_p95 = mean(row["worst_p95_ms"] for row in group[arch]) - mean(row["worst_p95_ms"] for row in group["A"])
            fluctuation = max(max(a)-min(a), max(c)-min(c))
            overlap = (min(a) <= max(c) and min(c) <= max(a)) or abs(mean(c)-mean(a)) <= fluctuation
            comparison = "반복별 탐지 및 Seg 완료 수가 동일했다." if work else "반복별 완료 작업량이 달랐다."
            variability = " GPU 차이가 반복 변동 범위에 있어 우열을 단정하지 않는다." if overlap else ""
            content.append(f"- {arch} GPU는 A 대비 {mean(c)-mean(a):+.2f} %p, B 대비 {mean(c)-mean(b):+.2f} %p, "
                           f"가장 느린 카메라 p95는 A 대비 {delta_p95:+.2f} ms였다. {comparison}{variability}")
            for reference in ("A", "B"):
                pairs = [(before, after) for before, after in zip(group[reference], group[arch], strict=True)
                         if all(run["missed_at_end"] == 0 and run["events_missed"] == 0 for run in (before, after))]
                if 0 < len(pairs) < settings["repeats"]:
                    delta = mean(after["gpu_mean_pct"] - before["gpu_mean_pct"] for before, after in pairs)
                    ids = ", ".join(before["run"].split("-")[0] for before, _ in pairs)
                    content.append(f"  - 예정 작업을 양쪽에서 모두 완료한 반복 {ids}의 {reference} 대비 GPU 변화는 "
                                   f"{delta:+.2f} %p였다. 표에는 전체 반복이 들어 있다.")
        content.append("")
    content.extend([
        "표는 평균 [최소–최대]다. 프레임 미완료는 예정 프레임 중 컷오프에 탐지가 끝나지 않은 장수다. "
        "카메라 지연은 각 실행에서 카메라별 p95 중 최댓값을 구했다.", "",
        "## 반복별 대조", "",
        table_row(["실행", "초", "GPU %", "수신 FPS", "완료", "수신 누락", "큐 폐기", "대기/처리 중",
                   "종료 후 완료", "최장 p95 카메라/지연", "Seg p95 표본"]),
        table_row(["---"] + ["---:"]*10),
    ])
    for row in metrics:
        content.append(table_row([
            row["run"], f"{row['duration_s']:.3f}", f"{row['gpu_mean_pct']:.2f}", f"{row['receive_fps']:.2f}",
            row["done"], row["receive_loss"], row["queue_drops"], f"{row['queued_at_end']}/{row['in_flight_at_end']}",
            row["completed_after_end"], f"{row['worst_camera']} / {row['worst_p95_ms']:.2f} ms", row["events_p95_n"],
        ]))
    losses = [row for row in metrics if row["missed_at_end"] or row["events_missed"]]
    if losses:
        content.append("")
        for row in losses:
            content.append(f"- {row['run']}은 예정 {row['expected']}장 중 {row['received']}장 수신, "
                           f"{row['done']}장 완료, 큐 폐기 {row['queue_drops']}장, "
                           f"컷오프에 대기·처리 중 {row['queued_at_end']+row['in_flight_at_end']}장이었다. "
                           f"Seg 이벤트 미완료는 {row['events_missed']}건이었다.")
    content.extend(["", "## 실제 배치", "",
                    table_row(["조건", "1장", "2장", "3장", "4장", "배치 수집 p95 ms", "가장 오래 기다린 프레임 p95 ms"]),
                    table_row(["---"] + ["---:"]*6)])
    for mode in ("detect", "seg"):
        for arch in ("C2", "C4"):
            runs = groups[mode][arch]
            sizes = [sum(row[f"batch_{i}"] for row in runs) for i in range(1, 5)]
            if sum(sizes):
                content.append(table_row([f"{arch}/{mode}", *[f"{n} ({100*n/sum(sizes):.1f}%)" for n in sizes],
                                          span([row["collect_p95_ms"] for row in runs]),
                                          span([row["oldest_batch_age_p95_ms"] for row in runs])]))
    content.extend([
        "", f"수집 타이머는 첫 프레임 수신으로부터 {settings['batch_wait_ms']} ms를 기한으로 사용했다. "
        "워커가 기한 경과를 확인하면 준비된 프레임을 제출한다. Windows 스레드 재개 지연과 이미 진행 중인 배치 때문에 "
        "실제 수집 및 수신 후 제출까지의 대기는 기한을 넘을 수 있다. 수집 시간은 워커가 첫 프레임을 확인한 뒤의 경과 시간이다.",
    ])
    content.extend(["", "## 무제한 탐지 처리량", "",
                    table_row(["구조", "완료 프레임", "처리량 FPS", "최대 VRAM MiB", "GPU 평균 %"]),
                    table_row(["---"]+["---:"]*4)])
    for row in throughput:
        content.append(table_row([row["arch"], row["frames"], f"{row['fps']:.2f}", f"{row['peak_vram_mib']:.0f}",
                                  f"{row['gpu_mean_pct']:.1f}"]))
    content.extend([
        "", "96개 시점의 동일 사전 디코딩·리사이즈 표본을 카메라별로 동일하게 반복 공급했다. CPU RGB 채널 배치, "
        "H2D, CUDA 정규화, TensorRT, D2H와 confidence 필터가 포함됐다. 영상 디코딩·리사이즈, 추적, 엔진 로딩과 "
        "워밍업을 제외했다. 마지막 CUDA 작업 완료까지 측정했다.", "",
        "## 기능과 출력 검증", "",
        f"- 1채널 RTSP 이벤트 {len(functional['events'])}개에서 각 마스크 수는 "
        f"{', '.join(str(row['mask_count']) for row in functional['events'])}개였다. 해당 트랙은 기준선 근처에서 "
        f"각각 {', '.join(map(str, functional['track_near_line_counts'].values()))}프레임 관측됐고 "
        "트랙별 이벤트는 한 번이었다. functional 폴더에 기준선과 Seg 마스크를 덧그린 프레임이 있다.",
        f"- 기준 실행은 카메라와 반복 회차를 포함한 Seg 프레임 {len(baseline['events'])}개를 고정했다. "
        "루프 양쪽에서 의도적으로 건너뛴 프레임 검증에서 다음 프레임은 자기 위치를 유지했다. "
        "마커와 PTS가 불일치하는 입력은 오류를 발생시켰다.",
        f"- 한 반복에서 예정 Seg가 전체 {len(baseline['events'])}건이므로 마스크 p95는 적은 표본의 관측값이다. "
        "공개 Seg의 현장 정상·불량 판정 정확도는 이번 실험 범위에서 제외했다.",
    ])
    for task in ("detect", "seg"):
        checked = [row for row in checks if row["task"] == task]
        count = collections.Counter(row["status"] for row in checked)
        minimum = min((row["min_box_iou"] for row in checked if row["min_box_iou"] is not None), default=0)
        delta = max((row["max_score_delta"] for row in checked if row["max_score_delta"] is not None), default=0)
        mask = min((row["min_mask_iou"] for row in checked if row["min_mask_iou"] is not None), default=None)
        mask_str = f", 마스크 IoU 최소 {mask:.4f}" if mask is not None else ""
        content.append(f"- {task} 표본 {len(checked)}건 중 일치 {count['match']}건, 차이 {count['difference']}건, "
                       f"누락 {count['missing']}건. 박스 IoU 최소 {minimum:.4f}, confidence 차이 최대 {delta:.4f}{mask_str}. "
                       "비교 기준은 객체 및 클래스 일치, 박스·마스크 IoU 0.90 이상, confidence 차이 0.05 이하다.")
    content.extend([
        "- 수신 ID 중복, source/loop 메타데이터, 배치 내 카메라 중복, 카메라별 탐지 완료 순서와 이벤트 시간 순서를 검사했다. "
        "카메라 연결·마커·배치 로그로 결과를 대조했다. 모든 카메라에 쓰인 동일한 원본 위치는 영상 자체가 동일하다.",
        "", "## 재현 조건", "",
        f"- 원본 H.264 768×432, 12 FPS, 53.917초, 647프레임. 변환본 H.264 2048×1536, {settings['fps']} FPS, "
        f"{manifest['video']['frames']}프레임. Lanczos 스케일과 검정 패딩으로 비율을 유지했다. "
        "[Intel 원본 및 CC BY 4.0](https://github.com/intel-iot-devkit/sample-videos).",
        f"- YOLO26n/YOLO26n-seg TensorRT FP16, 모델 입력 {settings['input_size']}×{settings['input_size']}, "
        f"confidence {settings['confidence']}, 최대 검출 {settings['max_det']}개. 탐지 프로파일 1~4장을 각각 실행했다. "
        "A는 독립 엔진·컨텍스트·CUDA 스트림, B는 공유 엔진/한 장, C2/C4는 공유 엔진의 카메라 간 최대 2/4장이다. "
        "Seg는 A에서 카메라별, B/C에서 별도 공유 엔진과 워커로 한 장씩 실행했다.",
        f"- CPU H.264 디코딩을 각 채널 독립 수행했다. TCP 수신 버퍼 요청 {settings['rtsp_buffer_bytes']:,} B, "
        f"카메라별 탐지·Seg 큐 {settings['queue_size']}장과 가득 찼을 때 새 항목 폐기, 배치 대기 상한 "
        f"{settings['batch_wait_ms']} ms. FFmpeg는 실시간 H.264 코덱 복사를 사용했다. "
        f"채널별 파일 시작 위치 {settings['seek_seconds']}초, 송출 프로세스 시작 시차 목표 {settings['start_delay_ms']} ms다.",
        f"- 최초 채널과 마지막 채널의 FFmpeg 시작 호출 시차는 {span(launch_staggers)} ms였다. "
        "Windows 프로세스 시작 비용으로 실제 시차는 목표값과 달랐다. 채널별 실제값은 실행별 run.json에 보존했다.",
        f"- 검사 기준선은 콘텐츠 x={settings['line']['x']:.0%}, "
        f"y={settings['line']['y_min']:.1%}–{settings['line']['y_max']:.0%}에 있다. 박스 하단 중앙의 좌→우 이동을 "
        "트랙당 한 번 기록했다. 1채널 첫 시도에서 중앙선 통과가 RTSP 구독 시작 전에 지나가 새 위치로 이동했다. "
        "6채널 모든 조건에서 새 위치와 동일한 기준 이벤트를 사용했다.",
        f"- 엔진 워밍업 뒤 RTSP에서도 {settings['warmup_seconds']}초 워밍업했다. 채널마다 예정 ID "
        f"{settings['measurement_seconds']*settings['fps']:,}개를 대조했다. 공통 구간은 첫 채널의 진입부터 마지막 종료 경계까지 "
        f"최소 {settings['measurement_seconds']}초다. 워커 종료 뒤 다음 조건을 별도 프로세스에서 실행했다.",
        "- TensorRT 컨텍스트의 activation 메모리는 각 아키텍처의 배치 범위에 맞춰 한 번 할당했다. "
        "Seg 워밍업에서 고정 이벤트 프레임의 마스크 경로를 컨텍스트별로 세 번 실행했다. "
        "계측된 Seg 완료는 결과·마스크 후처리 반환이며, 비어 있는 마스크는 별도 상태로 집계했다.",
        f"- NVML 전체 장치 nvmlDeviceGetUtilizationRates().gpu 평균, nvmlDeviceGetMemoryInfo().used 최대를 "
        f"{settings['gpu_sample_ms']} ms에 한 번 샘플링했다. 외부 GPU 활동도 포함될 수 있다. H.264 디코딩은 CPU에서 수행했다.",
        "- 지연 시작점은 PyAV 디코더가 프레임을 반환한 직후 perf_counter()다. 탐지 지연에 큐·배치 대기, 전처리, "
        "GPU 전송/실행, 출력 복사, confidence 필터·추적을 포함했다. Seg 지연은 같은 수신 시각부터 마스크 CPU 반환까지다. "
        "송출 시각을 신뢰성 있게 연결할 수 없어 송출 지연 측정은 생략했다. 40 ms는 입력 주기다.",
        "- A↔C는 배포 구조 전체 변경이며 B↔C는 공유 구조에서 배치를 추가한 효과다. "
        "A↔B에는 엔진 수와 동시 실행 방식 변화가 함께 포함된다.",
        "- 카메라별 p50·p95·p99, 수신 FPS 및 누락은 realtime-cameras.csv에 있다. 실행 폴더별 frames.csv, batches.csv, "
        "gpu.csv에 원시 계측을 보존했다. manifest.json과 environment.json에 도구·모델·설정·실행 순서를 기록했다.",
        "",
    ])
    rates = [row["received_span_fps"] for row in cameras if row["received_span_fps"] is not None]
    if rates:
        content.extend([
            f"실측 카메라별 수신은 {min(rates):.3f}–{max(rates):.3f} FPS였다. "
            "각 채널의 구간 내 수신 시각 차이로 계산했다.", "",
        ])
    content.extend([
        "## 다음 실험", "",
        "C4의 배치 대기 설정만 0·2·4·8 ms로 바꿔 같은 6채널을 교차 반복한다. "
        "이번 C4에서 수집 p95가 약 11 ms였으므로, 9,000장과 고정 Seg 이벤트를 구간 내 모두 처리하는 반복에서 "
        "GPU 사용률, 실제 배치 분포, 가장 느린 카메라 p95를 함께 비교한다.",
        "INT8, 모델 크기, 탐지 프레임 간격, RTSP 해상도는 별도의 후속 후보다.", "",
    ])
    (folder / "RESULTS_KO.md").write_text("\n".join(content), encoding="utf-8")
    print(f"Report: {folder / 'RESULTS_KO.md'}", flush=True)
