import concurrent.futures
import threading
import time

import av
import cv2
import numpy as np
import torch

from .common import VIDEO, VIDEO_INFO, config, read_json, write_csv, write_json
from .model import DETECT, Engine, prepare_frame
from .rtsp import Identity, camera_name
from .runner import ARCHITECTURES, GpuSampler
from .tracking import Tracker
from .video import source_index


def decoded_frames(settings):
    with av.open(str(VIDEO)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = settings["decode_threads"]
        for index, frame in enumerate(container.decode(stream)):
            marker = source_index(frame)
            if marker != index:
                raise ValueError(f"Encoded source index {marker} differs from decoded position {index}")
            yield index, prepare_frame(frame, settings["input_size"])


def baseline(folder, seconds):
    folder.mkdir(parents=True, exist_ok=False)
    settings = config()
    video = read_json(VIDEO_INFO)
    engine = Engine(DETECT, 1)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    outputs = [engine.detect([image])[0] for _, image in decoded_frames(settings)]
    if len(outputs) != video["frames"]:
        raise ValueError("Baseline did not decode the full clip")
    fps = settings["fps"]
    total = len(outputs)
    # Skip frames on both sides of a known wrap. A missing source frame must
    # advance absolute time without being assigned to the next received frame.
    identity = Identity(total - 4, total, fps)
    observed = [total - 4, total - 3, total - 1, total + 2, total + 3]
    assigned = [identity.assign(i % total, (i - observed[0]) / fps)[0] for i in observed]
    assert assigned == observed and total not in assigned and total + 1 not in assigned
    bad = Identity(30, total, fps)
    bad.assign(30, 0.0)
    try:
        bad.assign(32, 1 / fps)
    except ValueError:
        pass
    else:
        raise RuntimeError("A source marker with an inconsistent PTS was accepted")
    events = []
    starts = []
    for i, seek in enumerate(settings["seek_seconds"]):
        tracker = Tracker(settings, video["content_box"])
        start = (seek + settings["warmup_seconds"]) * fps
        end = start + round(seconds * fps)
        starts.append(start)
        for absolute in range(seek * fps, end):
            loop, source = divmod(absolute, total)
            crossings, _ = tracker.update(absolute, loop, outputs[source])
            if crossings and absolute >= start:
                events.append({"camera": camera_name(i), "absolute": absolute, "source": source,
                               "loop": loop, "tracks": crossings})
    if not events:
        raise RuntimeError("Baseline produced no direction-crossing events")
    write_json(folder / "events.json", {
        "seconds": seconds, "start_ids": starts, "frame_count": total,
        "video_sha256": video["encoded_sha256"], "settings": settings, "events": events,
        "identity_gap_check": {"observed": observed, "assigned": assigned, "mismatched_pts_rejected": True},
    })
    print(f"Baseline: {len(outputs)} source frames, {len(events)} scheduled Seg frames")


def throughput(arch, folder, frames_per_camera):
    folder.mkdir(parents=True, exist_ok=False)
    settings = config()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    maximum = ARCHITECTURES[arch]
    groups = [[i] for i in range(6)] if arch == "A" else [range(6)]
    selected = np.linspace(0, read_json(VIDEO_INFO)["frames"] - 1, 96, dtype=int)
    source_set = set(selected)
    samples = [(source, image) for source, image in decoded_frames(settings) if source in source_set]
    engines = [Engine(DETECT, maximum) for _ in groups]
    for engine in engines:
        for batch in range(1, maximum + 1):
            for _ in range(7):
                engine.detect([samples[0][1]] * batch)
    jobs = [[(camera, index, *samples[(camera*13+index) % len(samples)])
             for index in range(frames_per_camera)] for camera in range(6)]
    barriers = threading.Barrier(len(groups) + 1)

    def consume(engine, cameras):
        pending = {camera: iter(jobs[camera]) for camera in cameras}
        ready = {camera: next(seq) for camera, seq in pending.items()}
        rows = []
        barriers.wait(timeout=10)
        while ready:
            batch = sorted(ready.values(), key=lambda item: (item[1], item[0]))[:maximum]
            for camera, _, _, _ in batch:
                following = next(pending[camera], None)
                if following is None:
                    del ready[camera]
                else:
                    ready[camera] = following
            begin = time.perf_counter()
            output = engine.detect([job[3] for job in batch])
            end = time.perf_counter()
            rows.extend({"camera": camera_name(cam), "input_index": index, "source": source,
                         "batch": len(batch), "begin": begin, "end": end, "boxes": len(boxes)}
                        for (cam, index, source, _), boxes in zip(batch, output, strict=True))
        return rows

    sampler = GpuSampler(settings["gpu_sample_ms"])
    sampler.thread.start()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(groups)) as pool:
            futures = [pool.submit(consume, engine, cameras) for engine, cameras in zip(engines, groups)]
            start = time.perf_counter()
            barriers.wait(timeout=10)
            rows = [row for future in futures for row in future.result()]
            end = max(row["end"] for row in rows)
    finally:
        sampler.close()
    samples = [row for row in sampler.rows if start <= row["time"] <= end]
    if sampler.error or not samples:
        raise RuntimeError(f"Offline GPU sampling failed: {sampler.error}")
    assert len(rows) == 6 * frames_per_camera
    results = {
        "arch": arch, "frames": len(rows), "duration_s": end-start, "fps": len(rows)/(end-start),
        "peak_vram_mib": max(row["vram_used_mib"] for row in samples),
        "gpu_mean_pct": float(np.mean([row["gpu_util_pct"] for row in samples])),
        "gpu_samples": len(samples), "cuda_streams": [engine.stream.cuda_stream for engine in engines],
        "includes": "CPU RGB planar layout, pinned H2D, CUDA normalization, TRT, D2H, confidence filter",
        "excludes": "video decode, resize/letterbox, tracking, segmentation, CUDA/model warmup",
    }
    write_csv(folder / "frames.csv", rows)
    write_csv(folder / "gpu.csv", samples)
    write_json(folder / "throughput.json", results)
    print(f"{arch}: {results['fps']:.2f} detect fps; {results['peak_vram_mib']:.0f} MiB", flush=True)
