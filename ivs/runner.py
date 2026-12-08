import collections
import queue
import threading
import time

import av
import cv2
import numpy as np
import psutil
import pynvml as nvml
import torch

from .common import VIDEO, VIDEO_INFO, config, read_json, write_csv, write_json
from .model import DETECT, SEG, Engine, prepare_frame
from .rtsp import camera_name, receiver_threads, start_publishers, stop_processes
from .tracking import Tracker, line_coordinates
from .video import source_index


DETECTION_SAMPLES = {65, 100, 372, 415, 637, 685, 1068, 1150}
ARCHITECTURES = {"A": 1, "B": 1, "C2": 2, "C4": 4}


def warmup_sample(source, fps, size):
    with av.open(str(VIDEO)) as video:
        stream = video.streams.video[0]
        stream.codec_context.thread_count = 1
        video.seek(round(source / fps / stream.time_base), stream=stream, backward=True)
        for frame in video.decode(stream):
            if source_index(frame) == source:
                return prepare_frame(frame, size)
    raise ValueError(f"Seg warmup frame {source} was not decoded")


class FrameQueues:
    def __init__(self, channels, capacity):
        self.queues = [collections.deque() for _ in range(channels)]
        self.capacity = capacity
        self.condition = threading.Condition()
        self.closed = False

    def submit(self, frame, record):
        with self.condition:
            pending = self.queues[frame.camera]
            if len(pending) >= self.capacity or self.closed:
                if record is not None:
                    record["queue_drop"] = 1
                return
            pending.append((frame, record))
            self.condition.notify_all()

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()

    def batch(self, cameras, maximum, wait_seconds):
        with self.condition:
            started = None
            while True:
                ready = sorted(
                    (self.queues[camera][0] for camera in cameras if self.queues[camera]),
                    key=lambda item: item[0].received,
                )
                if not ready:
                    if self.closed:
                        return [], 0.0
                    self.condition.wait()
                    continue
                now = time.perf_counter()
                if started is None:
                    started = now
                remaining = ready[0][0].received + wait_seconds - now
                if len(ready) >= maximum or remaining <= 0 or self.closed:
                    for frame, _ in ready[:maximum]:
                        self.queues[frame.camera].popleft()
                    return ready[:maximum], (now - started) * 1000
                self.condition.wait(remaining)


class GpuSampler:
    def __init__(self, period_ms):
        self.period = period_ms / 1000
        self.stop = threading.Event()
        self.rows = []
        nvml.nvmlInit()
        pci = torch.cuda.get_device_properties(0)
        expected = torch.cuda.get_device_name(0)
        candidates = [nvml.nvmlDeviceGetHandleByIndex(i) for i in range(nvml.nvmlDeviceGetCount())]
        matches = [handle for handle in candidates if nvml.nvmlDeviceGetName(handle) == expected]
        if len(matches) != 1:
            raise RuntimeError(f"Cannot map CUDA device {pci} uniquely to NVML: {expected}")
        self.device = matches[0]
        self.thread = threading.Thread(target=self.sample, name="nvml-sampler", daemon=True)
        self.error = None

    def sample(self):
        psutil.cpu_percent()
        vm = 1024**2
        target = time.perf_counter()
        try:
            while not self.stop.is_set():
                usage = nvml.nvmlDeviceGetUtilizationRates(self.device)
                used = nvml.nvmlDeviceGetMemoryInfo(self.device).used
                self.rows.append({
                    "time": time.perf_counter(), "gpu_util_pct": usage.gpu,
                    "vram_used_mib": used / vm, "cpu_util_pct": psutil.cpu_percent(),
                    "gpu_temp_c": nvml.nvmlDeviceGetTemperature(self.device, nvml.NVML_TEMPERATURE_GPU),
                })
                target += self.period
                self.stop.wait(max(0, target - time.perf_counter()))
        except nvml.NVMLError as error:
            self.error = str(error)

    def close(self):
        self.stop.set()
        self.thread.join()
        nvml.nvmlShutdown()


def record_for(camera, absolute, total, planned):
    return {
        "camera": camera_name(camera), "absolute": absolute, "source": absolute % total,
        "loop": absolute // total, "pts": None, "received": None, "queue_drop": 0,
        "det_start": None, "det_end": None, "batch_id": None, "batch_size": None,
        "tracker_events": 0, "seg_planned": int(planned), "seg_drop": 0,
        "seg_start": None, "seg_end": None, "mask_count": None, "mask_pixels": None,
    }


class RealTime:
    def __init__(self, arch, mode, channels, seconds, folder, replay=None, functional=False):
        self.settings = config()
        self.video = read_json(VIDEO_INFO)
        self.total = self.video["frames"]
        self.arch, self.mode, self.channels, self.seconds = arch, mode, channels, seconds
        self.maximum = ARCHITECTURES[arch]
        self.folder, self.functional = folder, functional
        self.fps = self.settings["fps"]
        self.replay = None if replay is None else {
            (item["camera"], item["absolute"]) for item in replay["events"]
        }
        self.warm_seg_source = replay["events"][0]["source"] if replay is not None else 71
        warmup = 0 if functional else self.settings["warmup_seconds"]
        self.start_ids = [(self.settings["seek_seconds"][i] + warmup) * self.fps for i in range(channels)]
        self.end_ids = [start + round(seconds * self.fps) for start in self.start_ids]
        self.first = [None] * channels
        self.last = [None] * channels
        self.boundaries = [None] * channels
        self.starts = [None] * channels
        self.rows = [dict() for _ in range(channels)]
        self.receiver_info, self.errors = {}, []
        self.batches, self.outputs, self.seg_artifacts, self.nearby, self.live = [], {}, {}, [], []
        self.det_queues = FrameQueues(channels, self.settings["queue_size"])
        self.seg_queues = [queue.Queue(maxsize=self.settings["queue_size"]) for _ in range(channels)]
        self.seg_condition = threading.Condition()
        self.seg_closed = False
        self.stop = threading.Event()
        self.trackers = [Tracker(self.settings, self.video["content_box"]) for _ in range(channels)]
        self.batch_ids = iter(range(1, 1 << 30))
        if self.mode == "seg" and self.replay is None and not functional:
            raise ValueError("Event Seg measurement requires a fixed baseline replay")

    def received(self, frame):
        camera, absolute = frame.camera, frame.absolute
        if self.first[camera] is None:
            self.first[camera] = (absolute, frame.received)
        self.last[camera] = (absolute, frame.received)
        if absolute >= self.end_ids[camera]:
            if self.boundaries[camera] is None:
                self.boundaries[camera] = (absolute, frame.received)
            return
        row = None
        if absolute >= self.start_ids[camera]:
            if self.starts[camera] is None:
                self.starts[camera] = (absolute, frame.received)
            planned = self.replay is not None and (camera_name(camera), absolute) in self.replay
            row = record_for(camera, absolute, self.total, planned)
            row["received"], row["pts"] = frame.received, frame.pts
            self.rows[camera][absolute] = row
        self.det_queues.submit(frame, row)

    def detection_worker(self, engine, cameras):
        size = self.settings["input_size"]
        collect = self.settings["batch_wait_ms"] / 1000 if self.maximum > 1 else 0
        while True:
            chunk, wait_ms = self.det_queues.batch(cameras, self.maximum, collect)
            if not chunk:
                return
            start = time.perf_counter()
            batch_id = next(self.batch_ids)
            for _, row in chunk:
                if row is not None:
                    row.update(det_start=start, batch_id=batch_id, batch_size=len(chunk))
            images = [prepare_frame(frame.image, size) for frame, _ in chunk]
            boxes = engine.detect(images)
            gpu_output = time.perf_counter()
            if any(row is not None for _, row in chunk):
                self.batches.append({
                    "batch_id": batch_id, "size": len(chunk), "submit_time": start, "output_time": gpu_output,
                    "collect_wait_ms": wait_ms, "oldest_age_ms": (start - chunk[0][0].received)*1000,
                    "frames": "|".join(f"{camera_name(frame.camera)}:{frame.absolute}" for frame, _ in chunk),
                })
            for (frame, row), image, result in zip(chunk, images, boxes, strict=True):
                events, nearby = self.trackers[frame.camera].update(frame.absolute, frame.loop, result)
                if row is None:
                    continue
                row["det_end"] = time.perf_counter()
                row["tracker_events"] = len(events)
                key = f"{camera_name(frame.camera)}_{frame.absolute}"
                if events:
                    self.live.extend({"frame": key, **event} for event in events)
                if self.functional and nearby:
                    self.nearby.extend({"frame": key, **item} for item in nearby)
                if (frame.source in DETECTION_SAMPLES or row["seg_planned"]) and self.starts[frame.camera] is not None:
                    self.outputs[key] = result.tolist()
                if self.mode == "seg" and ((self.functional and events) or row["seg_planned"]):
                    row["seg_planned"] = 1
                    with self.seg_condition:
                        try:
                            self.seg_queues[frame.camera].put_nowait((image, row, key))
                        except queue.Full:
                            row["seg_drop"] = 1
                        self.seg_condition.notify_all()

    def segmentation_worker(self, engine, cameras):
        while True:
            with self.seg_condition:
                ready = [camera for camera in cameras if not self.seg_queues[camera].empty()]
                while not ready:
                    if self.seg_closed:
                        return
                    self.seg_condition.wait()
                    ready = [camera for camera in cameras if not self.seg_queues[camera].empty()]
                camera = min(ready, key=lambda i: self.seg_queues[i].queue[0][1]["received"])
                image, row, key = self.seg_queues[camera].get_nowait()
            row["seg_start"] = time.perf_counter()
            boxes, masks = engine.segment(image)
            row["seg_end"] = time.perf_counter()
            row["mask_count"] = int(np.count_nonzero(masks.any(axis=(1, 2))))
            row["mask_pixels"] = int(np.count_nonzero(masks))
            self.seg_artifacts[key] = (boxes, np.packbits(masks, axis=-1), image if self.functional else None)

    def launch_worker(self, label, work, *args):
        def wrapper():
            try:
                work(*args)
            except Exception as error:
                self.errors.append(f"{label}: {type(error).__name__}: {error}")
                self.stop.set()

        thread = threading.Thread(target=wrapper, name=label, daemon=True)
        thread.start()
        return thread

    def verify_architecture(self, engines):
        verify = {"detect_engines": len(engines["detect"]), "seg_engines": len(engines["seg"]),
                  "detect_streams": [engine.stream.cuda_stream for engine in engines["detect"]],
                  "seg_streams": [engine.stream.cuda_stream for engine in engines["seg"]],
                  "detect_activation_bytes": [engine.activation_bytes for engine in engines["detect"]],
                  "seg_activation_bytes": [engine.activation_bytes for engine in engines["seg"]]}
        assert len(set(verify["detect_streams"] + verify["seg_streams"])) == len(engines["detect"]) + len(engines["seg"])
        return verify

    def run(self):
        self.folder.mkdir(parents=True, exist_ok=False)
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        groups = [[i] for i in range(self.channels)] if self.arch == "A" else [range(self.channels)]
        engines = {"detect": [Engine(DETECT, self.maximum) for _ in groups],
                   "seg": [Engine(SEG, 1) for _ in groups] if self.mode == "seg" else []}
        architecture = self.verify_architecture(engines)
        image = np.zeros((self.settings["input_size"], self.settings["input_size"], 3), dtype=np.uint8)
        for engine in engines["detect"]:
            for batch in range(1, self.maximum + 1):
                for _ in range(3):
                    engine.detect([image] * batch)
        if engines["seg"]:
            warm_image = warmup_sample(self.warm_seg_source, self.fps, self.settings["input_size"])
            for engine in engines["seg"]:
                for _ in range(3):
                    engine.segment(warm_image)
        detection = [self.launch_worker(f"det-{i}", self.detection_worker, engine, cameras)
                     for i, (engine, cameras) in enumerate(zip(engines["detect"], groups))]
        segmentation = [self.launch_worker(f"seg-{i}", self.segmentation_worker, engine, cameras)
                        for i, (engine, cameras) in enumerate(zip(engines["seg"], groups))]
        sampler = GpuSampler(self.settings["gpu_sample_ms"])
        sampler.thread.start()
        publishers = []
        launches = []
        receivers = []
        cutoff = None
        initial = time.perf_counter()
        try:
            receivers = receiver_threads(self.channels, self.settings, self.total, self.stop,
                                         self.received, self.errors, self.receiver_info)
            launches = start_publishers(self.channels, self.settings, self.folder, publishers)
            print(f"{self.arch}/{self.mode}: {self.channels} RTSP publishers started", flush=True)
            timeout = initial + self.settings["warmup_seconds"] + self.seconds + 18
            while not self.stop.is_set() and time.perf_counter() < timeout:
                if self.errors:
                    break
                if all(self.starts) and all(self.boundaries):
                    start = min(entry[1] for entry in self.starts)
                    cutoff = max(start + self.seconds, max(entry[1] for entry in self.boundaries))
                    self.stop.wait(max(0, cutoff - time.perf_counter()))
                    break
                self.stop.wait(0.02)
            if cutoff is None:
                self.errors.append("One or more channels did not reach the planned end boundary")
                cutoff = time.perf_counter()
        except Exception as error:
            self.errors.append(f"Run: {type(error).__name__}: {error}")
            cutoff = time.perf_counter()
        finally:
            self.stop.set()
            for thread in receivers:
                thread.join(3)
            self.det_queues.close()
            for thread in detection:
                thread.join()
            with self.seg_condition:
                self.seg_closed = True
                self.seg_condition.notify_all()
            for thread in segmentation:
                thread.join()
            sampler.close()
            stop_processes([entry for _, entry in publishers])
        if sampler.error:
            self.errors.append(f"NVML: {sampler.error}")
        self.save(cutoff, initial, sampler.rows, architecture, launches)
        if self.errors:
            raise RuntimeError("; ".join(self.errors))

    def save(self, cutoff, initial, gpu, architecture, launches):
        starts = [entry[1] for entry in self.starts if entry is not None]
        start = min(starts, default=initial)
        rows = []
        for camera, (first, end) in enumerate(zip(self.start_ids, self.end_ids)):
            for absolute in range(first, end):
                recorded = self.rows[camera].get(absolute)
                if recorded is None:
                    planned = self.replay is not None and (camera_name(camera), absolute) in self.replay
                    recorded = record_for(camera, absolute, self.total, planned)
                rows.append(recorded)
        gpu_rows = [row for row in gpu if start <= row["time"] <= cutoff]
        write_csv(self.folder / "frames.csv", rows)
        write_csv(self.folder / "gpu.csv", gpu_rows)
        write_csv(self.folder / "batches.csv", sorted(self.batches, key=lambda row: row["batch_id"]))
        write_json(self.folder / "outputs.json", self.outputs)
        write_json(self.folder / "live-tracks.json", self.live)
        arrays = {}
        for key, (boxes, masks, image) in self.seg_artifacts.items():
            arrays[f"{key}_boxes"], arrays[f"{key}_masks"] = boxes, masks
            if image is not None:
                self.preview(key, image, boxes, masks)
        if arrays:
            np.savez_compressed(self.folder / "seg-samples.npz", **arrays)
        if self.functional:
            write_json(self.folder / "near-line.json", self.nearby)
        metadata = {
            "arch": self.arch, "mode": self.mode, "functional": self.functional, "channels": self.channels,
            "measure_start": start, "measure_end": cutoff, "target_seconds": self.seconds,
            "settings": self.settings, "frame_count": self.total, "start_ids": self.start_ids, "end_ids": self.end_ids,
            "receiver_first": self.first, "receiver_last": self.last, "window_first": self.starts,
            "window_end": self.boundaries, "receiver_info": self.receiver_info, "errors": self.errors,
            "publisher_launch_stagger_ms": [(t-launches[0])*1000 for t in launches], **architecture,
        }
        write_json(self.folder / "run.json", metadata)
        complete = sum(row["det_end"] is not None and row["det_end"] <= cutoff for row in rows)
        events = sum(row["seg_end"] is not None and row["seg_end"] <= cutoff for row in rows)
        print(f"{self.folder.name}: {complete}/{len(rows)} detection, {events} Seg, "
              f"{len(gpu_rows)} GPU samples, {cutoff-start:.3f} s, errors={self.errors}", flush=True)

    def preview(self, key, image, boxes, packed):
        canvas = image.copy()
        masks = np.unpackbits(packed, axis=-1, count=canvas.shape[1]).astype(bool)
        for box, mask in zip(boxes, masks, strict=True):
            canvas[mask] = 0.45*canvas[mask] + 0.55*np.array([80, 230, 20])
            x1, y1, x2, y2 = map(int, box[:4])
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (80, 230, 20), 1)
        x, y_min, y_max, _ = line_coordinates(self.settings, self.video["content_box"])
        cv2.line(canvas, (int(x), int(y_min)), (int(x), int(y_max)), (0, 190, 255), 2)
        cv2.putText(canvas, key, (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
        ok, encoded = cv2.imencode(".jpg", canvas)
        if ok:
            (self.folder / f"{key}.jpg").write_bytes(encoded.tobytes())
