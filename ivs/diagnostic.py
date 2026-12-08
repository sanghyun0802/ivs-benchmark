import threading
import time

from .common import VIDEO_INFO, config, read_json, write_csv, write_json
from .rtsp import camera_name, receiver_threads, start_publishers, stop_processes


def check(output, seconds=12, near_wrap=False):
    settings = config()
    total = read_json(VIDEO_INFO)["frames"]
    if near_wrap:
        seek = total // settings["fps"] - 2
        settings["seek_seconds"] = [seek] * 6
    stop = threading.Event()
    rows, errors, owned, info = [], [], [], {}

    def callback(frame):
        rows.append({"camera": camera_name(frame.camera), "absolute": frame.absolute, "source": frame.source,
                     "loop": frame.loop, "pts": frame.pts, "received": frame.received})

    threads = receiver_threads(6, settings, total, stop, callback, errors, info)
    try:
        start_publishers(6, settings, output, owned)
        deadline = time.perf_counter() + seconds
        while not errors and time.perf_counter() < deadline:
            stop.wait(.05)
    finally:
        stop.set()
        for thread in threads:
            thread.join(3)
        stop_processes([entry for _, entry in owned])
    metrics = {}
    for camera in (camera_name(i) for i in range(6)):
        sub = [row for row in rows if row["camera"] == camera]
        if not sub:
            continue
        metrics[camera] = {
            "first": sub[0], "last": sub[-1], "received": len(sub),
            "fps": (len(sub)-1)/(sub[-1]["received"]-sub[0]["received"]) if len(sub) > 1 else None,
            "missing_between_first_last": sub[-1]["absolute"] - sub[0]["absolute"] + 1 - len(sub),
        }
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "frames.csv", rows)
    write_json(output / "check.json", {"metrics": metrics, "errors": errors, "streams": info})
    print(metrics, errors, flush=True)
    if errors or len(metrics) != 6:
        raise RuntimeError(f"Six-channel RTSP check failed: {errors}")
