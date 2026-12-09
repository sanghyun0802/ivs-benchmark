import argparse
import datetime as dt
import importlib.metadata
import platform
import subprocess
import sys
from pathlib import Path

from .common import MODELS, RESULTS, ROOT, VIDEO_INFO, config, local_tool, read_json, write_json


def dated(label):
    now = dt.datetime.now(dt.timezone(dt.timedelta(hours=9)))
    return RESULTS / f"{now:%Y%m%d-%H%M%S}-{label}"


def environment(path):
    from .model import torch, trt

    def version(command):
        return subprocess.check_output(command, text=True, encoding="utf-8", errors="replace").splitlines()[0]

    packages = {p.metadata["Name"]: p.version for p in importlib.metadata.distributions()}
    write_json(path, {
        "python": sys.version, "interpreter": Path(sys.executable).relative_to(ROOT).as_posix(), "platform": platform.platform(),
        "uv": version([str(ROOT / ".tools" / "uv" / "uv.exe"), "--version"]),
        "ffmpeg": version([local_tool("ffmpeg"), "-version"]),
        "ffprobe": version([local_tool("ffprobe"), "-version"]),
        "mediamtx": version([local_tool("mediamtx"), "--version"]),
        "nvidia_smi": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version,driver_model.current",
             "--format=csv,noheader"], text=True, encoding="utf-8",
        ).strip(),
        "cuda": torch.version.cuda, "cuda_device": torch.cuda.get_device_name(0),
        "cuda_capability": torch.cuda.get_device_capability(), "tensorrt": trt.__version__,
        "packages": dict(sorted(packages.items(), key=lambda item: item[0].lower())),
    })


def subprocess_run(folder, label, command, proof):
    target = folder / label
    if (target / proof).is_file():
        if proof != "run.json" or not read_json(target / proof)["errors"]:
            print(f"{label}: existing verified result", flush=True)
            return
    if target.exists():
        suffix = dt.datetime.now().strftime("%H%M%S-%f")
        target.rename(folder / f"failed-{label}-{suffix}")
    log = folder / f"{label}.log"
    print(f"{label}: {log.relative_to(ROOT)}", flush=True)
    with log.open("ab") as output:
        output.write(f"\n{dt.datetime.now().isoformat()} {command}\n".encode())
        output.flush()
        subprocess.run([sys.executable, "-u", "-m", "ivs", *command, "--output", str(target)],
                       cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, check=True)


def sequence(settings):
    order = ["A", "B", "C2", "C4"]
    for repeat in range(settings["repeats"]):
        cycle = [order[(index + repeat) % 4] for index in (0, 1, 3, 2)]
        for pair, arch in enumerate(cycle):
            modes = ("detect", "seg") if (repeat + pair) % 2 == 0 else ("seg", "detect")
            for mode in modes:
                yield repeat + 1, arch, mode


def suite(folder):
    settings = config()
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {"settings": settings, "sequence": list(sequence(settings)),
                "video": read_json(VIDEO_INFO), "engine_validation": read_json(MODELS / "verification.json")}
    path = folder / "manifest.json"
    if path.exists() and read_json(path) != manifest:
        # JSON normalizes tuples to lists.
        import json
        if read_json(path) != json.loads(json.dumps(manifest)):
            raise ValueError("Configuration differs from this suite's manifest. Use a fresh output folder.")
    write_json(path, manifest)
    subprocess.run([sys.executable, "-m", "ivs", "environment", "--output", str(folder / "environment.json")],
                   cwd=ROOT, check=True)
    subprocess_run(folder, "functional", ["verify"], "functional.json")
    for arch in ("A", "B", "C2", "C4"):
        subprocess_run(folder, f"throughput-{arch}", ["throughput", arch], "throughput.json")
    seconds = str(settings["measurement_seconds"])
    subprocess_run(folder, "baseline", ["baseline", "--seconds", seconds], "events.json")
    for repeat, arch, mode in sequence(settings):
        command = ["realtime", arch, mode, "--seconds", seconds]
        if mode == "seg":
            command += ["--events", str(folder / "baseline" / "events.json")]
        subprocess_run(folder, f"r{repeat}-{arch}-{mode}", command, "run.json")
    from .report import report
    report(folder)


def main():
    parser = argparse.ArgumentParser(description="Windows multi-camera IVS benchmark")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="Probe and encode the file once")
    commands.add_parser("build", help="Build and validate both TensorRT FP16 engines")
    publishers = commands.add_parser("publishers-start")
    publishers.add_argument("--channels", type=int, choices=range(1, 7), default=6)
    commands.add_parser("publishers-stop")
    for name in ("verify", "throughput", "baseline", "realtime", "suite", "report", "environment", "rtsp-check"):
        command = commands.add_parser(name)
        command.add_argument("--output", type=Path)
        if name in ("throughput", "realtime"):
            command.add_argument("arch", choices=("A", "B", "C2", "C4"))
        if name == "throughput":
            command.add_argument("--frames-per-camera", type=int, default=600)
        if name == "realtime":
            command.add_argument("mode", choices=("detect", "seg"))
            command.add_argument("--channels", type=int, choices=range(1, 7), default=6)
            command.add_argument("--events", type=Path)
        if name in ("verify", "baseline", "realtime", "rtsp-check"):
            command.add_argument("--seconds", type=float)
        if name == "rtsp-check":
            command.add_argument("--near-wrap", action="store_true")
    args = parser.parse_args()
    command = args.command
    output = (getattr(args, "output", None) or dated(command)).resolve()
    if command == "prepare":
        from .video import prepare
        prepare()
    elif command == "build":
        from .model import build
        build()
    elif command in ("publishers-start", "publishers-stop"):
        from .rtsp import start_manual, stop_manual
        if command == "publishers-start":
            start_manual(args.channels)
        else:
            stop_manual()
    elif command == "verify":
        from .runner import RealTime
        RealTime("A", "seg", 1, args.seconds or 32.0, output, functional=True).run()
        import csv
        with (output / "frames.csv").open(newline="", encoding="utf-8") as data:
            events = [row for row in csv.DictReader(data) if row["seg_planned"] == "1"]
        if not any(int(row["mask_count"] or 0) > 0 for row in events):
            raise RuntimeError("Functional verification did not produce a nonempty event mask")
        from collections import Counter
        track_rows = read_json(output / "live-tracks.json")
        counts = Counter(row["track"] for row in track_rows)
        nearby = Counter(row["track"] for row in read_json(output / "near-line.json"))
        assert all(count == 1 for count in counts.values())
        assert any(nearby[track] > 1 for track in counts), "No event track lingered for multiple frames"
        write_json(output / "functional.json", {"events": events, "track_event_counts": counts,
                                                 "track_near_line_counts": {track: nearby[track] for track in counts}})
    elif command == "throughput":
        from .offline import throughput
        if args.frames_per_camera <= 0:
            parser.error("frames-per-camera must be positive")
        throughput(args.arch, output, args.frames_per_camera)
    elif command == "baseline":
        from .offline import baseline
        baseline(output, args.seconds or config()["measurement_seconds"])
    elif command == "realtime":
        from .runner import RealTime
        seconds = args.seconds or config()["measurement_seconds"]
        events = read_json(args.events) if args.events else None
        if events is not None:
            video = read_json(VIDEO_INFO)
            if events["seconds"] != seconds or events["video_sha256"] != video["encoded_sha256"] or events["settings"] != config():
                parser.error("The baseline event file does not match the run settings or video")
        RealTime(args.arch, args.mode, args.channels, seconds, output, replay=events).run()
    elif command == "suite":
        suite(output)
    elif command == "report":
        from .report import report
        report(output)
    elif command == "rtsp-check":
        from .diagnostic import check
        check(output, args.seconds or 12, args.near_wrap)
    else:
        environment(output if output.suffix else output / "environment.json")


if __name__ == "__main__":
    main()
