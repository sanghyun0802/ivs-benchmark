"""Repeatable campaign for IVS experiments 2 through 7."""
import argparse
import datetime as dt
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .common import MODELS, ROOT, SOURCE, VIDEO, VIDEO_INFO, config, read_json, sha256, write_json


@dataclass(frozen=True)
class Condition:
    name: str
    wait_ms: int = 8
    variant: str = "nano-fp16"
    stride: int = 1
    width: int = 2048
    channels: int = 6
    decode_path: str = "cpu"


def conditions():
    return {
        2: [Condition(f"wait-{wait}ms", wait_ms=wait) for wait in (0, 2, 4, 8)],
        3: [Condition("nano-fp16"), Condition("nano-int8", variant="nano-int8")],
        4: [Condition("nano-fp16"), Condition("small-fp16", variant="small-fp16")],
        5: [Condition(f"stride-{stride}", stride=stride) for stride in (1, 2, 3)],
        6: [Condition(f"rtsp-{width}", width=width) for width in (2048, 1024)],
        7: [Condition(f"{path}-{channels}ch", channels=channels, decode_path=path)
            for channels in (6, 8, 10) for path in ("cpu", "nvdec")],
    }


def jobs(experiments):
    repeats = config()["repeats"]
    for experiment in experiments:
        options = conditions()[experiment]
        groups = [options] if experiment != 7 else [options[i:i+2] for i in range(0, len(options), 2)]
        for group in groups:
            for repeat in range(1, repeats+1):
                shift = (repeat-1) % len(group)
                ordered = group[shift:] + group[:shift]
                for condition in ordered:
                    yield experiment, repeat, condition


def source_hashes():
    return {name: sha256(ROOT / "ivs" / name) for name in (
        "campaign.py", "runner.py", "decode_ipc.py", "rtsp.py", "model.py", "video.py",
        "tracking.py", "variants.py", "common.py")}


def run_inputs(folder, experiment, condition, seconds):
    inputs = folder / "inputs"
    settings = config()
    width = condition.width
    ipc = experiment == 7
    channels = condition.channels
    if channels > len(settings["seek_seconds"]):
        settings["seek_seconds"] = list(range(channels))
        settings["start_delay_ms"] = list(range(0, 7*channels, 7))
    settings.update(width=width, height=width*3//4, batch_wait_ms=condition.wait_ms,
                    detect_stride=condition.stride, packet_metrics=experiment in (6, 7),
                    detach_seg=experiment == 5, ipc=ipc, decode_path=condition.decode_path)
    if width == 1024:
        settings["line"]["hysteresis_px"] //= 2
        settings["marker_divisor"] = 2
        video_path = inputs / "rtsp-1024x768-25fps.mp4"
        video_info = inputs / "rtsp-1024x768.json"
    else:
        video_path, video_info = VIDEO, VIDEO_INFO
    variants = {"nano-fp16": MODELS / "yolo26n.engine", "nano-int8": inputs / "yolo26n-int8.engine",
                "small-fp16": inputs / "yolo26s-fp16.engine"}
    detect = variants[condition.variant]
    weights = inputs / "yolo26s.pt" if condition.variant == "small-fp16" else MODELS / "yolo26n.pt"
    baseline = folder / "exp01" / "baseline" / "events.json"
    seg = None if ipc else MODELS / "yolo26n-seg.engine"
    paths = {"source": SOURCE, "video": video_path, "video_info": video_info, "detect_engine": detect,
             "detect_weights": weights, "environment": folder / "exp01" / "environment.json"}
    if seg is not None:
        paths.update(seg_engine=seg, seg_weights=seg.with_suffix(".pt"), baseline=baseline)
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"{name}: {path}")
    assets = {name: {"path": str(path), "sha256": sha256(path)} for name, path in paths.items()}
    if read_json(video_info)["encoded_sha256"] != assets["video"]["sha256"]:
        raise ValueError("Encoded video checksum does not match metadata")
    if seg is not None:
        event_data = read_json(baseline)
        if event_data["seconds"] != seconds or event_data["frame_count"] != read_json(video_info)["frames"]:
            raise ValueError("Fixed work events do not match the video's frame space and measurement interval")
        if event_data["video_sha256"] != sha256(VIDEO) or event_data["settings"] != config():
            raise ValueError("Fixed events were prepared with different baseline settings")
    if condition.variant != "nano-fp16" and (
        read_json(detect.with_suffix(".json"))["engine_sha256"] != assets["detect_engine"]["sha256"]
    ):
        raise ValueError(f"Engine checksum differs from {detect.with_suffix('.json')}")
    return {"settings": settings, "assets": assets, "condition": asdict(condition),
            "experiment": experiment, "seconds": seconds, "code_sha256": source_hashes()}


def worker(spec_path, output, truth_path):
    from .runner import RealTime

    spec = read_json(spec_path)
    truth = read_json(truth_path)
    assets = {key: Path(item["path"]) for key, item in spec["assets"].items()}
    replay = read_json(assets["baseline"]) if "baseline" in assets else None
    sources = set(map(int, truth["person_boxes"])) | set(map(int, truth["walking_presence"]))
    RealTime("C4", "seg" if replay else "detect", spec["condition"]["channels"], spec["seconds"],
             output, replay=replay, settings=spec["settings"], video_path=assets["video"],
             video=read_json(assets["video_info"]), detect_path=assets["detect_engine"],
             sample_sources=sources).run()


def timestamp():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat()


def call(log, command, timeout):
    print(f"{timestamp()} {log.relative_to(ROOT)}", flush=True)
    with log.open("ab") as output:
        output.write(f"\n{timestamp()} {command}\n".encode())
        output.flush()
        return subprocess.run([sys.executable, "-u", "-m", *command], cwd=ROOT,
                              stdout=output, stderr=subprocess.STDOUT, timeout=timeout).returncode


def archived(path, prefix="failed"):
    suffix = dt.datetime.now().strftime("%H%M%S-%f")
    path.rename(path.with_name(f"{prefix}-{path.name}-{suffix}"))


def preparation_for(experiment, condition):
    if experiment == 3 and condition.variant == "nano-int8":
        return "int8"
    if experiment == 4 and condition.variant == "small-fp16":
        return "small"
    if experiment == 6 and condition.width == 1024:
        return "video"
    return None


def prepare(folder, kind, retry):
    inputs = folder / "inputs"
    proof = inputs / {"int8": "yolo26n-int8.json", "small": "yolo26s-fp16.json",
                      "video": "rtsp-1024x768.json"}[kind]
    log = folder / f"prepare-{kind}.log"
    if proof.is_file():
        if kind != "video" or read_json(proof).get("marker_divisor") == 2:
            return
        retry = True
    if log.is_file() and not retry:
        raise RuntimeError(f"Preparation had no completion record. See {log.name}")
    command = ["ivs.variants", str(inputs), kind] if kind != "video" else [
        "ivs.campaign", "prepare-video", str(inputs)]
    if call(log, command, 1200) or not proof.is_file():
        raise RuntimeError(f"Preparation failed. See {log.name}")


def validate_worker(output, spec):
    proof = read_json(output / "run.json")
    if proof["settings"] != spec["settings"] or proof["channels"] != spec["condition"]["channels"]:
        raise ValueError("Run metadata differs from requested settings")
    if proof["errors"] or not all(proof["window_end"]) or not all(proof["window_first"]):
        raise ValueError(f"Incomplete run: {proof['errors']}")
    if proof["measure_end"] - proof["measure_start"] < spec["seconds"] - 1e-6:
        raise ValueError("Measurement lasted less than requested")
    for file in ("frames.csv", "batches.csv", "gpu.csv", "live-tracks.json", "outputs.json"):
        if not (output / file).is_file() or (output / file).stat().st_size == 0:
            raise ValueError(f"Missing raw measurements: {file}")
    if spec["experiment"] == 7:
        hardware = spec["condition"]["decode_path"] == "nvdec"
        if proof["decode_pid"] == proof["inference_pid"] or any(
            details.get("is_hwaccel") != hardware for details in proof["receiver_info"].values()
        ) or len(proof["receiver_info"]) != proof["channels"]:
            raise ValueError("The process boundary or the requested decoder was not verified")


def campaign(folder, experiments, retry, repeat_blocks=False):
    seconds = config()["measurement_seconds"]
    manifest = folder / "campaign.json"
    status_path = folder / "status.json"
    truth_path = folder / "quality" / "truth.json"
    details = {"run_id": folder.name, "settings": config(), "seconds": seconds,
               "truth_sha256": sha256(truth_path),
               "plan_sha256": sha256(folder / "PLAN.md"), "environment": "exp01/environment.json"}
    if manifest.is_file():
        previous = read_json(manifest)
        if any(previous[key] != value for key, value in details.items()):
            raise ValueError("Campaign setup differs from the saved manifest")
    else:
        write_json(manifest, {**details, "initial_code_sha256": source_hashes()})
    all_jobs = list(jobs(range(2, 8)))
    statuses = read_json(status_path) if status_path.is_file() else {}
    for experiment, repeat, condition in all_jobs:
        ident = f"exp{experiment:02}/r{repeat}-{condition.name}"
        statuses.setdefault(ident, {"run_id": f"{folder.name}/{ident}", "experiment": experiment,
                                    "repeat": repeat, "channels": condition.channels,
                                    "condition": condition.name, "state": "pending"})
    write_json(status_path, statuses)

    def identify(experiment, repeat, condition):
        return f"exp{experiment:02}/r{repeat}-{condition.name}"

    def trial(experiment, repeat, condition):
        return experiment, repeat, condition.channels

    preparation_errors = {}

    def ready(kind):
        if kind is None:
            return
        if kind in preparation_errors:
            raise RuntimeError(preparation_errors[kind])
        try:
            prepare(folder, kind, retry)
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
            preparation_errors[kind] = str(error)
            raise RuntimeError(f"{kind}: {error}") from error

    selected = list(jobs(experiments))
    if retry and repeat_blocks:
        affected = {trial(*job) for job in selected
                    if statuses[identify(*job)]["state"] in ("failed", "unmeasured")}
        for experiment, repeat, condition in selected:
            block = trial(experiment, repeat, condition)
            if block in affected:
                try:
                    ready(preparation_for(experiment, condition))
                except RuntimeError:
                    affected.discard(block)
        for job in selected:
            status = statuses[identify(*job)]
            if trial(*job) in affected and status["state"] == "complete":
                status["state"] = "replacement"
        write_json(status_path, statuses)

    for experiment, repeat, condition in selected:
        work = folder / f"exp{experiment:02}"
        work.mkdir(exist_ok=True)
        name = f"r{repeat}-{condition.name}"
        ident = f"{work.name}/{name}"
        status = statuses[ident]
        if status["state"] in ("failed", "unmeasured") and not retry:
            continue
        output, logfile = work / name, work / f"{name}.log"
        spec_path = work / f"{name}.inputs.json"
        status.update(log=logfile.relative_to(folder).as_posix(),
                      settings=spec_path.relative_to(folder).as_posix())
        try:
            ready(preparation_for(experiment, condition))
            spec = run_inputs(folder, experiment, condition, seconds)
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
            status.update(state="unmeasured", reason=str(error), updated=timestamp())
            with logfile.open("a", encoding="utf-8") as log:
                log.write(f"{timestamp()} {error}\n")
            write_json(status_path, statuses)
            continue
        try:
            if status["state"] == "complete":
                previous = read_json(spec_path)
                if any(previous[key] != value for key, value in spec.items() if key != "code_sha256"):
                    raise ValueError("Run inputs differ from the saved run")
                validate_worker(output, spec)
                continue
            prefix = "replaced" if status["state"] == "replacement" else "failed"
            for artifact in (output, spec_path, logfile):
                if artifact.exists():
                    archived(artifact, prefix)
            write_json(spec_path, spec)
            status.update(state="running", updated=timestamp())
            status.pop("reason", None)
            write_json(status_path, statuses)
            result = call(logfile, ["ivs.campaign", "worker", str(spec_path), str(output), str(truth_path)], 180)
            if result:
                raise RuntimeError(f"Worker exited with code {result}")
            validate_worker(output, spec)
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
            status.update(state="failed", reason=str(error), updated=timestamp())
        else:
            status.update(state="complete", updated=timestamp())
        write_json(status_path, statuses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("folder", type=Path)
    run.add_argument("--experiments", nargs="+", type=int, choices=range(2, 8), default=list(range(2, 8)))
    run.add_argument("--retry", action="store_true")
    run.add_argument("--repeat-blocks", action="store_true",
                     help="With --retry, repeat all paired conditions in the affected repetitions")
    child = commands.add_parser("worker")
    child.add_argument("spec", type=Path)
    child.add_argument("output", type=Path)
    child.add_argument("truth", type=Path)
    video = commands.add_parser("prepare-video")
    video.add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.command == "worker":
        worker(args.spec, args.output, args.truth)
    elif args.command == "prepare-video":
        from .video import prepare_half_resolution
        prepare_half_resolution(args.folder.resolve())
    else:
        campaign(args.folder.resolve(), args.experiments, args.retry, args.repeat_blocks)


if __name__ == "__main__":
    main()
