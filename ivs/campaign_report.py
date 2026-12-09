"""Recompute campaign metrics from the measurement files and generate the reporting index."""
import argparse
import collections
import csv
import math
import posixpath
from pathlib import Path
from statistics import mean

import numpy as np

from .common import ROOT, read_json, sha256, write_csv, write_json
from .report import compare_output, percentile, read_csv


def require(predicate, message):
    if not predicate:
        raise ValueError(message)


def clock(row, key):
    return float(row.get(key) or "inf")


def flag(row, key):
    return int(row.get(key) or 0)


def lag(row, start, end):
    return 1000 * (clock(row, end)-clock(row, start))


def parsing_run(path):
    meta = read_json(path / "run.json")
    require(not meta["errors"], str(meta["errors"]))
    start, end = meta["measure_start"], meta["measure_end"]
    require(end-start >= meta["target_seconds"]-1e-6, "Short measurement")
    frame_rows = read_csv(path / "frames.csv")
    resources = read_csv(path / "gpu.csv")
    batches = read_csv(path / "batches.csv")
    total = meta["frame_count"]
    stride = meta["settings"].get("detect_stride", 1)
    by_camera = collections.defaultdict(list)
    batch_members = {}
    for batch in batches:
        members = [name.rsplit(":", 1) for name in batch["frames"].split("|")]
        require(len(members) == int(batch["size"]) == len({cam for cam, _ in members}),
                f"Invalid batch {batch['batch_id']}")
        require(1 <= len(members) <= {"A": 1, "B": 1, "C2": 2, "C4": 4}[meta["arch"]]
                and float(batch["submit_time"]) <= float(batch["output_time"]), "Invalid batch size or time")
        for cam, index in members:
            key = (cam, int(index))
            require(key not in batch_members, f"Duplicate batch member {key}")
            batch_members[key] = (batch["batch_id"], batch["size"])
    for row in frame_rows:
        by_camera[row["camera"]].append(row)
    require(meta["channels"] == len(by_camera), "Wrong channel count")
    require(resources and all(start <= float(row["time"]) <= end for row in resources),
            "Resource samples outside the window or absent")

    samples = {}
    def add(name, value, unit, n, source):
        samples[name] = (value, unit, n, source)

    status_counts = collections.Counter()
    camera_samples = []
    done_rows, seg_rows, planned_seg, pending_seg = [], [], [], []
    received = []
    for channel in range(meta["channels"]):
        cam = f"cam{channel+1:02}"
        rows = by_camera[cam]
        ids = list(range(meta["start_ids"][channel], meta["end_ids"][channel]))
        require(len(ids) == round(meta["target_seconds"]*meta["settings"]["fps"]), f"Wrong planned window on {cam}")
        require([int(row["absolute"]) for row in rows] == ids, f"Incomplete or duplicate IDs on {cam}")
        result = collections.Counter()
        complete, predecode, decode = [], [], []
        last_finished = 0
        for absolute, row in zip(ids, rows, strict=True):
            require(divmod(absolute, total) == (int(row["loop"]), int(row["source"])), "Bad frame identity")
            arrives, started, finished = [clock(row, key) for key in ("received", "det_start", "det_end")]
            require(arrives <= started <= finished, f"Bad detection clocks at {cam}:{absolute}")
            if math.isfinite(started):
                require(batch_members.get((cam, absolute)) == (row["batch_id"], row["batch_size"]),
                        "Frame and batch tables disagree")
            if math.isfinite(finished):
                require(finished >= last_finished, "Out-of-order detection completions")
                last_finished = finished
            instructed = absolute % stride == 0
            result["eligible"] += instructed
            if flag(row, "seg_planned"):
                planned_seg.append(row)
                seg_start, seg_end = clock(row, "seg_start"), clock(row, "seg_end")
                require(arrives <= seg_start <= seg_end, "Bad Seg clocks")
                if not meta["settings"].get("detach_seg"):
                    require(finished <= seg_start, "Seg began ahead of same-frame detection")
                if seg_end <= end:
                    seg_rows.append(row)
                elif math.isfinite(seg_end):
                    pending_seg.append(row)
            dropped = [name for name in ("intentional_skip", "ipc_drop", "queue_drop") if flag(row, name)]
            require(len(dropped) <= 1 and (not dropped or math.isinf(started)), "Conflicting frame outcomes")
            if not math.isfinite(arrives):
                outcome = "not_received"
            elif arrives > end:
                outcome = "received_after_cutoff"
            else:
                result["received"] += 1
                received.append(row)
                de = clock(row, "decode_begin")
                if math.isfinite(de):
                    require(de <= arrives, "Decode timestamp is after receive")
                    decode.append((arrives-de)*1000)
                if dropped:
                    outcome = dropped[0]
                elif finished <= end:
                    outcome = "done"
                    complete.append((finished-arrives)*1000)
                    done_rows.append(row)
                    if math.isfinite(de):
                        predecode.append((finished-de)*1000)
                elif math.isfinite(finished):
                    outcome = "completed_after"
                else:
                    outcome = "unfinished_after_drain"
                if instructed and not dropped and finished > end:
                    result["in_flight_at_cutoff" if started <= end else "queued_at_cutoff"] += 1
            require(outcome != "intentional_skip" or not instructed, "Stride skipped an eligible frame")
            if not instructed and arrives <= end and not flag(row, "ipc_drop"):
                require(outcome == "intentional_skip", "Stride processed an ineligible frame")
            result[outcome] += 1
        counters = ("not_received", "received_after_cutoff", "intentional_skip", "ipc_drop", "queue_drop",
                    "done", "completed_after", "unfinished_after_drain")
        require(sum(result[key] for key in counters) == len(rows), "Frame ledger does not balance")
        require(result["received"] == len(rows)-result["not_received"]-result["received_after_cutoff"],
                "Receive ledger does not balance")
        require(result["queued_at_cutoff"]+result["in_flight_at_cutoff"] ==
                result["completed_after"]+result["unfinished_after_drain"], "Cutoff ledger does not balance")
        result["scheduled"] = len(rows)
        status_counts.update(result)
        receive_times = [clock(row, "received") for row in rows if clock(row, "received") <= end]
        packet_values = [int(row["packet_bytes"]) for row in rows if row.get("packet_bytes") and clock(row, "received") <= end]
        camera_samples.append({
            "camera": cam, **{name: result[name] for name in ("scheduled", "eligible", "received", *counters,
                    "queued_at_cutoff", "in_flight_at_cutoff")},
            "completion_pct": 100*result["done"]/result["eligible"],
            "detect_fps": result["done"]/(end-start),
            "received_span_fps": (len(receive_times)-1)/(receive_times[-1]-receive_times[0])
            if len(receive_times) > 1 else None,
            "latency_n": len(complete),
            **{f"p{p}_ms": percentile(complete, p) for p in (50, 95, 99)},
            "predecode_latency_n": len(predecode),
            **{f"predecode_p{p}_ms": percentile(predecode, p) for p in (50, 95, 99)},
            "decode_window_n": len(decode), "decode_window_p95_ms": percentile(decode, 95),
            "packet_matched_n": len(packet_values), "packet_bytes": sum(packet_values),
            "payload_mbps": sum(packet_values)*8/(1e6*meta["target_seconds"]) if packet_values else None,
        })

    for name in ("scheduled", "eligible", "received", *counters, "queued_at_cutoff", "in_flight_at_cutoff"):
        add(name, status_counts[name], "frames", status_counts["scheduled"], "frames.csv")
    add("completion_pct", 100*len(done_rows)/status_counts["eligible"], "%", status_counts["eligible"], "frames.csv")
    add("received_pct", 100*len(received)/status_counts["scheduled"], "%", status_counts["scheduled"], "frames.csv")
    add("detect_fps", len(done_rows)/(end-start), "frames/s", len(done_rows), "frames.csv|run.json")
    add("received_fps", len(received)/(end-start), "frames/s", len(received), "frames.csv|run.json")
    add("duration_s", end-start, "s", 1, "run.json")
    add("seg_planned", len(planned_seg), "events", len(planned_seg), "frames.csv")
    add("seg_done", len(seg_rows), "events", len(planned_seg), "frames.csv")
    add("seg_nonempty", sum(flag(row, "mask_count") > 0 for row in seg_rows), "events", len(seg_rows), "frames.csv")
    add("seg_after_cutoff", len(pending_seg), "events", len(planned_seg), "frames.csv")
    add("seg_queue_drop", sum(flag(row, "seg_drop") for row in planned_seg), "events", len(planned_seg), "frames.csv")
    add("seg_p95_ms", percentile([lag(row, "received", "seg_end") for row in seg_rows], 95),
        "ms", len(seg_rows), "frames.csv")
    for name, field, unit, reduce in (
        ("gpu_pct", "gpu_util_pct", "%", mean), ("host_cpu_pct", "cpu_util_pct", "%", mean),
        ("vram_peak_mib", "vram_used_mib", "MiB", max),
        ("nvdec_pct", "nvdec_util_pct", "%", mean), ("gpu_temp_peak_c", "gpu_temp_c", "degC", max),
    ):
        points = [float(row[field]) for row in resources if row.get(field)]
        add(name, reduce(points) if points else None, unit, len(points), "gpu.csv")
    for name, rows, begin, finish in (
        ("detection", done_rows, "received", "det_end"),
        ("predecode_detection", done_rows, "decode_begin", "det_end"),
        ("decode_window", received, "decode_begin", "received"),
        ("ipc_metadata", received, "ipc_sent", "ipc_received"),
    ):
        points = [lag(row, begin, finish) for row in rows if row.get(begin) and row.get(finish)]
        require(all(point >= 0 for point in points), "Negative timing")
        for p in (50, 95, 99):
            add(f"{name}_p{p}_ms", percentile(points, p), "ms", len(points), "frames.csv")
    for field in ("decode_call_ms", "preprocess_ms"):
        points = [float(row[field]) for row in received if row.get(field)]
        add(f"{field.removesuffix('_ms')}_p95_ms", percentile(points, 95), "ms", len(points), "frames.csv")
    for name, field in (("worst_camera_p95_ms", "p95_ms"), ("worst_camera_predecode_p95_ms", "predecode_p95_ms")):
        points = [row[field] for row in camera_samples if row[field] is not None]
        add(name, max(points) if points else None, "ms", len(points), "frames.csv")
    packets = sum(row["packet_matched_n"] for row in camera_samples)
    add("packet_matched_n", packets, "frames", len(received), "frames.csv")
    add("payload_per_camera_mbps", mean([row["payload_mbps"] for row in camera_samples if row["payload_mbps"] is not None])
        if packets else None, "Mbit/s", packets, "frames.csv|run.json")
    measured = [row for row in batches if start <= float(row["submit_time"]) <= end]
    counts = collections.Counter(int(row["size"]) for row in measured)
    for size in range(1, 5):
        add(f"batch_{size}", counts[size], "batches", len(measured), "batches.csv")
        add(f"batch_{size}_pct", 100*counts[size]/len(measured) if measured else None, "%", len(measured), "batches.csv")
    for field in ("collect_wait_ms", "oldest_age_ms"):
        add(f"batch_{field.removesuffix('_ms')}_p95_ms", percentile([float(row[field]) for row in measured], 95),
            "ms", len(measured), "batches.csv")
    return samples, camera_samples, frame_rows, meta


def event_checks(path, frames, truth, end):
    require(len(truth["crossings"]) == 1, "Event matching expects one annotated crossing per source loop")
    cross = truth["crossings"][0]
    events = [event for event in read_json(path / "live-tracks.json") if event["class"] == cross["class"]]
    ledger = {f"{row['camera']}_{row['absolute']}": row for row in frames}
    detections = collections.defaultdict(list)
    for event in events:
        row = ledger[event["frame"]]
        detections[(row["camera"], row["loop"])].append(event)
    expected = {}
    for row in frames:
        if int(row["source"]) == cross["source"]:
            expected[(row["camera"], row["loop"])] = int(row["absolute"])
    event_rows = []
    for cam, loop in sorted(detections.keys() | expected.keys()):
        reference = expected.get((cam, loop))
        candidates = detections[(cam, loop)]
        def offset(event):
            return int(event["frame"].rsplit("_", 1)[1]) - reference

        window = cross["window_frames"]
        eligible = [item for item in candidates if reference is not None and abs(offset(item)) <= window
                    and clock(ledger[item["frame"]], "det_end") <= end]
        matched = min(eligible, key=lambda event: abs(offset(event))) if eligible else None
        if reference is not None and matched is None:
            event_rows.append({"camera": cam, "loop": loop, "expected_absolute": reference, "detected": None,
                               "track": None, "offset_frames": None, "status": "missed"})
        for event in candidates:
            if clock(ledger[event["frame"]], "det_end") > end:
                status = "after_cutoff"
            elif event is matched:
                status = "matched"
            elif event in eligible:
                status = "duplicate"
            else:
                status = "extra_outside_window"
            event_rows.append({"camera": cam, "loop": loop, "expected_absolute": reference,
                               "detected": event["frame"], "track": event["track"],
                               "offset_frames": offset(event) if reference is not None else None, "status": status})
    return event_rows


def person_checks(path, frames, truth, end):
    out = read_json(path / "outputs.json")
    checks = []
    for row in frames:
        source = row["source"]
        ref_box = truth["person_boxes"].get(source)
        presence = truth["walking_presence"].get(source)
        if ref_box is None and presence is None:
            continue
        expected = int(presence) if presence is not None else 1
        key = f"{row['camera']}_{row['absolute']}"
        observed = [box for box in out.get(key, []) if int(box[5]) == 0]
        scored = clock(row, "det_end") <= end
        require(not scored or key in out, f"Missing output sample {key}")
        best = None
        if ref_box is not None and observed and scored:
            def compare(box):
                ref = [*ref_box, box[4], 0]
                return compare_output("", "person", key, [ref], [box])["min_box_iou"]

            best = max(observed, key=compare)
            iou = compare(best)
        else:
            iou = None
        checks.append({"camera": row["camera"], "frame": key, "source": source, "expected_persons": expected,
                       "box_annotated": int(ref_box is not None), "in_time": int(scored),
                       "intentionally_skipped": flag(row, "intentional_skip"),
                       "detected_persons": len(observed) if scored else None,
                       "manual_box_iou": iou, "matched_box_score": best[4] if best is not None else None})
    return checks


def output_pair(parent, control, candidate):
    left = read_json(parent / control / "outputs.json")
    right = read_json(parent / candidate / "outputs.json")
    for frame in sorted(left.keys() | right.keys()):
        people = [[box for box in outputs.get(frame, []) if int(box[5]) == 0] for outputs in (left, right)]
        comparison = compare_output(candidate, "person", frame, *people)
        if frame not in left or frame not in right:
            comparison["status"] = "missing_output"
        yield {"control": control, "candidate": candidate, **comparison}


def raw_paths(relative, leaves):
    return "|".join(posixpath.normpath(f"{relative}/{leaf}") for leaf in leaves.split("|"))


def run_metric(base, name, statistic, relative):
    value, unit, count, raw = statistic
    return {**base, "metric": name, "value": value, "unit": unit, "sample_n": count,
            "raw": raw_paths(relative, raw)}


def csv_output(path, rows, fields=None):
    if rows:
        write_csv(path, rows)
    elif fields:
        with path.open("w", encoding="utf-8", newline="") as file:
            csv.writer(file).writerow(fields)


def completed_run(parent, entry, relative):
    path = parent / relative
    samples, cameras, frames, meta = parsing_run(path)
    check_events = event_checks(path, frames, read_json(parent / "quality/truth.json"), meta["measure_end"])
    counts = collections.Counter(item["status"] for item in check_events)
    expected = counts["matched"] + counts["missed"]
    source = "frames.csv|live-tracks.json|../../quality/truth.json"
    samples["manual_event_expected"] = (expected, "events", expected, source)
    for name in ("matched", "missed", "duplicate", "extra_outside_window", "after_cutoff"):
        samples[f"manual_event_{name}"] = (counts[name], "events", expected, source)
    offsets = [entry["offset_frames"] for entry in check_events if entry["status"] == "matched"]
    samples["manual_event_offset_mean_frames"] = (mean(offsets) if offsets else None, "frames", len(offsets), source)
    checks = []
    if entry["experiment"] in (3, 4, 5, 6):
        checks = person_checks(path, frames, read_json(parent / "quality/truth.json"), meta["measure_end"])
        source = "frames.csv|outputs.json|../../quality/truth.json"
        measured = [row for row in checks if row["in_time"]]
        positives = [row for row in measured if row["expected_persons"]]
        negatives = [row for row in measured if not row["expected_persons"]]
        boxes = [row for row in positives if row["box_annotated"]]
        hits = sum(row["manual_box_iou"] is not None and row["manual_box_iou"] >= .5 for row in boxes)
        samples.update(
            sample_scheduled=(len(checks), "frames", len(checks), source),
            sample_scored=(len(measured), "frames", len(checks), source),
            sample_positive_detected=(sum(row["detected_persons"] > 0 for row in positives), "frames", len(positives), source),
            sample_empty_false_person=(sum(row["detected_persons"] > 0 for row in negatives), "frames", len(negatives), source),
            sample_manual_box_hits=(hits, "frames", len(boxes), source),
        )
        ious = [row["manual_box_iou"] for row in boxes if row["manual_box_iou"] is not None]
        scores = [row["matched_box_score"] for row in boxes if row["matched_box_score"] is not None]
        samples["sample_manual_box_mean_iou"] = (mean(ious) if ious else None, "ratio", len(ious), source)
        samples["sample_manual_box_mean_score"] = (mean(scores) if scores else None, "ratio", len(scores), source)
    if entry["experiment"] in (6, 7):
        require(samples["packet_matched_n"][0] == samples["received"][0], "Incomplete packet/frame timestamp join")
    if entry["experiment"] == 7:
        require(samples["predecode_detection_p95_ms"][2] == samples["done"][0], "Incomplete detection latency samples")
        require(meta["decode_pid"] != meta["inference_pid"], "No separate decoder process")
        is_gpu = entry["condition"].startswith("nvdec")
        require(len(meta["receiver_info"]) == meta["channels"] and all(
            row["is_hwaccel"] == is_gpu for row in meta["receiver_info"].values()), "Unexpected decoder flags")
    if meta["mode"] == "seg":
        require(samples["seg_planned"][0] == len(read_json(parent / "exp01/baseline/events.json")["events"]),
                "Scheduled Seg IDs changed")
        scheduled = {f"{row['camera']}_{row['absolute']}" for row in frames if flag(row, "seg_planned")}
        expected_ids = {f"{item['camera']}_{item['absolute']}" for item in
                        read_json(parent / "exp01/baseline/events.json")["events"]}
        require(scheduled == expected_ids, "Scheduled Seg event identity mismatch")
    return samples, cameras, check_events, checks


def planned_statuses(parent):
    from .__main__ import sequence
    from .campaign import jobs
    from .common import config

    options = read_json(parent / "status.json") if (parent / "status.json").is_file() else {}
    plan = []
    for repeat, arch, mode in sequence(config()):
        name = f"r{repeat}-{arch}-{mode}"
        relative = f"exp01/{name}"
        folder = parent / relative
        log = f"{relative}.log"
        state = "unmeasured"
        reason = "No execution result"
        if (folder / "run.json").is_file():
            errors = read_json(folder / "run.json")["errors"]
            state = "failed" if errors else "complete"
            reason = " | ".join(errors)
        elif (parent / log).is_file():
            state, reason = "failed", "Run log exists but run.json is missing"
        plan.append((relative, {"experiment": 1, "condition": f"{arch}-{mode}", "channels": 6,
                                "repeat": repeat, "state": state, "reason": reason, "log": log,
                                "settings": "exp01/manifest.json"}))
    for experiment, repeat, option in jobs(range(2, 8)):
        relative = f"exp{experiment:02}/r{repeat}-{option.name}"
        entry = options.get(relative, {"experiment": experiment, "condition": option.name,
                                      "channels": option.channels, "repeat": repeat, "state": "unmeasured",
                                      "reason": "No execution result"})
        require(entry["state"] not in ("pending", "running", "replacement"), f"{relative}: {entry['state']}")
        plan.append((relative, entry))
    return plan


PRIMARY = ("detect_fps", "completion_pct", "gpu_pct", "host_cpu_pct", "vram_peak_mib",
           "worst_camera_p95_ms", "worst_camera_predecode_p95_ms", "nvdec_pct", "queue_drop",
           "ipc_drop", "not_received", "intentional_skip", "completed_after", "seg_done",
           "manual_event_matched", "manual_event_missed", "manual_event_duplicate")


def grouped_metrics(rows):
    groups = collections.defaultdict(list)
    for row in rows:
        groups[(row["experiment"], row["condition"], row["channels"], row["metric"], row["unit"])].append(row)
    aggregate = []
    for (experiment, condition, channels, metric, unit), group in groups.items():
        measured = [row for row in group if row["value"] is not None]
        values = [row["value"] for row in measured]
        aggregate.append({
            "experiment": experiment, "condition": condition, "channels": channels, "metric": metric, "unit": unit,
            "repeats_measured": len(values), "sample_n": sum(row["sample_n"] for row in measured),
            "mean": mean(values) if values else None, "min": min(values, default=None), "max": max(values, default=None),
            "repeat_values": "|".join(f"{row['repeat']}={row['value']:.12g}" for row in measured),
            "run_ids": "|".join(row["run_id"] for row in measured),
            "raw": "|".join(row["raw"] for row in measured),
        })
    return aggregate


def controls(experiment, condition, channels):
    if experiment == 1:
        return "A-" + condition.split("-")[1]
    if experiment == 7:
        return f"cpu-{channels}ch"
    return {2: "wait-8ms", 3: "nano-fp16", 4: "nano-fp16", 5: "stride-1", 6: "rtsp-2048"}[experiment]


def contrasts(metrics_by_run, parent):
    paired, output = [], []
    for (experiment, condition, channels, repeat), (identifier, samples) in metrics_by_run.items():
        control = controls(experiment, condition, channels)
        reference = metrics_by_run.get((experiment, control, channels, repeat))
        if not reference or condition == control:
            continue
        control_id, control_samples = reference
        equal = all(samples[metric][0] == control_samples[metric][0] for metric in ("done", "seg_done"))
        row = {"experiment": experiment, "condition": condition, "channels": channels, "repeat": repeat,
               "control": control, "control_run_id": f"{parent.name}/{control_id}",
               "run_id": f"{parent.name}/{identifier}", "equal_completed_work": int(equal)}
        metrics = (*PRIMARY, "done", "seg_planned", "payload_per_camera_mbps", "decode_window_p95_ms",
                   "preprocess_p95_ms", "batch_collect_wait_p95_ms")
        for metric in metrics:
            candidate, unit, n, raw = samples[metric]
            baseline, _, m, source = control_samples[metric]
            paired.append({**row, "metric": metric, "unit": "percentage_points" if unit == "%" else unit,
                           "delta": candidate-baseline if candidate is not None and baseline is not None else None,
                           "control_value": baseline, "candidate_value": candidate, "control_sample_n": m,
                           "sample_n": n, "control_raw": raw_paths(control_id, source), "raw": raw_paths(identifier, raw)})
        if experiment in (3, 4, 5, 6):
            output.extend({**row, **check} for check in output_pair(parent, control_id, identifier))
    return paired, output


def throughput_rows(parent):
    summary = []
    for arch in ("A", "B", "C2", "C4"):
        relative = f"exp01/throughput-{arch}"
        path = parent / relative
        if not (path / "throughput.json").is_file():
            continue
        stats = read_json(path / "throughput.json")
        frames = read_csv(path / "frames.csv")
        resources = read_csv(path / "gpu.csv")
        require(len(frames) == 3600 and len({(row["camera"], row["input_index"]) for row in frames}) == 3600,
                f"{relative}: throughput work count mismatch")
        require(math.isclose(len(frames)/stats["duration_s"], stats["fps"]) and
                math.isclose(mean(float(row["gpu_util_pct"]) for row in resources), stats["gpu_mean_pct"]) and
                math.isclose(max(float(row["vram_used_mib"]) for row in resources), stats["peak_vram_mib"]),
                f"{relative}: throughput summary mismatch")
        summary.append({"experiment": 1, "condition": arch, "repeat": 1, "channels": 6,
                        "run_id": f"{parent.name}/{relative}", "sample_n": len(frames),
                        "raw": raw_paths(relative, "frames.csv|gpu.csv|throughput.json"), **stats})
    return summary


def capacity_rows(metrics_by_run, parent):
    rows = []
    for (experiment, condition, channels, repeat), (relative, samples) in metrics_by_run.items():
        if experiment != 7:
            continue
        decoder = condition.split("-")[0]
        metrics = (*PRIMARY, "scheduled", "done", "duration_s", "received_pct")
        row = {"experiment": experiment, "condition": condition, "decoder": decoder, "channels": channels,
               "repeat": repeat, "run_id": f"{parent.name}/{relative}",
               "raw": raw_paths(relative, "frames.csv|gpu.csv|run.json|batches.csv"),
               **{name: samples[name][0] for name in metrics}}
        row["discarded_frames"] = row["queue_drop"] + row["ipc_drop"]
        rows.append(row)
    for row in rows:
        levels = [item["channels"] for item in rows if item["decoder"] == row["decoder"] and item["discarded_frames"]]
        row["first_tested_channels_with_discard"] = min(levels, default=None)
        row["mark_first_discard"] = int(bool(levels) and row["channels"] == min(levels))
    return rows


def ensure_recomputed_metrics(folder, rows):
    by_run = collections.defaultdict(dict)
    for row in rows:
        key = row["run_id"].split("/", 1)[1]
        by_run[key][row["metric"]] = row["value"]
    for relative, values in by_run.items():
        with (folder / relative / "frames.csv").open(newline="", encoding="utf-8") as file:
            raw = list(csv.DictReader(file))
        meta = read_json(folder / relative / "run.json")
        cutoff = meta["measure_end"]
        for metric, key in (("done", "det_end"), ("seg_done", "seg_end"), ("received", "received")):
            direct = sum(bool(row[key]) and float(row[key]) <= cutoff for row in raw)
            require(direct == values[metric], f"Independent {metric} checksum mismatch at {relative}")
        for metric in ("queue_drop", "ipc_drop", "intentional_skip"):
            direct = sum(bool(row.get(metric)) and int(row[metric]) == 1 and
                         bool(row["received"]) and float(row["received"]) <= cutoff for row in raw)
            require(direct == values[metric], f"Independent {metric} checksum mismatch at {relative}")
        require(math.isclose(values["done"]/values["duration_s"], values["detect_fps"]),
                f"Throughput identity mismatch at {relative}")


def aggregate_campaign(folder):
    if (folder / "queued-retry.json").is_file():
        raise ValueError("An experiment retry is queued. Aggregate after it finishes.")
    statuses, metrics, cameras, events, quality = [], [], [], [], []
    metrics_by_run = {}
    for relative, entry in planned_statuses(folder):
        ident = f"{folder.name}/{relative}"
        base = {field: entry[field] for field in ("experiment", "condition", "channels", "repeat")}
        base["run_id"] = ident
        state, error = entry["state"], entry.get("reason", "")
        proof = folder / relative / "run.json"
        if state == "failed" and proof.is_file():
            detail = read_json(proof).get("errors", ())
            if detail:
                error = " | ".join(detail)
        if state == "complete":
            try:
                samples, camera_values, event_values, quality_values = completed_run(folder, entry, relative)
            except (ValueError, OSError, KeyError, TypeError) as problem:
                state, error = "validation_failed", str(problem)
            else:
                key = tuple(base[field] for field in ("experiment", "condition", "channels", "repeat"))
                metrics_by_run[key] = relative, samples
                metrics.extend(run_metric(base, metric, statistic, relative) for metric, statistic in samples.items())
                cameras.extend({**base, **value, "timing_unit": "ms", "sample_n": value["latency_n"],
                                "raw": raw_paths(relative, "frames.csv|run.json")} for value in camera_values)
                events.extend({**base, **value, "raw": raw_paths(relative, "frames.csv|live-tracks.json")
                               + "|quality/truth.json"} for value in event_values)
                quality.extend({**base, **value, "raw": raw_paths(relative, "frames.csv|outputs.json")
                                + "|quality/truth.json"} for value in quality_values)
        statuses.append({**base, "state": state, "reason": error, "settings": entry.get("settings", ""),
                         "raw": relative, "log": entry.get("log", "")})
    require(metrics, "No verified measurements")
    ensure_recomputed_metrics(folder, metrics)
    tables = folder / "tables"
    tables.mkdir(exist_ok=True)
    agg = grouped_metrics(metrics)
    paired, paired_output = contrasts(metrics_by_run, folder)
    capacity = capacity_rows(metrics_by_run, folder)
    throughput = throughput_rows(folder)
    outputs = {
        "status.csv": statuses, "metrics.csv": metrics, "camera-metrics.csv": cameras,
        "event-matches.csv": events, "person-samples.csv": quality, "paired-output.csv": paired_output,
        "graph-data.csv": agg, "paired-deltas.csv": paired, "exp07-capacity.csv": capacity,
        "exp01-throughput.csv": throughput,
    }
    for name, rows in outputs.items():
        csv_output(folder / name, rows, ("no_measurement",))
    for experiment in range(1, 8):
        csv_output(tables / f"exp{experiment:02}.csv",
                   [row for row in agg if row["experiment"] == experiment], ("no_measurement",))
    write_index(folder, statuses, agg, capacity, throughput)
    write_json(folder / "verification.json", {
        "realtime_planned": len(statuses), "realtime_valid": len(metrics_by_run),
        "throughput_valid": len(throughput),
        "verified_invariants": ["camera/absolute/source/loop identities", "frame and cutoff ledgers",
                               "batch membership", "clock ordering", "fixed Seg IDs", "packet/frame joins",
                               "requested decoder per receiver", "independent CSV recount of completion and loss",
                               "throughput FPS and GPU/VRAM"],
        "issues": [row for row in statuses if row["state"] != "complete"],
    })
    report_logs = {"artifacts.csv", "verify.log", "verify-final.log"}
    artifacts = [{"path": path.relative_to(folder).as_posix(), "bytes": path.stat().st_size, "sha256": sha256(path)}
                 for path in sorted(folder.rglob("*")) if path.is_file() and path.name not in report_logs]
    write_csv(folder / "artifacts.csv", artifacts)
    return statuses


def write_index(folder, statuses, aggregate, capacity, throughput):
    values = {(row["experiment"], row["condition"], row["channels"], row["metric"]): row for row in aggregate}
    status_counts = collections.Counter(row["state"] for row in statuses)
    by_condition = collections.defaultdict(collections.Counter)
    for row in statuses:
        by_condition[(row["experiment"], row["condition"], row["channels"])][row["state"]] += 1
    rows = [
        "# IVS 실험 1~7 결과 인덱스", "",
        f"실행 ID `{folder.name}`. 실시간 {status_counts['complete']}/{len(statuses)}회 검산 통과. "
        f"별도 무제한 탐지 {len(throughput)}/4회 검산 통과.", "",
        "## 전체 비교표", "",
        "각 셀은 실행별 지표의 평균 [최솟값–최댓값]이다. 지연은 실행별 가장 느린 카메라의 p95를 사용한다. "
        "실험 7 지연은 대응 패킷의 디코딩 호출 직전부터, 실험 1~6은 디코더 반환부터 측정했다. "
        "완료율의 분모는 예정 탐지 ID이며 실험 5는 탐지 간격을 적용한 수다.", "",
        "| 실험 | 조건 | 채널 | 검산/예정 | 탐지 FPS | 완료율 % | GPU % | CPU % | 최대 VRAM MiB | 최장 카메라 p95 ms |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (experiment, condition, channels), counts in sorted(by_condition.items()):
        latency = "worst_camera_predecode_p95_ms" if experiment == 7 else "worst_camera_p95_ms"
        selection = ["detect_fps", "completion_pct", "gpu_pct", "host_cpu_pct", "vram_peak_mib", latency]
        fields = []
        for metric in selection:
            item = values.get((experiment, condition, channels, metric))
            if item and item["mean"] is not None:
                fields.append(f"{item['mean']:.2f} [{item['min']:.2f}–{item['max']:.2f}]")
            else:
                fields.append("—")
        rows.append(f"| {experiment} | {condition} | {channels} | {counts['complete']}/{sum(counts.values())} | " +
                    " | ".join(fields) + " |")

    rows += ["", "## 실험별 집계 및 그래프 데이터", "",
             "| 실험 | 집계표 | 함께 확인할 표 |", "|---:|---|---|"]
    extras = {
        1: "[무제한 처리량](exp01-throughput.csv), [출력 일치](exp01/output-checks.csv), [구조 비교 보고](exp01/RESULTS_KO.md)",
        2: "[반복별 배치 크기·대기](metrics.csv), [카메라별 지연](camera-metrics.csv)",
        3: "[INT8 보정·엔진 검증](inputs/yolo26n-int8.json), "
           "[INT8 커널 확인](inputs/yolo26n-int8-tactics.json), [출력 차이](paired-output.csv)",
        4: "[small 엔진 검증](inputs/yolo26s-fp16.json), [보행자 표본](person-samples.csv)",
        5: "[검출 이벤트 매칭](event-matches.csv), [건너뜀·폐기·종료 후 완료](metrics.csv)",
        6: "[축소 인코딩 명세](inputs/rtsp-1024x768.json), [채널별 페이로드 속도와 지연](camera-metrics.csv)",
        7: "[채널 용량 그래프 데이터](exp07-capacity.csv), [실제 제품 접근 및 재현 범위](PRODUCT_SCOPE.md)",
    }
    for experiment, links in extras.items():
        rows.append(f"| {experiment} | [실험 {experiment} 집계](tables/exp{experiment:02}.csv) | {links} |")
    rows += ["",
             "- [전체 그래프용 집계](graph-data.csv)에서 지표, 단위, 반복별 수치, 표본 수, 실행 ID와 원자료를 확인할 수 있다.",
             "- [실행별 공통 CSV](metrics.csv)와 [카메라별 CSV](camera-metrics.csv)에 집계에서 사용한 반복 측정값을 보존했다.",
             "- [동일 반복의 기준 대비 차이](paired-deltas.csv)는 완료한 탐지 프레임 수와 고정 Seg 건수가 같은지를 함께 기록한다.",
             "- [수동 기준](quality/truth.json)과 [전체 영상 표본](quality/scene-01.jpg), [기준선 통과 확대](quality/line-02.jpg)를 [이벤트 매칭](event-matches.csv)에 연결했다.",
             "",
             "## 실험 7 관측 범위", "",
             "| 디코더 | 검산한 대수 | 폐기가 처음 관측된 대수 |",
             "|---|---|---:|"]
    for label in ("cpu", "nvdec"):
        selected = [row for row in capacity if row["decoder"] == label]
        levels = sorted({row["channels"] for row in selected})
        first = [row["channels"] for row in selected if row["mark_first_discard"]]
        value = str(min(first)) if first else f"{max(levels)}채널까지 폐기 0" if levels else "미측정"
        rows.append(f"| {label} | {', '.join(map(str, levels)) or '—'} | {value} |")
    problem = [row for row in statuses if row["state"] != "complete"]
    rows += ["", "위 폐기는 검산을 통과한 측정 구간의 탐지 FIFO와 IPC 슬롯을 기준으로 집계했다. "
             "10채널 시작 및 수집 오류는 [재실행 기록](ATTEMPTS.md)에 있다.",
             "", "## 실행 상태와 원자료", "",
             "- [전체 상태와 실패 사유](status.csv), [재실행 기록](ATTEMPTS.md), [검산 결과](verification.json), [파일 SHA-256 인덱스](artifacts.csv).",
             "- [비교 사전 명세](PLAN.md), [지표 정의](METRICS.md), [새 환경](exp01/environment.json), [장치와 전원 상태](system.json), "
             "[입력·가중치 출처와 해시](inputs/sources.json), [실험 1 입력/설정](exp01/manifest.json), "
             "[실험 2~7 매니페스트](campaign.json).",
             "- [새 1채널 기능 검증](exp01/functional/functional.json), [새 고정 Seg 작업 목록](exp01/baseline/events.json).",
             "- 실행 원자료는 `expNN/r반복-조건/`에 있고, 인접한 `*.log`가 실행 로그다. 실험 2~7의 `*.inputs.json`에 "
             "입력·모델 경로와 해시를 저장했다. 실행 폴더의 `run.json`에 실제 채널별 수신 조건, 측정 구간과 워커 구성이 있다.",
             ""]
    if problem:
        rows += ["검산을 통과하지 못한 실행은 집계에서 제외했다.", "",
                 "| 실행 | 상태 | 상세 |", "|---|---|---|"]
        for row in problem:
            reason = (row["reason"] or "—").replace("|", "/").replace("\n", " ")
            linked = f"[로그]({row['log']})" if row["log"] and (folder / row["log"]).is_file() else row["raw"]
            rows.append(f"| {row['run_id']} | {row['state']} | {reason}. {linked} |")
        rows.append("")
    else:
        rows += ["예정한 실시간 실행이 모두 검산을 통과했다. 프레임·이벤트 미완료는 별도 성능 관측값이다.", ""]
    rows += ["## 해석 범위", "",
             "- 카메라별 영상은 동일 클립을 위상만 달리해 송출했다. 보행자 판정과 수동 이벤트는 한 장면의 표본이다.",
             "- GPU·CPU 사용률은 시스템 전체 표본이다. 완료 작업 수가 다른 반복과 탐지 간격 조건의 수치는 입력과 완료량을 함께 비교한다.",
             "- 고정 Seg는 동일 ID에 대해 작업 부하를 확인한다. 실제 추적의 보행자 통과 성능은 수동 기준 매칭 CSV에서 확인한다.",
             "- GPU 디코딩 비교는 NVDEC 결과를 호스트로 내린 뒤 공유 메모리를 통과하는 경로다. 지연 범위는 RTSP 디멀티플렉서 이후이며, "
             "제품의 장치 메모리 공유·제로카피·서비스 수준이나 시험 대수 밖의 용량은 판단 범위 밖이다.", ""]
    (folder / "INDEX.md").write_text("\n".join(rows), encoding="utf-8")


def update_handoff(folder, statuses):
    handoff = ROOT / "HANDOFF.md"
    relative = folder.relative_to(ROOT).as_posix()
    with handoff.open(encoding="utf-8", newline="") as file:
        content = file.read()
    heading = "## 새 회차 실행 계획\n\n"
    before, separator, after = content.partition(heading)
    current, blank, remaining = after.partition("\n\n")
    if not separator or not blank or f"`{folder.name}`" not in current:
        raise ValueError("The active run ID is absent from the first handoff section")
    if remaining.startswith("품질 비교는 한 공개 클립과 수동 표본 범위에 해당한다."):
        _, _, remaining = remaining.partition("\n\n")
    complete = sum(row["state"] == "complete" for row in statuses)
    throughput = read_json(folder / "verification.json")["throughput_valid"]
    state = "완료" if complete == len(statuses) and throughput == 4 else "일부 미완료"
    status = (
        f"새 회차 `{folder.name}` **{state}**. 실시간 검산은 {complete}/{len(statuses)}회, "
        f"무제한 처리량 검산은 {throughput}/4회다. 기준 이벤트와 기준 조건은 이번 회차에서 새로 측정했다. "
        f"[결과 인덱스]({relative}/INDEX.md) · [실행 상태]({relative}/status.csv) · "
        f"[재실행 기록]({relative}/ATTEMPTS.md)"
    )
    limits = (
        "품질 비교는 한 공개 클립과 수동 표본 범위에 해당한다. 고정 Seg는 동일 프레임의 작업 부하이며, "
        "실제 보행자 통과는 수동 기준과 대조했다. 실험 7은 제품 소스를 확인할 수 없는 범위에서 "
        "CPU/NVDEC 디코더의 공유 호스트 메모리 재현 경로를 6·8·10채널에서 시험했다. "
        "디코딩 호출 직전부터 탐지 완료까지를 측정했으며, 제품 제로카피와 운영 지연 한계는 검증 범위 밖이다. "
        f"[제품 코드 접근 및 재현 범위]({relative}/PRODUCT_SCOPE.md)"
    )
    with handoff.open("w", encoding="utf-8", newline="") as file:
        file.write(before + separator + status + "\n\n" + limits + blank + remaining)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--handoff", action="store_true", help="Update the first section for this run")
    args = parser.parse_args()
    folder = args.folder.resolve()
    statuses = aggregate_campaign(folder)
    if args.handoff:
        update_handoff(folder, statuses)
    counts = collections.Counter(row["state"] for row in statuses)
    print(f"Verified campaign: {dict(counts)}")
