import json
import math
import subprocess

from .common import ROOT, RUNTIME, SOURCE, VIDEO, VIDEO_INFO, config, local_tool, read_json, sha256, write_json

MARKER_BITS = 14
CELL = 16
MARKER_X = 16
MARKER_Y = 8
MARKER_ROW = 16
MARKER_CELLS = MARKER_BITS + 2


def probe(path, count=False):
    args = ["-count_frames"] if count else []
    output = subprocess.check_output([
        local_tool("ffprobe"), "-v", "error", *args, "-select_streams", "v:0",
        "-show_streams", "-show_format", "-of", "json", str(path),
    ])
    return json.loads(output)


def marker_filter():
    filters = []
    for row in range(2):
        y = MARKER_Y + row * MARKER_ROW
        filters.append(f"drawbox=x={MARKER_X}:y={y}:w={MARKER_CELLS*CELL}:h={CELL}:c=black:t=fill")
        for cell in range(MARKER_CELLS):
            x = MARKER_X + cell * CELL
            box = f"drawbox=x={x}:y={y}:w={CELL}:h={CELL}:c=white:t=fill"
            if cell in (0, MARKER_CELLS - 1):
                if cell == (0 if row == 0 else MARKER_CELLS - 1):
                    filters.append(box)
                continue
            expression = f"bitand(n,{1 << (cell-1)})"
            if row:
                expression = f"not({expression})"
            filters.append(f"{box}:enable='{expression}'")
    return filters


def prepare():
    settings = config()
    width, height, fps = (settings[key] for key in ("width", "height", "fps"))
    original = probe(SOURCE, count=True)
    stream = original["streams"][0]
    if int(stream["nb_read_frames"]) <= 0:
        raise ValueError("Original video yielded no decoded frames")
    sar_num, sar_den = map(int, stream.get("sample_aspect_ratio", "1:1").replace("N/A", "1:1").split(":"))
    original_w = stream["width"] * sar_num / sar_den
    scale = min(width / original_w, height / stream["height"])
    content_w = math.floor(original_w * scale / 2) * 2
    content_h = math.floor(stream["height"] * scale / 2) * 2
    pad_x = ((width - content_w) // 4) * 2
    pad_y = ((height - content_h) // 4) * 2
    if pad_y < MARKER_Y + 2 * MARKER_ROW:
        raise ValueError("The source has insufficient top padding for its frame marker")
    vf = [
        f"fps={fps}", f"scale={content_w}:{content_h}:flags=lanczos", "setsar=1",
        f"pad={width}:{height}:{pad_x}:{pad_y}:black", *marker_filter(),
    ]
    args = [
        local_tool("ffmpeg"), "-hide_banner", "-loglevel", "warning", "-nostdin",
        "-n", "-i", str(SOURCE), "-map", "0:v:0", "-an", "-vf", ",".join(vf),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-g", str(fps), "-keyint_min", str(fps), "-sc_threshold", "0", "-bf", "0",
        "-movflags", "+faststart", str(VIDEO),
    ]
    if not VIDEO.exists():
        subprocess.run(args, check=True)
    encoded = probe(VIDEO, count=True)
    converted = encoded["streams"][0]
    frames = int(converted["nb_read_frames"])
    if frames >= 1 << MARKER_BITS or frames <= fps * max(settings["seek_seconds"]):
        raise ValueError(f"Marker or seek settings cannot represent this {frames}-frame clip")
    if (converted["width"], converted["height"], converted["codec_name"], converted["avg_frame_rate"]) != (
        width, height, "h264", f"{fps}/1",
    ):
        raise ValueError(f"Unexpected encoded stream: {converted}")
    relative_paths = {str(path): path.relative_to(ROOT).as_posix() for path in (SOURCE, VIDEO)}
    write_json(VIDEO_INFO, {
        "source": original, "encoded": encoded, "frames": frames,
        "content_box": [pad_x, pad_y, pad_x + content_w, pad_y + content_h],
        "source_sha256": sha256(SOURCE), "encoded_sha256": sha256(VIDEO),
        "encode_args": [relative_paths.get(arg, arg) for arg in args[1:]],
    })
    print(f"Video: {stream['width']}x{stream['height']} {stream['avg_frame_rate']} -> {width}x{height} @ {fps}, {frames} frames")


def publisher_input(seek_seconds, fps):
    if seek_seconds == 0:
        return VIDEO
    video = read_json(VIDEO_INFO)
    duration = video["frames"] / fps
    if not 0 < seek_seconds < duration or seek_seconds != int(seek_seconds):
        raise ValueError("Publisher seek must point to a whole-second keyframe within the clip")
    RUNTIME.mkdir(exist_ok=True)
    stem = RUNTIME / f"phase-{seek_seconds}s-{video['encoded_sha256'][:12]}"
    output = stem.with_suffix(".mp4")
    if output.exists():
        return output
    playlist = stem.with_suffix(".ffconcat")
    # Relative pathname is resolved from the playlist in .runtime.
    file = f"file '../assets/{VIDEO.name}'\n"
    playlist.write_text(
        "ffconcat version 1.0\n" + file +
        f"inpoint {seek_seconds}\noutpoint {duration:.6f}\nduration {duration-seek_seconds:.6f}\n" + file +
        f"inpoint 0\noutpoint {seek_seconds}\nduration {seek_seconds}\n", encoding="ascii",
    )
    pending = stem.with_suffix(".partial.mp4")
    subprocess.run([
        local_tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-f", "concat", "-safe", "0", "-i", str(playlist), "-map", "0:v:0", "-an",
        "-c", "copy", "-movflags", "+faststart", str(pending),
    ], check=True, creationflags=subprocess.CREATE_NO_WINDOW)
    stream = probe(pending)["streams"][0]
    if int(stream["nb_frames"]) != video["frames"] or stream["avg_frame_rate"] != f"{fps}/1":
        raise ValueError(f"Phase remux changed the frame count or frame rate: {stream}")
    pending.replace(output)
    return output


def source_index(frame):
    plane = frame.planes[0]
    raw = memoryview(plane)
    rows = []
    for row in range(2):
        start = (MARKER_Y + row * MARKER_ROW + CELL // 2) * plane.line_size + MARKER_X + CELL // 2
        samples = [raw[start + column * CELL] for column in range(MARKER_CELLS)]
        if any(70 <= value <= 180 for value in samples):
            raise ValueError(f"Uncertain H.264 marker samples: {samples}")
        rows.append([value > 180 for value in samples])
    if not rows[0][0] or rows[0][-1] or any(a == b for a, b in zip(*rows)):
        raise ValueError(f"Invalid H.264 marker: {rows}")
    return sum(int(bit) << i for i, bit in enumerate(rows[0][1:-1]))
