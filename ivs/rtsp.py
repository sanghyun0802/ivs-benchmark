import contextlib
import socket
import subprocess
import threading
import time
from dataclasses import dataclass

import av
import psutil

from .common import RUNTIME, config, local_tool, read_json, write_json
from .video import publisher_input, source_index

STATE = RUNTIME / "publishers.json"
MTX_CONFIG = RUNTIME / "mediamtx.yml"


def camera_name(channel):
    return f"cam{channel+1:02d}"


def address(channel, settings):
    return f"rtsp://127.0.0.1:{settings['rtsp_port']}/{camera_name(channel)}"


def setup_server(settings):
    RUNTIME.mkdir(exist_ok=True)
    port = settings["rtsp_port"]
    with socket.socket() as connection:
        if connection.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError(f"RTSP port {port} already in use. Stop the project's publishers first.")
    MTX_CONFIG.write_text(
        f"rtspAddress: 127.0.0.1:{port}\nrtspTransports: [tcp]\n"
        "rtmp: false\nhls: false\nwebrtc: false\nsrt: false\nmoq: false\n"
        "paths:\n  all_others:\n",
        encoding="utf-8",
    )


def launch(command, log, owned):
    with log.open("wb") as output:
        process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    try:
        details = psutil.Process(process.pid)
        entry = {"pid": process.pid, "started": details.create_time(), "exe": details.exe()}
    except psutil.Error as error:
        raise RuntimeError(f"Failed to launch {command[0]}; see {log}") from error
    owned.append((process, entry))
    return process


def stop_processes(entries):
    for entry in reversed(entries):
        try:
            process = psutil.Process(entry["pid"])
            if process.create_time() == entry["started"] and process.exe().casefold() == entry["exe"].casefold():
                process.terminate()
                process.wait(5)
        except psutil.NoSuchProcess:
            pass


def stop_manual():
    if STATE.exists():
        stop_processes(read_json(STATE))
        STATE.unlink()


def start_publishers(channels, settings, folder, owned):
    fps = settings["fps"]
    inputs = [publisher_input(seek, fps) for seek in settings["seek_seconds"][:channels]]
    setup_server(settings)
    folder.mkdir(parents=True, exist_ok=True)
    server = launch([local_tool("mediamtx"), str(MTX_CONFIG)], folder / "mediamtx.log", owned)
    with socket.socket() as connection:
        for _ in range(100):
            if server.poll() is not None:
                raise RuntimeError(f"MediaMTX exited. See {folder / 'mediamtx.log'}")
            if connection.connect_ex(("127.0.0.1", settings["rtsp_port"])) == 0:
                break
            time.sleep(0.02)
        else:
            raise TimeoutError("MediaMTX did not open its RTSP port")
    ffmpeg = local_tool("ffmpeg")
    base = time.perf_counter()
    launch_times = []
    for channel in range(channels):
        target = base + settings["start_delay_ms"][channel] / 1000
        time.sleep(max(0, target - time.perf_counter()))
        launch_times.append(time.perf_counter())
        launch([
            ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "warning",
            "-re", "-stream_loop", "-1", "-i", str(inputs[channel]),
            "-map", "0:v:0", "-an", "-c", "copy",
            "-bsf:v", f"setts=pts=N/({fps}*TB):dts=N/({fps}*TB):duration=1/({fps}*TB)",
            "-f", "rtsp", "-rtsp_transport", "tcp",
            address(channel, settings),
        ], folder / f"{camera_name(channel)}-publisher.log", owned)
    return launch_times


def start_manual(channels):
    if STATE.exists():
        raise RuntimeError("Run publishers-stop before restarting the manual publishers")
    owned = []
    try:
        launch_times = start_publishers(channels, config(), RUNTIME / "publisher-logs", owned)
        write_json(STATE, [entry for _, entry in owned])
        print(f"Started {channels} project publishers after stagger {[(t-launch_times[0])*1000 for t in launch_times]} ms")
    except BaseException:
        stop_processes([entry for _, entry in owned])
        raise


@dataclass(slots=True)
class Frame:
    camera: int
    absolute: int
    source: int
    loop: int
    received: float
    image: object
    pts: int | None = None


class Identity:
    def __init__(self, first_expected, frame_count, fps):
        self.first_expected = first_expected
        self.total = frame_count
        self.fps = fps
        self.base_pts = None
        self.previous = None

    def assign(self, marker, pts_seconds):
        if not 0 <= marker < self.total:
            raise ValueError(f"Out-of-range source marker {marker}")
        if self.base_pts is None:
            offset = (marker - self.first_expected) % self.total
            if offset > 4 * self.fps:
                raise ValueError(f"First RTSP frame {marker} is too far from seek {self.first_expected}")
            self.base_absolute = self.first_expected + offset
            self.base_pts = pts_seconds
        elapsed = (pts_seconds - self.base_pts) * self.fps
        ticks = round(elapsed)
        absolute = self.base_absolute + ticks
        if abs(elapsed - ticks) > 0.3 or absolute % self.total != marker:
            raise ValueError(f"PTS/source identity mismatch: marker={marker}, ticks={elapsed:.3f}, absolute={absolute}")
        if self.previous is not None and absolute <= self.previous:
            raise ValueError(f"Duplicate or decreasing RTSP identity: {absolute} after {self.previous}")
        self.previous = absolute
        return absolute, absolute // self.total


def receive(channel, settings, frame_count, stop, callback, errors, info):
    url = address(channel, settings)
    container = None
    try:
        for _ in range(100):
            if stop.is_set():
                return
            try:
                container = av.open(url, timeout=(1.0, 2.0), options={
                    "rtsp_transport": "tcp", "probesize": "32768",
                    "analyzeduration": "1", "buffer_size": str(settings["rtsp_buffer_bytes"]),
                })
            except av.FFmpegError:
                time.sleep(0.04)
            else:
                break
        if container is None:
            raise TimeoutError(f"Could not open {url}")
        stream = container.streams.video[0]
        stream.codec_context.thread_count = settings["decode_threads"]
        identity = Identity(settings["seek_seconds"][channel] * settings["fps"], frame_count, settings["fps"])
        info[channel] = {
            "decoder": stream.codec_context.name, "mode": "CPU", "time_base": str(stream.time_base),
            "reported_rate": str(stream.average_rate), "width": stream.width, "height": stream.height,
            "decode_threads": settings["decode_threads"], "rtsp_transport": "tcp",
        }
        if (stream.width, stream.height) != (settings["width"], settings["height"]):
            raise ValueError(f"Unexpected RTSP dimensions {stream.width}×{stream.height}")
        identified = 0
        for frame in container.decode(stream):
            now = time.perf_counter()
            if stop.is_set():
                break
            if frame.pts is None:
                if identified:
                    raise ValueError("Missing presentation timestamp after RTSP synchronization")
                continue
            marker = source_index(frame)
            absolute, loop = identity.assign(marker, float(frame.pts * frame.time_base))
            identified += 1
            callback(Frame(channel, absolute, marker, loop, now, frame, frame.pts))
    except Exception as error:
        if not stop.is_set():
            errors.append(f"{camera_name(channel)} receive: {type(error).__name__}: {error}")
    finally:
        if container is not None:
            with contextlib.suppress(av.FFmpegError):
                container.close()


def receiver_threads(channels, settings, frame_count, stop, callback, errors, info):
    threads = []
    for channel in range(channels):
        thread = threading.Thread(
            target=receive, args=(channel, settings, frame_count, stop, callback, errors, info),
            name=f"{camera_name(channel)}-decoder", daemon=True,
        )
        thread.start()
        threads.append(thread)
    return threads
