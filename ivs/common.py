import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
MODELS = ASSETS / "models"
SOURCE = ASSETS / "source" / "person-bicycle-car-detection.mp4"
VIDEO = ASSETS / "rtsp-2048x1536-25fps.mp4"
VIDEO_INFO = ASSETS / "video.json"
RUNTIME = ROOT / ".runtime"
RESULTS = ROOT / "results"


def config():
    return json.loads((ROOT / "config.json").read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as file:
            output = csv.DictWriter(file, fieldnames=list(rows[0]))
            output.writeheader()
            output.writerows(rows)


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def local_tool(name):
    matches = sorted((ROOT / ".tools").glob(f"{name}/**/{name}.exe"))
    if not matches and name == "ffprobe":
        matches = sorted((ROOT / ".tools" / "ffmpeg").glob("**/ffprobe.exe"))
    if not matches:
        raise FileNotFoundError(f"Project tool {name}.exe is missing from .tools")
    return str(matches[0])
