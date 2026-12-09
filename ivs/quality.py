import argparse
from pathlib import Path

import av
import cv2
import numpy as np

from .common import VIDEO, VIDEO_INFO, config, read_json
from .video import prepare_frame, source_index


def save_image(path, image):
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise RuntimeError(f"Cannot encode {path.name}")
    path.write_bytes(encoded.tobytes())


def make_sheets(folder, sources=None, prefix="scene", crop=False):
    cv2.setNumThreads(1)
    folder.mkdir(parents=True, exist_ok=True)
    total = read_json(VIDEO_INFO)["frames"]
    size = config()["input_size"]
    wanted = set(range(0, total, 25)) | {total - 1} if sources is None else set(sources)
    tiles = {}
    with av.open(str(VIDEO)) as video:
        stream = video.streams.video[0]
        stream.codec_context.thread_count = 1
        for source, frame in enumerate(video.decode(stream)):
            if source not in wanted:
                continue
            if source_index(frame) != source:
                raise RuntimeError(f"Frame identity mismatch at {source}")
            image = prepare_frame(frame, size)
            x = round(size * config()["line"]["x"])
            cv2.line(image, (x, 144), (x, 493), (0, 210, 255), 1)
            view = image[140:500, 390:565] if crop else image[140:500]
            width = 175 if crop else 320
            height = 360 if crop else 180
            tile = cv2.resize(view, (width, height))
            cv2.putText(tile, f"#{source}  {source/25:.2f}s", (8, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            tiles[source] = tile
            if len(tiles) == len(wanted):
                break
    if set(tiles) != wanted:
        raise ValueError("Some requested source frames were not decoded")
    ordered = [tiles[index] for index in sorted(tiles)]
    cols, rows = (6, 2) if crop else (4, 4)
    for offset in range(0, len(ordered), cols*rows):
        page = ordered[offset:offset+cols*rows]
        page.extend(np.zeros_like(page[0]) for _ in range(cols*rows-len(page)))
        canvas = np.vstack([np.hstack(page[row:row+cols]) for row in range(0, len(page), cols)])
        save_image(folder / f"{prefix}-{offset//(cols*rows)+1:02}.jpg", canvas)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--frames", type=int, nargs="+")
    parser.add_argument("--prefix", default="scene")
    parser.add_argument("--crop", action="store_true")
    args = parser.parse_args()
    make_sheets(args.folder, args.frames, args.prefix, args.crop)
