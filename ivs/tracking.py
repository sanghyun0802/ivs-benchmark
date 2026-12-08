from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class Track:
    number: int
    box: np.ndarray
    last: int
    armed: bool = False
    emitted: bool = False
    previous_x: float | None = None
    near_count: int = 0


def line_coordinates(settings, content):
    left, top, right, bottom = content
    size = settings["input_size"]
    scale = min(size / settings["width"], size / settings["height"])
    offset_x = (size - round(settings["width"] * scale)) // 2
    offset_y = (size - round(settings["height"] * scale)) // 2
    line = settings["line"]
    return (
        (left + (right-left)*line["x"])*scale + offset_x,
        (top + (bottom-top)*line["y_min"])*scale + offset_y,
        (top + (bottom-top)*line["y_max"])*scale + offset_y,
        line["hysteresis_px"]*scale,
    )


class Tracker:
    def __init__(self, settings, content):
        self.x, self.y_min, self.y_max, self.band = line_coordinates(settings, content)
        self.direction = {"right": 1, "left": -1}[settings["line"]["direction"]]
        self.loop = None
        self.tracks = []
        self.next_number = 1

    def update(self, absolute, loop, boxes):
        if self.loop != loop:
            self.tracks.clear()
            self.loop = loop
        self.tracks = [track for track in self.tracks if absolute - track.last <= 12]
        boxes = boxes[np.isin(boxes[:, 5], (0, 1, 2, 3, 5, 7))]
        matches = {}
        if self.tracks and len(boxes):
            previous = np.stack([track.box for track in self.tracks])
            intersection = np.maximum(
                0, np.minimum(previous[:, None, 2:4], boxes[None, :, 2:4])
                - np.maximum(previous[:, None, :2], boxes[None, :, :2]),
            ).prod(axis=2)
            a = (previous[:, 2:4] - previous[:, :2]).prod(axis=1)
            b = (boxes[:, 2:4] - boxes[:, :2]).prod(axis=1)
            iou = intersection / np.maximum(a[:, None] + b[None, :] - intersection, 1e-6)
            same_class = previous[:, None, 5] == boxes[None, :, 5]
            costs = np.where((iou >= 0.15) & same_class, 1 - iou, 1000)
            rows, columns = linear_sum_assignment(costs)
            matches = {c: self.tracks[r] for r, c in zip(rows, columns) if costs[r, c] < 1000}
        events, nearby = [], []
        for index, box in enumerate(boxes):
            track = matches.get(index)
            if track is None:
                track = Track(self.next_number, box, absolute)
                self.next_number += 1
                self.tracks.append(track)
            x = float((box[0] + box[2]) / 2)
            y = float(box[3])
            signed_x = (x - self.x) * self.direction
            track.armed |= signed_x < -self.band
            near = abs(signed_x) <= self.band * 4 and self.y_min <= y <= self.y_max
            if near:
                track.near_count += 1
                nearby.append({"track": track.number, "x": x, "y": y, "already_emitted": track.emitted})
            crossed = track.previous_x is not None and track.previous_x < 0 <= signed_x
            if track.armed and not track.emitted and crossed and self.y_min <= y <= self.y_max:
                track.emitted = True
                events.append({"track": track.number, "class": int(box[5]), "x": x, "y": y,
                               "near_frames_so_far": track.near_count})
            track.box, track.last, track.previous_x = box, absolute, signed_x
        return events, nearby
