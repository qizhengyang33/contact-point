"""Manual contact-frame labels, stored in one CSV for all videos.

Columns: video (file name), frame (index), time_s (from the first frame), tag.
Tags are the hitter's own judgement of the contact point, used later to check whether the
metrics agree with what a player sees on video.
"""

import csv
import math
from dataclasses import dataclass
from pathlib import Path

TAGS = {
    "good": "contact distance looks right",
    "close": "too close to the body",
    "far": "too far from the body",
    "unsure": "cannot tell",
}

FIELDS = ["video", "frame", "time_s", "tag"]


@dataclass(frozen=True)
class ContactLabel:
    video: str
    frame: int
    time_s: float
    tag: str

    def __post_init__(self) -> None:
        if self.tag not in TAGS:
            raise ValueError(f"Unknown tag {self.tag!r}; expected one of {sorted(TAGS)}")


def load_labels(csv_path: Path) -> list[ContactLabel]:
    """Read all labels; an absent file means no labels yet."""
    if not csv_path.exists():
        return []
    with csv_path.open(newline="") as f:
        return [
            ContactLabel(row["video"], int(row["frame"]), float(row["time_s"]), row["tag"])
            for row in csv.DictReader(f)
        ]


def save_labels(csv_path: Path, labels: list[ContactLabel]) -> None:
    """Write all labels, sorted by video then frame."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for label in sorted(labels, key=lambda lb: (lb.video, lb.frame)):
            writer.writerow(
                {
                    "video": label.video,
                    "frame": label.frame,
                    "time_s": f"{label.time_s:.4f}",
                    "tag": label.tag,
                }
            )


def set_label(labels: list[ContactLabel], new: ContactLabel) -> list[ContactLabel]:
    """Add ``new``, replacing any existing label on the same video and frame."""
    kept = [lb for lb in labels if (lb.video, lb.frame) != (new.video, new.frame)]
    return [*kept, new]


def remove_nearest(
    labels: list[ContactLabel], video: str, frame: int, max_distance: int
) -> list[ContactLabel]:
    """Remove the label of ``video`` closest to ``frame``, if within ``max_distance``."""
    candidates = [
        lb for lb in labels if lb.video == video and abs(lb.frame - frame) <= max_distance
    ]
    if not candidates:
        return labels
    nearest = min(candidates, key=lambda lb: abs(lb.frame - frame))
    return [lb for lb in labels if lb is not nearest]


def merge_adjacent(labels: list[ContactLabel], max_gap_s: float = 0.1) -> list[ContactLabel]:
    """One label per contact: of labels of the same video within ``max_gap_s``, keep the
    earliest (D14). The ball can be on the strings in two consecutive frames."""
    merged: list[ContactLabel] = []
    for lb in sorted(labels, key=lambda lb: (lb.video, lb.frame)):
        last = merged[-1] if merged else None
        if last and last.video == lb.video and lb.time_s - last.time_s <= max_gap_s:
            continue
        merged.append(lb)
    return merged


# Ball position at a labeled contact frame, clicked by hand (D6). Stored separately from the
# contact labels so the contacts CSV keeps its format. x, y are full-resolution pixels (the
# same frame as the pose keypoints); NaN means the ball is not visible in that frame.
BALL_FIELDS = ["video", "frame", "x", "y"]


@dataclass(frozen=True)
class BallPoint:
    video: str
    frame: int
    x: float
    y: float

    @property
    def visible(self) -> bool:
        return not (math.isnan(self.x) or math.isnan(self.y))


def load_ball_points(csv_path: Path) -> list[BallPoint]:
    if not csv_path.exists():
        return []
    with csv_path.open(newline="") as f:
        return [
            BallPoint(row["video"], int(row["frame"]), _to_float(row["x"]), _to_float(row["y"]))
            for row in csv.DictReader(f)
        ]


def save_ball_points(csv_path: Path, points: list[BallPoint]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=BALL_FIELDS)
        writer.writeheader()
        for p in sorted(points, key=lambda p: (p.video, p.frame)):
            x, y = ("", "") if not p.visible else (f"{p.x:.1f}", f"{p.y:.1f}")
            writer.writerow({"video": p.video, "frame": p.frame, "x": x, "y": y})


def set_ball_point(points: list[BallPoint], new: BallPoint) -> list[BallPoint]:
    """Add ``new``, replacing any point on the same video and frame."""
    return [p for p in points if (p.video, p.frame) != (new.video, new.frame)] + [new]


def _to_float(text: str) -> float:
    return float(text) if text.strip() else math.nan
