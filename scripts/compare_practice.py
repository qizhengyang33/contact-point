"""Contact points in rallies against self-fed drop hits (RESULTS R12).

Usage:
    python scripts/compare_practice.py

Reads the draft labels of the practice videos (frames found by the contact detection and checked
by eye, not by a second person) and lets the ball detector find the ball. Forehands without a ball
in the contact frame are left out. Also prints how the lateral distance depends on where the player
stands in the picture (camera perspective), for us and for the pro reference (RESULTS R13).
"""

import csv
from pathlib import Path

import numpy as np

from tennis_contact.annotations import load_ball_points
from tennis_contact.ball import BallDetector
from tennis_contact.metrics import body_frame, contact_point, smoothed_keypoints
from tennis_contact.pose import KP, PoseTrack
from tennis_contact.reference import load_used_reference
from tennis_contact.session import LATERAL_RANGE
from tennis_contact.video import frame_times, probe_video, read_frames

DRAFT = Path("data/annotations/practice_contacts_draft.csv")
CLICKS = Path("data/annotations/ball_points.csv")
SELF_FED = "self_feed5.mov"
REFERENCE = Path("output/reference/reference.csv")

# Where the lines along the court meet in the picture (0 left, 1 right), read off the sidelines by
# hand: the camera points straight down the court there and the lateral distance is undistorted.
VANISHING_POINT = {
    "self_feed5.mov": 0.466,
    "real_practice1.mov": 0.540,
    "real_practice2.mov": 0.546,
    "real_practice3.mov": 0.548,
    "real_practice4.mov": 0.515,
    "real_practice5.mov": 0.601,
}


def measure(
    video: str, frames: list[int], balls: list[tuple[float, float]] | None, detector: BallDetector
) -> np.ndarray:
    """(n, 3): hip position in the picture (0 left, 1 right), lateral, height; NaN: no ball."""
    path = Path("data/raw") / video
    raw_times = frame_times(path)
    times = raw_times - raw_times[0]
    keypoints = smoothed_keypoints(PoseTrack.load(Path("output") / path.stem / "pose.npz"), times)
    width = probe_video(path).width
    rows = []
    for i, frame in enumerate(frames):
        body = body_frame(keypoints, times, frame)
        if balls is not None:
            ball = balls[i]
        else:
            image = read_frames(path, raw_times, frame, 1)[0]
            ball = detector.find(image, keypoints[frame, KP["right_wrist"]], body.torso)
        point = contact_point(np.array(ball), body) if ball else None
        rows.append(
            [body.hip[0] / width, point.lateral, point.height] if point else [np.nan] * 3
        )  # fmt: skip
    return np.array(rows)


def median_with_interval(values: np.ndarray) -> str:
    rng = np.random.default_rng(0)
    medians = np.median(rng.choice(values, (5000, len(values))), axis=1)
    low, high = np.percentile(medians, [5, 95])
    return f"{np.median(values):.2f} (90% interval {low:.2f} to {high:.2f})"


def show(name: str, rows: np.ndarray) -> None:
    found = rows[~np.isnan(rows[:, 0])]
    print(f"{name}: ball found in {len(found)} of {len(rows)}")
    print(f"  height  {median_with_interval(found[:, 2])}")
    print(f"  lateral {median_with_interval(found[:, 1])}")


def pro_positions() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Position in the picture, lateral and player of every used pro contact."""
    values, players = load_used_reference(REFERENCE)
    with REFERENCE.open(newline="") as f:
        used = [row for row in csv.DictReader(f) if row["status"] == "used"]
    position = np.zeros(len(used))
    for video in {row["video"] for row in used}:
        path = Path("data/raw") / video
        times = frame_times(path) - frame_times(path)[0]
        track = PoseTrack.load(Path("output") / path.stem / "pose.npz")
        keypoints = smoothed_keypoints(track, times)
        width = probe_video(path).width
        for i, row in enumerate(used):
            if row["video"] == video:
                position[i] = body_frame(keypoints, times, int(row["frame"])).hip[0] / width
    return position, values["lateral"], np.array(players)


def show_pros() -> None:
    position, lateral, players = pro_positions()
    low, high = LATERAL_RANGE
    inside = (position >= low) & (position <= high)
    x, y = position.copy(), lateral.copy()
    for player in set(players):  # differences between players are not a camera effect
        mine = players == player
        x[mine] -= x[mine].mean()
        y[mine] -= y[mine].mean()
    print(f"Pros: position p10/p50/p90 {np.percentile(position, [10, 50, 90]).round(2)}")
    print(f"  within a player {x @ y / (x @ x) / 10:+.2f} lateral per 10% of the width")
    print(f"  in the range {low}-{high}: {inside.sum()} of {len(position)}")
    for name, values in (("all", lateral), ("in the range", lateral[inside])):
        print(f"  lateral p10/p50/p90, {name}: {np.percentile(values, [10, 50, 90]).round(2)}")


def main() -> None:
    detector = BallDetector()
    with DRAFT.open(newline="") as f:
        labels = list(csv.DictReader(f))
    rally, feeds, offsets = [], [], []
    for video in sorted({row["video"] for row in labels}):
        mine = [row for row in labels if row["video"] == video]
        rows = measure(video, [int(row["frame"]) for row in mine], None, detector)
        is_feed = np.array([row["drop_feed"] == "1" for row in mine])
        rally.append(rows[~is_feed])
        offsets.append(rows[~is_feed, 0] - VANISHING_POINT[video])
        feeds.append(rows[is_feed])
    clicks = [p for p in load_ball_points(CLICKS) if p.video == SELF_FED and p.x is not None]
    self_fed = measure(
        SELF_FED, [p.frame for p in clicks], [(p.x, p.y) for p in clicks], detector
    )  # fmt: skip

    rally_rows = np.concatenate(rally)
    show("Rally", rally_rows)
    show("Drop feeds that start a rally", np.concatenate(feeds))
    show("Self-fed", self_fed)
    same_place = (rally_rows[:, 0] >= self_fed[:, 0].min()) & (
        rally_rows[:, 0] <= self_fed[:, 0].max()
    )
    show("Rally, same part of the picture as self-fed", rally_rows[same_place])

    found = rally_rows[~np.isnan(rally_rows[:, 0])]
    for axis, column in (("lateral", 1), ("height", 2)):
        slope = np.polyfit(found[:, 0], found[:, column], 1)[0] / 10
        corr = np.corrcoef(found[:, 0], found[:, column])[0, 1]
        print(f"{axis} against position: correlation {corr:.2f}, {slope:+.2f} per 10% of the width")
    low, high = LATERAL_RANGE
    show(f"Rally, in the range {low}-{high}", found[(found[:, 0] >= low) & (found[:, 0] <= high)])

    offset = np.concatenate(offsets)[~np.isnan(rally_rows[:, 0])]
    at = np.median(self_fed[:, 0]) - VANISHING_POINT[SELF_FED]
    line = np.polyfit(offset, found[:, 1], 1)
    print(
        f"Same viewing angle as self-fed ({at:+.2f} from the vanishing point): rally lateral "
        f"{np.polyval(line, at):.2f}, self-fed {np.median(self_fed[:, 1]):.2f}"
    )
    show_pros()


if __name__ == "__main__":
    main()
