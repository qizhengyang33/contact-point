"""Faster pose settings against RTMPose-x with a person search every 10 frames, "now" (R14, R15).

Usage:
    python scripts/eval_pose_model.py run m self_feed1 real_practice2   # compute the pose
    python scripts/eval_pose_model.py compare m                         # all videos that have it
    python scripts/eval_pose_model.py simulate sim self_feed1           # from "m" and "now"
    python scripts/eval_pose_model.py page two self_feed1               # the page's analysis, timed

Settings: "m" small pose model, "x30" person search every 30 frames, "m30" both, "two" the two-stage
pose of the web page, "sim" the same put together from saved tracks. ``page`` runs everything the
web page does after the upload (default: on the CPU) and also saves the pose for ``compare``.

All settings see the frames the web page would use (about 30 per second). ``compare`` reports the
contact detection against the labels, and how much the contact point changes when only the pose
does: same frame, same ball. Labels: contacts.csv, and a draft by the AI assistant for the practice
videos.
"""

import argparse
import time
from itertools import islice
from pathlib import Path

import numpy as np

from tennis_contact.annotations import load_labels, merge_adjacent
from tennis_contact.ball import BallDetector
from tennis_contact.contact import detect_contacts, nearest_frame, swing_windows
from tennis_contact.metrics import body_frame, contact_point, smoothed_keypoints
from tennis_contact.pose import KP, PoseEstimator, PoseTrack
from tennis_contact.session import (
    DETECT_EVERY,
    SAMPLE_RATE,
    analyze,
    load_transient,
    pose_stride,
    upsample_keypoints,
)
from tennis_contact.two_stage import TwoStagePose
from tennis_contact.video import frame_times, iter_frames, probe_video, read_frames

RAW, OUT = Path("data/raw"), Path("output")
LABEL_FILES = [
    Path("data/annotations") / n for n in ("contacts.csv", "practice_contacts_draft.csv")
]
SETTINGS = {"m": ("m", 10), "x30": ("x", 30), "m30": ("m", 30)}  # pose model, detect_every
MAX_DISTANCE_S = 0.15


def pose_file(setting: str) -> str:
    return f"pose_{setting}_page.npz"


def run(setting: str, name: str) -> None:
    video = RAW / f"{name}.mov"
    info = probe_video(video)
    stride = pose_stride(info.measured_fps)
    frames = islice(iter_frames(video), 0, None, stride)
    count = len(frame_times(video)[::stride])
    model, detect_every = SETTINGS[setting]
    estimator = PoseEstimator(model=model, detect_every=detect_every)
    track = estimator.run(frames, count, info.measured_fps / stride)
    track.save(OUT / name / pose_file(setting))
    print(f"{setting} {name}: saved {count} frames", flush=True)


def load_now(name: str, stride: int) -> PoseTrack:
    """The saved full-rate track of the large model, on the frames of the web page."""
    full = PoseTrack.load(OUT / name / "pose.npz")
    return PoseTrack(
        full.keypoints[::stride], full.scores[::stride], full.boxes[::stride], full.fps / stride
    )


def simulate(setting: str, name: str) -> None:
    """The two-stage track without running a model: "m" everywhere, "now" around its swings."""
    video = RAW / f"{name}.mov"
    stride = pose_stride(probe_video(video).measured_fps)
    raw_times = frame_times(video)
    small, large = PoseTrack.load(OUT / name / pose_file("m")), load_now(name, stride)
    known = raw_times[::stride] - raw_times[0]
    mask = swing_windows(small, known, load_transient(video), SAMPLE_RATE)
    keypoints = np.where(mask[:, None, None], large.keypoints, small.keypoints)
    scores = np.where(mask[:, None], large.scores, small.scores)
    track = PoseTrack(keypoints, scores, small.boxes, small.fps, mask)
    track.save(OUT / name / pose_file(setting))
    print(f"{name}: large model on {mask.sum()} of {len(mask)} frames ({mask.mean():.0%})")


class RecordedPose:
    """The pose step of ``analyze``, one- or two-stage, that keeps its track and its time."""

    def __init__(self, setting: str, device: str):
        if setting == "two":
            self.pose = TwoStagePose(device, DETECT_EVERY)
        else:
            model, detect_every = SETTINGS[setting]
            self.pose = PoseEstimator(device=device, model=model, detect_every=detect_every)

    def run(self, info, raw_times, stride, *rest) -> PoseTrack:  # noqa: ANN001, ANN002
        start = time.perf_counter()
        if isinstance(self.pose, TwoStagePose):
            self.track = self.pose.run(info, raw_times, stride, *rest)
        else:
            frames = islice(iter_frames(info.path), 0, None, stride)
            count = len(raw_times[::stride])
            self.track = self.pose.run(frames, count, info.measured_fps / stride)
        self.seconds = time.perf_counter() - start
        return self.track


def page(setting: str, names: list[str], device: str) -> None:
    """Everything the page does between the upload and the first forehand."""
    pose, detector = RecordedPose(setting, device), BallDetector(device=device)
    for name in names:
        start = time.perf_counter()
        session = analyze(RAW / f"{name}.mov", pose, detector)
        seconds = time.perf_counter() - start
        pose.track.save(OUT / name / pose_file(setting))
        n = pose.track.num_frames
        precise = 1.0 if pose.track.precise is None else pose.track.precise.mean()
        print(
            f"{setting} {name}: video {session.times[-1]:.0f} s, analysis {seconds:.0f} s, "
            f"of it pose {pose.seconds:.0f} s ({1000 * pose.seconds / n:.0f} ms per frame, {n} "
            f"frames, large model on {precise:.0%}); {len(session.shots)} forehands, ball found in "
            f"{sum(s.ball is not None for s in session.shots)}",
            flush=True,
        )


def compare(setting: str, name: str, labels: list[int], detector: BallDetector) -> np.ndarray:
    """Prints the scores of one video; returns (n, 4): lateral and height now, then with
    ``setting``."""
    video = RAW / f"{name}.mov"
    raw_times = frame_times(video)
    times = raw_times - raw_times[0]
    stride = pose_stride(probe_video(video).measured_fps)
    known = times[::stride]
    now = load_now(name, stride)
    new = PoseTrack.load(OUT / name / pose_file(setting))
    transient = load_transient(video)

    bodies, errors, line = [], [], f"{name:<15}"
    for label, track in (("now", now), (setting, new)):
        found = [
            nearest_frame(times, e.impact_s)
            for e in detect_contacts(track, known, transient, SAMPLE_RATE)
        ]
        near = [[f for f in found if abs(times[f] - times[lb]) <= MAX_DISTANCE_S] for lb in labels]
        hits = sum(bool(n) for n in near)
        off = [min((abs(f - lb) for f in n), default=np.inf)
               for n, lb in zip(near, labels, strict=True)]  # fmt: skip
        exact = sum(o <= 1 for o in off)
        errors.append(off)
        line += f" | {label}: {hits}/{len(labels)}, within 1 frame {exact}, extra "
        line += f"{len(found) - hits}"
        bodies.append(upsample_keypoints(smoothed_keypoints(track, known), known, times))
    worse = [lb for lb, a, b in zip(labels, *errors, strict=True) if b > a]
    print(line + f" | labels missed or farther off than now: {worse or 'none'}")

    rows, balls_found = [], np.zeros(2, int)
    for frame in labels:
        image = read_frames(video, raw_times, frame, 1)[0]
        body = [body_frame(k, times, frame) for k in bodies]
        balls = [
            detector.find(image, k[frame, KP["right_wrist"]], b.torso)
            for k, b in zip(bodies, body, strict=True)
        ]
        balls_found += [ball is not None for ball in balls]
        if None not in balls:
            points = [contact_point(np.array(balls[0]), b) for b in body]
            rows.append([v for p in points for v in (p.lateral, p.height)])
    table = np.array(rows)
    change = np.median(table[:, 2:] - table[:, :2], axis=0)
    print(
        f"  ball found {balls_found[0]} -> {balls_found[1]}; contact point changes by "
        f"{change[0]:+.2f} lateral, {change[1]:+.2f} height (median)"
    )
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("run", "simulate", "page", "compare"))
    parser.add_argument("setting", choices=(*SETTINGS, "sim", "two"))
    parser.add_argument("videos", nargs="*")
    parser.add_argument("--device", default="cpu", help="for page: cpu, or mps (CoreML)")
    args = parser.parse_args()
    if args.action == "page":
        page(args.setting, args.videos, args.device)
        return
    if args.action in ("run", "simulate"):
        for name in args.videos:
            (run if args.action == "run" else simulate)(args.setting, name)
        return

    labels = [lb for path in LABEL_FILES for lb in merge_adjacent(load_labels(path))]
    detector = BallDetector()
    tables = []
    for path in sorted(OUT.glob(f"*/{pose_file(args.setting)}")):
        name = path.parent.name
        if args.videos and name not in args.videos:
            continue
        frames = [lb.frame for lb in labels if lb.video == f"{name}.mov"]
        tables.append(compare(args.setting, name, frames, detector))
    rows = np.concatenate(tables)
    print(f"\nContact point, {len(rows)} forehands, {args.setting} minus now (torso lengths):")
    for i, axis in enumerate(("lateral", "height")):
        change = rows[:, i + 2] - rows[:, i]
        low, high = np.percentile(change, [5, 95])
        print(
            f"  {axis:<8} median {np.median(change):+.3f}, middle 90% {low:+.3f} to {high:+.3f}; "
            f"median of all {np.median(rows[:, i]):.2f} -> {np.median(rows[:, i + 2]):.2f}"
        )


if __name__ == "__main__":
    main()
