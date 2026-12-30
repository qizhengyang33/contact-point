"""Check sub-frame interpolation (M3b) by simulating 30 fps video from Slo-mo video.

Usage:
    python scripts/eval_subframe.py self_feed5 self_feed6

For each labeled contact of a Slo-mo video, the reference is the wrist contact point at the
audio impact time on the full frame rate (120/240 fps, frames 4-8 ms apart). Then only every
k-th frame is kept, so the video is ~30 fps, with several starting offsets (the impact falls
at a different place between two frames each time), and the contact point is measured two
ways on the 30 fps track:
    nearest      the frame closest to the impact (what a perfect manual label gives)
    interpolated keypoints interpolated to the audio impact time (M3b)
Errors are distances to the reference in torso lengths.

Caveat: real 30 fps footage also has more motion blur than frames picked from Slo-mo, which
makes pose noisier; this simulation only measures the timing part of the error.
"""

import argparse
from pathlib import Path

import numpy as np

from tennis_contact.annotations import load_labels, merge_adjacent
from tennis_contact.audio import load_audio
from tennis_contact.contact import impact_time_near
from tennis_contact.metrics import (
    smoothed_keypoints,
    wrist_contact_point,
    wrist_contact_point_at,
)
from tennis_contact.pose import PoseTrack
from tennis_contact.video import frame_times

SAMPLE_RATE = 48000
TARGET_FPS = 30


def distance(a, b) -> float:
    return float(np.hypot(a.lateral - b.lateral, a.height - b.height))


def evaluate(video: Path, label_frames: list[int], out_dir: Path) -> tuple[list, list]:
    track = PoseTrack.load(out_dir / video.stem / "pose.npz")
    times = frame_times(video)
    times -= times[0]
    samples = load_audio(video, SAMPLE_RATE)
    transient = np.abs(np.diff(samples, prepend=samples[:1]))
    full = smoothed_keypoints(track, times)

    step = round((1 / TARGET_FPS) / float(np.median(np.diff(times))))  # 4 at 120, 8 at 240
    nearest_err, interp_err = [], []
    for phase in range(step):
        keep = np.arange(phase, track.num_frames, step)
        sub_times = times[keep]
        sub_track = PoseTrack(track.keypoints[keep], track.scores[keep], track.boxes[keep], 30.0)
        sub = smoothed_keypoints(sub_track, sub_times)
        for frame in label_frames:
            impact = impact_time_near(transient, SAMPLE_RATE, float(times[frame]))
            if impact is None:
                continue
            reference = wrist_contact_point_at(full, times, impact)
            nearest = int(np.argmin(np.abs(sub_times - impact)))
            nearest_err.append(distance(wrist_contact_point(sub, sub_times, nearest), reference))
            interp_err.append(distance(wrist_contact_point_at(sub, sub_times, impact), reference))
    return nearest_err, interp_err


def describe(name: str, errors: list) -> str:
    e = np.asarray(errors)
    return (
        f"{name:<13} median {np.median(e):.3f}  90th pct {np.percentile(e, 90):.3f}  "
        f"max {e.max():.3f}  (torso lengths, n={len(e)})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("videos", nargs="+", help="Slo-mo video names or stems")
    parser.add_argument("--labels", type=Path, default=Path("data/annotations/contacts.csv"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("output"))
    args = parser.parse_args()

    labels = merge_adjacent(load_labels(args.labels))
    all_nearest, all_interp = [], []
    for name in args.videos:
        video = next(p for p in args.raw_dir.iterdir() if name in (p.name, p.stem))
        frames = [lb.frame for lb in labels if lb.video == video.name]
        nearest, interp = evaluate(video, frames, args.out_dir)
        print(f"{video.name}: simulated {TARGET_FPS} fps")
        print("  " + describe("nearest", nearest))
        print("  " + describe("interpolated", interp))
        all_nearest += nearest
        all_interp += interp
    if len(args.videos) > 1:
        print("all:")
        print("  " + describe("nearest", all_nearest))
        print("  " + describe("interpolated", all_interp))


if __name__ == "__main__":
    main()
