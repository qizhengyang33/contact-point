"""Contact frames with and without the check against the picture (strike.py), against the labels.

Usage:
    python scripts/eval_strike.py self_feed2 real_practice1      # sound as it is
    python scripts/eval_strike.py pro_video4 --mute              # as if the video had no sound

Needs output/<video>/pose.npz (run_pose.py). Labels: contacts.csv, and for the practice videos
practice_contacts_draft.csv. An estimate belongs to the nearest label within 0.35 s. With pro
footage, pose exists only around the labels, so extra detections are not counted.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from tennis_contact.annotations import load_labels, merge_adjacent
from tennis_contact.ball import BallDetector
from tennis_contact.contact import detect_contacts
from tennis_contact.metrics import smoothed_keypoints
from tennis_contact.pose import PoseTrack
from tennis_contact.session import SAMPLE_RATE, Clip, check_hits, load_transient
from tennis_contact.video import frame_times, probe_video

RAW = Path("data/raw")
LABELS = Path("data/annotations/contacts.csv"), Path("data/annotations/practice_contacts_draft.csv")
MATCH_S = 0.35


def errors(found: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Seconds from the nearest label, for the times that have one within MATCH_S."""
    nearest = labels[np.abs(found[:, None] - labels[None]).argmin(1)]
    off = found - nearest
    return off[np.abs(off) <= MATCH_S]


def summary(off: np.ndarray, frame_s: float) -> str:
    within = [np.mean(np.abs(off) <= k * frame_s + 0.004) for k in (1, 2)]
    share = f"{within[0]:.0%} / {within[1]:.0%}"
    return f"median {1000 * np.median(off):4.0f} ms, within 1 / 2 frames {share}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("videos", nargs="+", help="names without folder and extension")
    parser.add_argument("--mute", action="store_true", help="ignore the sound")
    args = parser.parse_args()
    detector = BallDetector()
    every_label = merge_adjacent([label for path in LABELS for label in load_labels(path)])
    for name in args.videos:
        video = next(RAW.glob(f"{name}.*"))
        raw_times = frame_times(video)
        times = raw_times - raw_times[0]
        labels = np.array([times[x.frame] for x in every_label if x.video == video.name])
        track = PoseTrack.load(Path("output") / name / "pose.npz")
        transient = None if args.mute else load_transient(video)
        estimates = detect_contacts(track, times, transient, SAMPLE_RATE)
        clip = Clip(probe_video(video), raw_times, 0, times, smoothed_keypoints(track, times))
        started = time.time()
        after = np.array(check_hits(clip, estimates, detector))
        seconds = time.time() - started
        before = np.array([e.time_s if args.mute else e.impact_s for e in estimates])
        frame_s = max(float(np.median(np.diff(times))), 1 / 60)
        print(f"{name}: {len(labels)} labels, {len(estimates)} contacts, check {seconds:.0f} s")
        print(f"  before {summary(errors(before, labels), frame_s)}")
        print(
            f"  after  {summary(errors(after, labels), frame_s)}, {np.sum(after != before)} changed"
        )


if __name__ == "__main__":
    main()
