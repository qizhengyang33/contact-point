"""Forehands found by the analysis of the web page (``session.analyze``), against the labels.

Usage:
    python scripts/eval_page.py self_feed4 self_feed5
    python scripts/eval_page.py pro_video4@88      # the two minutes from second 88
    python scripts/eval_page.py self_feed4 --saved-pose    # the whole video, much faster

Slower than eval_contact.py (about 100 s per video), but it runs exactly what a visitor gets: two
pose models, the check against the picture, and swings without a ball left out. Videos without
labels are listed with all their contacts as "extra". ``--saved-pose`` takes the skeletons from
output/<video>/pose_two_page.npz (eval_pose_model.py page two) and runs everything after them.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from tennis_contact import session as page
from tennis_contact.annotations import load_labels, merge_adjacent
from tennis_contact.ball import BallDetector
from tennis_contact.pose import PoseTrack
from tennis_contact.webapp import clock, models

RAW = Path("data/raw")
LABELS = Path("data/annotations/contacts.csv"), Path("data/annotations/practice_contacts_draft.csv")
MATCH_S = 0.2


class SavedPose:
    """Stands in for the pose models: returns a track computed before."""

    def __init__(self, name: str):
        self.track = PoseTrack.load(Path("output") / name / "pose_two_page.npz")

    def run(self, *_: object) -> PoseTrack:
        return self.track


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("videos", nargs="+", help="name[@start second], without the extension")
    parser.add_argument("--saved-pose", action="store_true", help="whole videos, saved skeletons")
    args = parser.parse_args()
    if args.saved_pose:
        page.CLIP_S = page.MAX_DURATION_S  # the tracks cover the whole video, not two minutes
    every_label = merge_adjacent([label for path in LABELS for label in load_labels(path)])
    for argument in args.videos:
        name, _, start = argument.partition("@")
        start_s = float(start or 0)
        video = next(RAW.glob(f"{name}.*"))
        started = time.time()
        pose, detector = (SavedPose(name), BallDetector()) if args.saved_pose else models()
        session = page.analyze(video, pose, detector, start_s=start_s)
        seconds = time.time() - started
        labels = np.array([x.time_s for x in every_label if x.video == video.name]) - start_s
        labels = labels[(labels >= 0) & (labels < page.CLIP_S)]
        times = np.array([session.times[shot.frame] for shot in session.shots])
        close = np.abs(times[:, None] - labels[None]) < MATCH_S  # one row per contact
        extra = [
            clock(t) for t, is_real in zip(times, close.any(axis=1), strict=True) if not is_real
        ]
        print(f"{argument}: {close.any(axis=0).sum()} of {len(labels)} forehands, {seconds:.0f} s")
        nearest = np.where(close, np.abs(times[:, None] - labels[None]), np.inf).min(axis=0)
        frame_s = max(float(np.median(np.diff(session.times))), 1 / 60)
        missed = [clock(t) for t, off in zip(labels, nearest, strict=True) if np.isinf(off)]
        print(f"  within one frame (at least 1/60 s): {(nearest <= frame_s + 0.004).sum()}")
        print(
            f"  missed: {', '.join(missed) or 'none'}; extra: {', '.join(extra) or 'none'}",
            flush=True,
        )


if __name__ == "__main__":
    main()
