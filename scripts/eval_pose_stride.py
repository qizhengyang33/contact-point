"""Contact detection with pose at ~30 fps, for every possible first frame (RESULTS R8).

Usage:
    python scripts/eval_pose_stride.py

The web page runs pose on every k-th frame. Which frames those are depends on where the video
starts, so the saved full-rate keypoints are thinned out with every starting offset.
"""

from pathlib import Path

import numpy as np

from tennis_contact.annotations import load_labels, merge_adjacent
from tennis_contact.audio import load_audio
from tennis_contact.contact import detect_contacts, nearest_frame
from tennis_contact.pose import PoseTrack
from tennis_contact.session import SAMPLE_RATE, pose_stride
from tennis_contact.video import frame_times

VIDEOS = ("self_feed5.mov", "self_feed6.mov")
MAX_DISTANCE_S = 0.15


def main() -> None:
    labels = merge_adjacent(load_labels(Path("data/annotations/contacts.csv")))
    for video in VIDEOS:
        path = Path("data/raw") / video
        times = frame_times(path)
        times -= times[0]
        samples = load_audio(path, SAMPLE_RATE)
        transient = np.abs(np.diff(samples, prepend=samples[:1]))
        track = PoseTrack.load(Path("output") / path.stem / "pose.npz")
        fps = (len(times) - 1) / times[-1]
        stride = pose_stride(fps)
        frames = [lb.frame for lb in labels if lb.video == video]
        right = extra = 0
        for start in range(stride):
            keep = np.arange(start, track.num_frames, stride)
            thinned = PoseTrack(
                track.keypoints[keep], track.scores[keep], track.boxes[keep], fps / stride
            )
            impacts = [
                e.impact_s for e in detect_contacts(thinned, times[keep], transient, SAMPLE_RATE)
            ]
            for frame in frames:
                nearest = min(impacts, key=lambda t: abs(t - times[frame]))
                if abs(nearest_frame(times, nearest) - frame) <= 1:
                    right += 1
                else:
                    print(f"  start {start}: label {frame} off by {nearest - times[frame]:+.3f} s")
            extra += sum(min(abs(t - times[f]) for f in frames) > MAX_DISTANCE_S for t in impacts)
        print(
            f"{video}: every {stride}th frame, {stride} starts: "
            f"{right}/{stride * len(frames)} within 1 frame, {extra} extra"
        )


if __name__ == "__main__":
    main()
