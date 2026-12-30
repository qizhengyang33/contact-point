"""Estimate the hitter's pose in every frame and write visual outputs for checking.

Usage:
    python scripts/run_pose.py data/raw/self_feed1.mov
    python scripts/run_pose.py data/raw/pro_video1.mp4 --around-labels 1.0 --no-video

--around-labels S runs pose only within S seconds of each labeled contact of the video (other
frames hold NaN). Used for the 14 min pro compilation, where most frames are other shots.

Outputs in output/<video name>/:
    pose.npz             keypoints, scores and hitter boxes for every frame
    skeleton.mp4         the video with the skeleton drawn (right wrist circled in red)
    contact_review.jpg   crops at every labeled contact frame (if labels exist)
"""

import argparse
import time
from pathlib import Path

import cv2

from tennis_contact.annotations import load_labels
from tennis_contact.pose import PoseEstimator, PoseTrack, frames_near
from tennis_contact.video import iter_frames, probe_video
from tennis_contact.visualize import contact_review_sheet, write_skeleton_video


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("output"))
    parser.add_argument("--labels", type=Path, default=Path("data/annotations/contacts.csv"))
    parser.add_argument("--device", default="mps", help="mps (CoreML) or cpu")
    parser.add_argument("--detect-every", type=int, default=10)
    parser.add_argument("--no-video", action="store_true", help="skip skeleton.mp4")
    parser.add_argument("--force", action="store_true", help="recompute pose.npz if it exists")
    parser.add_argument(
        "--around-labels", type=float, metavar="S", help="only frames within S s of a label"
    )
    args = parser.parse_args()

    out_dir = args.out_dir / args.video.stem
    pose_path = out_dir / "pose.npz"
    info = probe_video(args.video)
    labels = [lb for lb in load_labels(args.labels) if lb.video == args.video.name]

    active = None
    if args.around_labels is not None:
        radius = round(args.around_labels * info.measured_fps)
        active = frames_near([lb.frame for lb in labels], info.num_frames, radius)
        print(f"Pose only around {len(labels)} labels: {active.sum()} of {info.num_frames} frames")

    if pose_path.exists() and not args.force:
        print(f"Using existing {pose_path} (pass --force to recompute)")
        track = PoseTrack.load(pose_path)
    else:
        num_active = info.num_frames if active is None else int(active.sum())
        print(f"Estimating pose on {num_active} frames...")
        start = time.perf_counter()
        estimator = PoseEstimator(device=args.device, detect_every=args.detect_every)
        frames = iter_frames(args.video)
        track = estimator.run(frames, info.num_frames, info.measured_fps, active)
        elapsed = time.perf_counter() - start
        print(f"Done in {elapsed:.0f} s ({1000 * elapsed / num_active:.0f} ms per pose frame)")
        track.save(pose_path)
        print(f"Saved {pose_path}")

    if labels:
        review_path = out_dir / "contact_review.jpg"
        cv2.imwrite(str(review_path), contact_review_sheet(args.video, track, labels))
        print(f"Saved {review_path} ({len(labels)} labeled contacts)")
    if not args.no_video:
        video_path = out_dir / "skeleton.mp4"
        write_skeleton_video(args.video, track, video_path, labels)
        print(f"Saved {video_path}")


if __name__ == "__main__":
    main()
