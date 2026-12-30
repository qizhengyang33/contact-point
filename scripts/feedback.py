"""Feedback on one user video: pro percentiles, one sentence, and an annotated image (M5a).

Usage:
    python scripts/feedback.py data/raw/self_feed5.mov

Needs output/<video>/metrics.json with ball clicks (`analyze.py --use-labels` after
`label_contact.py --ball-mode`), output/<video>/pose.npz, and the pro reference in
output/reference/ (`build_reference.py`). Writes:
    output/<video>/feedback.json   medians, pro percentiles, verdicts, the sentence
    output/<video>/feedback.jpg    the user's most typical forehand with the pro zones drawn
                                   on their own body
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from tennis_contact.annotations import load_ball_points
from tennis_contact.feedback import Reference, assess, pro_zone_px
from tennis_contact.metrics import ContactPoint, body_frame, smoothed_keypoints
from tennis_contact.pose import PoseTrack
from tennis_contact.reference import AXES
from tennis_contact.video import frame_times, iter_frames
from tennis_contact.visualize import draw_feedback, draw_pose


def read_frame(video: Path, index: int) -> np.ndarray:
    for i, frame in enumerate(iter_frames(video)):
        if i == index:
            return frame
    raise IndexError(f"{video} has no frame {index}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video", type=Path)
    parser.add_argument("--balls", type=Path, default=Path("data/annotations/ball_points.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("output"))
    args = parser.parse_args()

    out_dir = args.out_dir / args.video.stem
    shots = [r for r in json.loads((out_dir / "metrics.json").read_text()) if r["ball"]]
    if not shots:
        raise SystemExit("No forehand with a ball click: run label_contact.py --ball-mode first.")
    reference = Reference.load(args.out_dir / "reference")
    summary, players = reference.summary, reference.players
    assessment = assess([ContactPoint(**s["ball"]) for s in shots], reference)
    results, sentence = assessment.results, assessment.sentence
    user = {axis: np.array([s["ball"][axis] for s in shots]) for axis in AXES}

    print(
        f"{len(shots)} forehands with a ball, pro reference: {len(players)} contacts, "
        f"{len(set(players))} players (each weighted the same)"
    )
    for axis, r in results.items():
        s = summary[axis]
        print(
            f"  {axis:8} you {r.value:5.2f} (IQR {np.percentile(user[axis], 25):.2f}-"
            f"{np.percentile(user[axis], 75):.2f})  pros p25-p75 {s['p25']:.2f}-{s['p75']:.2f}"
            f"  -> pro percentile {r.rank:3.0f}  {r.band}{' (confident)' if r.confident else ''}"
        )
    if assessment.preliminary:
        print(f"  Only {len(shots)} forehands: treat this as preliminary.")
    print(f"\n{sentence}")

    shot = shots[assessment.typical]
    frame = shot["frame"]
    ball = next(
        np.array([b.x, b.y])
        for b in load_ball_points(args.balls)
        if b.video == args.video.name and b.frame == frame and b.visible
    )
    track = PoseTrack.load(out_dir / "pose.npz")
    times = frame_times(args.video)
    times -= times[0]
    body = body_frame(smoothed_keypoints(track, times), times, frame)
    hip = (float(body.hip[0]), float(body.hip[1]))
    zones = [pro_zone_px(hip, body.torso, summary, lo, hi) for lo, hi in ((10, 90), (25, 75))]
    image = draw_pose(read_frame(args.video, frame), track.keypoints[frame], track.scores[frame])
    image = draw_feedback(image, zones, body.hip, ball, body.torso, sentence)
    cv2.imwrite(str(out_dir / "feedback.jpg"), image)

    report = {
        "video": args.video.name,
        "forehands": len(shots),
        "example_frame": frame,
        "axes": {a: vars(r) for a, r in results.items()},
        "sentence": sentence,
        "reference": {"contacts": len(players), "players": len(set(players))},
    }
    (out_dir / "feedback.json").write_text(json.dumps(report, indent=1))
    print(f"\nSaved {out_dir / 'feedback.json'} and {out_dir / 'feedback.jpg'} (frame {frame})")


if __name__ == "__main__":
    main()
