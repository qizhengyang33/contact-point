"""Contact-point metrics for every forehand in a video (M3).

Usage:
    python scripts/analyze.py data/raw/self_feed5.mov                     # automatic contacts
    python scripts/analyze.py data/raw/self_feed5.mov --use-labels        # labeled contacts
    python scripts/analyze.py data/raw/self_feed5.mov --contact-frame 1397

The wrist is measured at the exact impact time from the audio, interpolated between frames
(M3b); without a clear hit sound, at the contact frame ("timing": "frame").

Needs output/<video>/pose.npz (scripts/run_pose.py). Writes:
    output/<video>/metrics.json           per contact: frame, wrist (and ball) metrics,
                                          sensitivity of the wrist metric to +-1/+-2 frames
    output/<video>/contact_metrics.jpg    each contact with the measured offsets drawn

Metrics are in torso lengths from the hip midpoint (D6): lateral > 0 is to the player's
right (away from the body for a right-handed forehand), height > 0 is above the hips.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from tennis_contact.annotations import load_ball_points, load_labels, merge_adjacent
from tennis_contact.audio import load_audio
from tennis_contact.contact import detect_contacts, impact_time_near
from tennis_contact.metrics import (
    body_frame,
    contact_point,
    smoothed_keypoints,
    wrist_contact_point,
    wrist_contact_point_at,
    wrist_sensitivity,
)
from tennis_contact.pose import KP, PoseTrack
from tennis_contact.video import frame_times, iter_frames
from tennis_contact.visualize import crop_around, draw_contact_metrics, draw_pose

SAMPLE_RATE = 48000


def impact_near_label(transient: np.ndarray, times: np.ndarray, frame: int) -> float | None:
    """Audio impact time near a manual label, trusted only within one frame of the label.

    The label was checked by eye, so a hit sound more than a frame away is more likely
    another sound than a labeling error (e.g. self_feed1 frame 629: +67 ms).
    """
    impact = impact_time_near(transient, SAMPLE_RATE, float(times[frame]))
    step = float(np.median(np.diff(times)))
    if impact is None or abs(impact - times[frame]) > step:
        return None
    return impact


def contacts(
    args: argparse.Namespace, track: PoseTrack, times: np.ndarray
) -> list[tuple[int, float | None]]:
    """(contact frame, exact impact time from the audio or None) for each contact."""
    samples = load_audio(args.video, SAMPLE_RATE)
    transient = np.abs(np.diff(samples, prepend=samples[:1]))
    if args.contact_frame is not None or args.use_labels:
        if args.contact_frame is not None:
            frames = [args.contact_frame]
        else:
            labels = merge_adjacent(load_labels(args.labels))
            frames = [lb.frame for lb in labels if lb.video == args.video.name]
        return [(f, impact_near_label(transient, times, f)) for f in frames]
    return [(e.frame, e.impact_s) for e in detect_contacts(track, times, transient, SAMPLE_RATE)]


def measure(
    keypoints: np.ndarray,
    times: np.ndarray,
    frame: int,
    impact_s: float | None,
    ball: np.ndarray | None,
) -> dict:
    """Metrics for one contact. The wrist is taken at the audio impact time when known
    (sub-frame, M3b), else at the contact frame. The ball is measured at its clicked frame."""
    body = body_frame(keypoints, times, frame)
    at_frame = wrist_contact_point(keypoints, times, frame)
    has_impact = impact_s is not None and not np.isnan(impact_s)
    wrist = wrist_contact_point_at(keypoints, times, impact_s) if has_impact else at_frame
    shifts = wrist_sensitivity(keypoints, times, frame)
    row = {
        "frame": frame,
        "time_s": round(float(times[frame]), 4),
        "impact_s": round(float(impact_s), 4) if has_impact else None,
        "timing": "audio" if has_impact else "frame",
        "torso_px": round(body.torso, 1),
        "wrist": {"lateral": round(wrist.lateral, 3), "height": round(wrist.height, 3)},
        "wrist_at_frame": {
            "lateral": round(at_frame.lateral, 3),
            "height": round(at_frame.height, 3),
        },
        "wrist_shift_1_frame": round(max(shifts.get(-1, 0), shifts.get(1, 0)), 3),
        "wrist_shift_2_frames": round(max(shifts.get(-2, 0), shifts.get(2, 0)), 3),
        "ball": None,
    }
    if ball is not None:
        b = contact_point(ball, body)
        row["ball"] = {"lateral": round(b.lateral, 3), "height": round(b.height, 3)}
    return row


def metrics_sheet(
    video: Path,
    track: PoseTrack,
    keypoints: np.ndarray,
    times: np.ndarray,
    rows: list[dict],
    balls: dict[int, np.ndarray],
    cols: int = 4,
) -> np.ndarray:
    wanted = {r["frame"]: r for r in rows}
    tiles = []
    for i, frame in enumerate(iter_frames(video)):
        if i in wanted:
            r = wanted[i]
            body = body_frame(keypoints, times, i)
            image = draw_pose(frame, track.keypoints[i], track.scores[i])
            image = draw_contact_metrics(
                image, body.hip, body.shoulder, keypoints[i, KP["right_wrist"]], balls.get(i)
            )
            tile = crop_around(image, track.boxes[i], size=420)
            caption = f"{i}  wrist {r['wrist']['lateral']:.2f}, {r['wrist']['height']:.2f}"
            if r["ball"]:
                caption += f"  ball {r['ball']['lateral']:.2f}, {r['ball']['height']:.2f}"
            cv2.rectangle(tile, (0, 0), (tile.shape[1], 26), (0, 0, 0), -1)  # (lateral, height)
            cv2.putText(
                tile,
                caption,
                (6, 19),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            tiles.append(tile)
        if i >= max(wanted):
            break
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[k : k + cols]) for k in range(0, len(tiles), cols)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video", type=Path)
    parser.add_argument("--contact-frame", type=int, help="analyze only this frame")
    parser.add_argument("--use-labels", action="store_true", help="use the labeled contacts")
    parser.add_argument("--labels", type=Path, default=Path("data/annotations/contacts.csv"))
    parser.add_argument("--balls", type=Path, default=Path("data/annotations/ball_points.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("output"))
    args = parser.parse_args()

    out_dir = args.out_dir / args.video.stem
    track = PoseTrack.load(out_dir / "pose.npz")
    times = frame_times(args.video)
    times -= times[0]
    keypoints = smoothed_keypoints(track, times)
    balls = {
        b.frame: np.array([b.x, b.y])
        for b in load_ball_points(args.balls)
        if b.video == args.video.name and b.visible
    }

    rows = [measure(keypoints, times, f, t, balls.get(f)) for f, t in contacts(args, track, times)]

    print(f"{'frame':>6} {'time':>8} {'timing':>6} | wrist lat height | shift 1f 2f | ball lat  h")
    for r in rows:
        ball = f"{r['ball']['lateral']:8.2f} {r['ball']['height']:6.2f}" if r["ball"] else ""
        print(
            f"{r['frame']:6d} {r['time_s']:8.3f} {r['timing']:>6} | {r['wrist']['lateral']:9.2f} "
            f"{r['wrist']['height']:6.2f} | {r['wrist_shift_1_frame']:7.2f} "
            f"{r['wrist_shift_2_frames']:4.2f} | {ball}"
        )
    lat = np.array([r["wrist"]["lateral"] for r in rows])
    hgt = np.array([r["wrist"]["height"] for r in rows])
    print(
        f"\n{len(rows)} contacts. wrist lateral median {np.median(lat):.2f} "
        f"(IQR {np.percentile(lat, 25):.2f}-{np.percentile(lat, 75):.2f}), height median "
        f"{np.median(hgt):.2f} (IQR {np.percentile(hgt, 25):.2f}-{np.percentile(hgt, 75):.2f})"
    )

    (out_dir / "metrics.json").write_text(json.dumps(rows, indent=1))
    sheet = metrics_sheet(args.video, track, keypoints, times, rows, balls)
    cv2.imwrite(str(out_dir / "contact_metrics.jpg"), sheet)
    print(f"Saved {out_dir / 'metrics.json'} and {out_dir / 'contact_metrics.jpg'}")


if __name__ == "__main__":
    main()
