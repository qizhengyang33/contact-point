"""Cut out the area around the wrist at every clicked ball, for the ball-detector tests (M5c).

Usage:
    python scripts/prepare_ball_crops.py

Writes output/ball_eval/crops/<video>_<frame>.jpg (native resolution) and crops.json with the
wrist, the clicked ball (crop pixels) and the torso length. Finished videos are skipped.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from tennis_contact.annotations import BallPoint, load_ball_points
from tennis_contact.metrics import body_frame, smoothed_keypoints
from tennis_contact.pose import KP, PoseTrack
from tennis_contact.video import frame_times, read_frames

HALF = 2.5  # torso lengths: more than the search area, to try other crop sizes


def cut_video(video: Path, points: list[BallPoint], out_dir: Path) -> list[dict]:
    raw_times = frame_times(video)
    times = raw_times - raw_times[0]
    track = PoseTrack.load(out_dir.parent / video.stem / "pose.npz")
    keypoints = smoothed_keypoints(track, times)
    rows = []
    for p in points:
        image = read_frames(video, raw_times, p.frame, 1)[0]
        wrist = keypoints[p.frame, KP["right_wrist"]]
        torso = body_frame(keypoints, times, p.frame).torso
        x0, y0 = np.maximum(np.round(wrist - HALF * torso), 0).astype(int)
        x1, y1 = np.round(wrist + HALF * torso).astype(int)
        name = f"{video.stem}_{p.frame}.jpg"
        cv2.imwrite(
            str(out_dir / "crops" / name), image[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, 95]
        )
        rows.append(
            {"video": video.stem, "frame": p.frame, "file": name, "torso": torso,
             "wrist": [float(wrist[0] - x0), float(wrist[1] - y0)],
             "ball": [p.x - float(x0), p.y - float(y0)]}
        )  # fmt: skip
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("output/ball_eval"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    (args.out_dir / "crops").mkdir(parents=True, exist_ok=True)

    points = [p for p in load_ball_points(Path("data/annotations/ball_points.csv")) if p.visible]
    index = args.out_dir / "crops.json"
    rows = json.loads(index.read_text()) if index.exists() else []
    done = {(r["video"], r["frame"]) for r in rows}
    todo: dict[str, list[BallPoint]] = {}
    for p in points:
        if (Path(p.video).stem, p.frame) not in done:
            todo.setdefault(p.video, []).append(p)
    chunks = [(v, ps[i : i + 40]) for v, ps in todo.items() for i in range(0, len(ps), 40)]
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(cut_video, args.raw_dir / v, ps, args.out_dir) for v, ps in chunks]
        for job in jobs:
            rows += job.result()
    rows.sort(key=lambda r: (r["video"], r["frame"]))
    index.write_text(json.dumps(rows, indent=1))
    print(f"{len(rows)} crops in {args.out_dir / 'crops'}")


if __name__ == "__main__":
    main()
