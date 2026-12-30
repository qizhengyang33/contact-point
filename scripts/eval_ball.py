"""Test off-the-shelf detectors on the clicked balls (M5c).

Usage:
    python scripts/prepare_ball_crops.py     # once
    python scripts/eval_ball.py              # chosen model, table per video
    python scripts/eval_ball.py --compare    # all models and crop sizes (2 min)
    python scripts/eval_ball.py --cpu        # speed without the Mac's GPU / neural engine

An answer is right when its center is within 0.1 torso lengths of the click (D6). "missed" means
no ball reported, "wrong" a ball reported farther away than that. "any" is the share of clicks
with a right candidate at any score: what a better choice between candidates could reach.
Images of all wrong and missed contacts go to output/ball_eval/failures.jpg, a sample of right
ones to successes.jpg (green: click, orange: detector).
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from tennis_contact.ball import (
    BALL,
    CROP_HALF,
    MIN_SCORE,
    MODEL_URL,
    BallDetector,
    Detection,
    crop_square,
    pick_ball,
)

MAX_ERROR = 0.1  # torso lengths
TILE = 320
GREEN, ORANGE = (90, 200, 60), (48, 114, 244)


def error(d: Detection, row: dict) -> float:
    return float(np.hypot(d.x - row["ball"][0], d.y - row["ball"][1]) / row["torso"])


def run(detector: BallDetector, rows: list, images: list, half: float) -> tuple[list, float]:
    """Detections for every crop and the median time per crop in ms."""
    found, ms = [], []
    for row, image in zip(rows, images, strict=True):
        start = time.perf_counter()
        found.append(detector.detect(image, np.array(row["wrist"]), half * row["torso"]))
        ms.append(1000 * (time.perf_counter() - start))
    return found, float(np.median(ms))


def judge(rows: list, found: list, min_score: float) -> list[tuple[str, Detection | None, bool]]:
    """Per crop: outcome (right / wrong / missed), the answer, and whether any candidate fits."""
    out = []
    for row, detections in zip(rows, found, strict=True):
        ball = pick_ball(detections, np.array(row["wrist"]), row["torso"], min_score)
        any_right = any(d.class_id == BALL and error(d, row) <= MAX_ERROR for d in detections)
        kind = "missed" if ball is None else "right" if error(ball, row) <= MAX_ERROR else "wrong"
        out.append((kind, ball, any_right))
    return out


def table(rows: list, results: list) -> None:
    print(f"{'video':<12}{'n':>5}{'right':>8}{'missed':>8}{'wrong':>7}{'any':>7}{'median err':>12}")
    for name in [*sorted({r["video"] for r in rows}), "all"]:
        part = [(r, x) for r, x in zip(rows, results, strict=True) if name in ("all", r["video"])]
        kinds = [x[0] for _, x in part]
        errors = [error(x[1], r) for r, x in part if x[0] == "right"]
        print(
            f"{name:<12}{len(part):>5}{kinds.count('right') / len(part):>8.1%}"
            f"{kinds.count('missed'):>8}{kinds.count('wrong'):>7}"
            f"{np.mean([x[2] for _, x in part]):>7.1%}{np.median(errors):>12.3f}"
        )


def tile(row: dict, image: np.ndarray, ball: Detection | None, kind: str) -> np.ndarray:
    half = 1.5 * row["torso"]
    center = np.array(row["wrist"])
    view = crop_square(image, center, half, TILE)

    def mark(x: float, y: float, color: tuple) -> None:
        p = ((np.array([x, y]) - center) / half + 1) * TILE / 2
        cv2.circle(view, (round(p[0]), round(p[1])), 14, color, 2, cv2.LINE_AA)

    mark(*row["ball"], GREEN)
    text = f"{row['video']} {row['frame']} {kind}"
    if ball is not None:
        mark(ball.x, ball.y, ORANGE)
        text += f" {ball.score:.2f}"
    cv2.rectangle(view, (0, 0), (TILE, 20), (0, 0, 0), -1)
    cv2.putText(view, text, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    return view


def save_sheet(path: Path, tiles: list[np.ndarray], cols: int = 6) -> None:
    if not tiles:
        return
    tiles = tiles + [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
    cv2.imwrite(
        str(path), np.vstack([np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)])
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dir", type=Path, default=Path("output/ball_eval"))
    parser.add_argument("--model", default="yolox_s", help="yolox_s, yolox_m or yolox_x")
    parser.add_argument(
        "--half", type=float, default=CROP_HALF, help="crop half side, torso lengths"
    )
    parser.add_argument("--min-score", type=float, default=MIN_SCORE)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    rows = json.loads((args.dir / "crops.json").read_text())
    images = [cv2.imread(str(args.dir / "crops" / r["file"])) for r in rows]
    device = "cpu" if args.cpu else "mps"

    if args.compare:
        print(f"{'model':<10}{'half':>5}{'right':>8}{'missed':>8}{'wrong':>7}{'any':>7}{'ms':>6}")
        for model in ("yolox_s", "yolox_m", "yolox_x"):
            detector = BallDetector(MODEL_URL.replace("yolox_s", model), device)
            for half in (1.25, 1.5, 2.0, 2.5):
                found, ms = run(detector, rows, images, half)
                results = judge(rows, found, args.min_score)
                kinds = [x[0] for x in results]
                print(
                    f"{model:<10}{half:>5}{kinds.count('right') / len(rows):>8.1%}"
                    f"{kinds.count('missed'):>8}{kinds.count('wrong'):>7}"
                    f"{np.mean([x[2] for x in results]):>7.1%}{ms:>6.0f}",
                    flush=True,
                )
        return

    detector = BallDetector(MODEL_URL.replace("yolox_s", args.model), device)
    found, ms = run(detector, rows, images, args.half)
    results = judge(rows, found, args.min_score)
    table(rows, results)
    print(f"{args.model}, crop half {args.half}, {ms:.0f} ms per crop (median)")
    shown = [(r, i, x) for r, i, x in zip(rows, images, results, strict=True)]
    bad = [tile(r, i, x[1], x[0]) for r, i, x in shown if x[0] != "right"]
    good = [tile(r, i, x[1], x[0]) for r, i, x in shown if x[0] == "right"]
    save_sheet(args.dir / "failures.jpg", bad)
    save_sheet(args.dir / "successes.jpg", good[:: max(len(good) // 18, 1)][:18])


if __name__ == "__main__":
    main()
