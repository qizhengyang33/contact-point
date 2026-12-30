"""Build the pro reference distribution of the ball contact point (M4).

Usage:
    python scripts/build_reference.py
    python scripts/build_reference.py --compare self_feed5.mov     # overlay user contacts

Needs, for each pro video in the clip table, output/<video>/metrics.json from
`scripts/analyze.py data/raw/<video> --use-labels` (ball clicks included), and the video in
data/raw/ (to find repeated shots). Writes to output/reference/:
    reference.csv            every pro contact: player, camera, used or not and why, metrics
    reference_summary.json   percentiles of the used contacts (each player weighted the
                             same, 1/n per shot), per-player medians
    reference_scatter.png    ball contact points of the reference (and --compare videos)
"""

import argparse
import csv
import json
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from tennis_contact.reference import (
    AXES,
    DUPLICATE_MAX_SHIFT,
    clip_for,
    drop_sparse_players,
    find_duplicates,
    load_clips,
    percentile_rank,
    percentile_summary,
    player_bootstrap_interval,
    player_weights,
)
from tennis_contact.video import iter_frames
from tennis_contact.visualize import reference_scatter

THUMB_WIDTH = 160


def thumbnails(video: Path, frames: list[int]) -> dict[int, np.ndarray]:
    """Small grey images of the contact frames and their neighbours (one decoding pass)."""
    wanted = {f + k for f in frames for k in range(-DUPLICATE_MAX_SHIFT, DUPLICATE_MAX_SHIFT + 1)}
    thumbs = {}
    for i, frame in enumerate(iter_frames(video, target_width=THUMB_WIDTH)):
        if i in wanted:
            thumbs[i] = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if i >= max(wanted):
            break
    return thumbs


def thumbnail_lookup(video: Path, frames: list[int]) -> Callable[[int], np.ndarray]:
    """Thumbnail by frame index; indices past either end of the video are clamped."""
    thumbs = thumbnails(video, frames)
    first, last = min(thumbs), max(thumbs)
    return lambda i: thumbs[min(max(i, first), last)]


def contact_rows(video: str, rows: list[dict], clips, duplicates: dict[int, int]) -> list[dict]:
    out = []
    for r in rows:
        clip = clip_for(clips, video, r["frame"])
        if clip is None:
            status, reason = "excluded", "no clip covers this frame"
        elif not clip.use:
            status, reason = "excluded", clip.note
        elif r["frame"] in duplicates:
            status, reason = "excluded", f"repeat of frame {duplicates[r['frame']]}"
        elif not r["ball"]:
            status, reason = "excluded", "no ball click"
        else:
            status, reason = "used", ""
        ball, wrist = r["ball"] or {}, r["wrist_at_frame"]
        out.append(
            {
                "video": video,
                "frame": r["frame"],
                "player": clip.player if clip else "",
                "camera": clip.camera if clip else "",
                "status": status,
                "reason": reason,
                "ball_lateral": ball.get("lateral", ""),
                "ball_height": ball.get("height", ""),
                "wrist_lateral": wrist["lateral"],
                "wrist_height": wrist["height"],
            }
        )
    return out


def outliers(used: list[dict]) -> list[tuple[int, str, float]]:
    """Contacts beyond 1.5 IQR of the quartiles on either axis, for inspection by hand."""
    found = []
    for axis in AXES:
        v = np.array([r[f"ball_{axis}"] for r in used])
        q1, q3 = np.percentile(v, [25, 75])
        lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        found += [
            (r["frame"], axis, r[f"ball_{axis}"]) for r in used if not lo <= r[f"ball_{axis}"] <= hi
        ]
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--clips", type=Path, default=Path("data/annotations/pro_clips.csv"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("output"))
    parser.add_argument("--compare", nargs="*", default=[], help="user videos to overlay")
    args = parser.parse_args()

    clips = load_clips(args.clips)
    rows = []
    for video in sorted({c.video for c in clips}):
        metrics = json.loads((args.out_dir / Path(video).stem / "metrics.json").read_text())
        frames = [r["frame"] for r in metrics]
        duplicates = find_duplicates(frames, thumbnail_lookup(args.raw_dir / video, frames))
        print(f"{video}: {len(frames)} contacts, {len(duplicates)} repeats of earlier shots")
        rows += contact_rows(video, metrics, clips, duplicates)

    drop_sparse_players(rows)
    used = [r for r in rows if r["status"] == "used"]
    weights = player_weights([r["player"] for r in used])
    summary = {
        axis: percentile_summary([r[f"ball_{axis}"] for r in used], weights) for axis in AXES
    }
    by_player = defaultdict(list)
    for r in used:
        by_player[r["player"]].append(r)
    for axis in AXES:
        groups = [[r[f"ball_{axis}"] for r in g] for g in by_player.values()]
        summary[axis]["interval90"] = {
            f"p{q}": player_bootstrap_interval(groups, q) for q in (10, 50, 90)
        }
    summary["players"] = {
        p: {
            "n": len(g),
            "lateral_median": round(float(np.median([r["ball_lateral"] for r in g])), 3),
            "height_median": round(float(np.median([r["ball_height"] for r in g])), 3),
        }
        for p, g in sorted(by_player.items())
    }

    ref_dir = args.out_dir / "reference"
    ref_dir.mkdir(parents=True, exist_ok=True)
    with (ref_dir / "reference.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (ref_dir / "reference_summary.json").write_text(json.dumps(summary, indent=1))

    reasons = defaultdict(int)
    for r in rows:
        if r["status"] == "excluded":
            reasons[r["reason"].split(" of frame")[0]] += 1
    print(f"\nUsed {len(used)} of {len(rows)} contacts. Excluded: {dict(reasons)}")
    print("\nPercentiles, every player weighted the same (1/n per shot):")
    print(f"{'':10} {'n':>4} " + " ".join(f"{'p' + str(q):>6}" for q in (10, 25, 50, 75, 90)))
    for axis in AXES:
        s = summary[axis]
        print(
            f"{axis:10} {s['n']:4d} " + " ".join(f"{s[f'p{q}']:6.2f}" for q in (10, 25, 50, 75, 90))
        )
    print("\n90% intervals of the percentiles (resampling players):")
    for axis in AXES:
        iv = summary[axis]["interval90"]
        print(f"  {axis:8} " + "  ".join(f"{k} {lo:.2f}..{hi:.2f}" for k, (lo, hi) in iv.items()))
    print("\nPer player (median ball lateral, height):")
    for p, s in summary["players"].items():
        print(f"  {p:10} n {s['n']:2d}  {s['lateral_median']:5.2f} {s['height_median']:5.2f}")
    print("\nOutliers to inspect (beyond 1.5 IQR):", outliers(used) or "none")

    series = [("pro reference", np.array([[r["ball_lateral"], r["ball_height"]] for r in used]))]
    for video in args.compare:
        user = json.loads((args.out_dir / Path(video).stem / "metrics.json").read_text())
        pts = np.array([[r["ball"]["lateral"], r["ball"]["height"]] for r in user if r["ball"]])
        series.append((Path(video).stem, pts))
        ranks = [
            percentile_rank(float(np.median(pts[:, k])), series[0][1][:, k], weights)
            for k in (0, 1)
        ]
        print(
            f"\n{video}: median ball lateral {np.median(pts[:, 0]):.2f} "
            f"(pro percentile {ranks[0]:.0f}), height {np.median(pts[:, 1]):.2f} "
            f"(pro percentile {ranks[1]:.0f})"
        )
    lat, hgt = summary["lateral"], summary["height"]
    box = (lat["p25"], lat["p75"], hgt["p25"], hgt["p75"])
    cv2.imwrite(str(ref_dir / "reference_scatter.png"), reference_scatter(series, box))
    print(f"\nSaved {ref_dir}/reference.csv, reference_summary.json, reference_scatter.png")


if __name__ == "__main__":
    main()
