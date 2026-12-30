"""Compare the ball-minus-wrist offset between videos, and between the user and the pros (D6).

Usage:
    python scripts/compare_ball_wrist.py                 # every output/<video>/metrics.json
    python scripts/compare_ball_wrist.py --pro pro_video1

Reads the metrics written by scripts/analyze.py --use-labels. Only contacts with a clicked,
visible ball count. Ball and wrist are compared at the same (clicked) frame, so the wrist
comes from "wrist_at_frame", not from the sub-frame impact time.

Reading the table: "offset" is ball - wrist in torso lengths (mean +- 95% interval of the
mean), "SD" its spread between contacts, "r" the wrist-ball correlation. A small SD and a
mean that is the same for the user and the pros mean the wrist can stand in for the ball.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from tennis_contact.compare import OffsetStats, mean_difference, offset_stats

AXES = ("lateral", "height")


def load_pairs(metrics_path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per axis: (wrist, ball) arrays over the contacts that have a ball."""
    rows = [r for r in json.loads(metrics_path.read_text()) if r["ball"]]
    return {
        axis: (
            np.array([r["wrist_at_frame"][axis] for r in rows]),
            np.array([r["ball"][axis] for r in rows]),
        )
        for axis in AXES
    }


def concat(groups: list[dict[str, tuple[np.ndarray, np.ndarray]]]) -> dict:
    return {
        axis: tuple(np.concatenate([g[axis][k] for g in groups]) for k in (0, 1)) for axis in AXES
    }


def fmt(s: OffsetStats) -> str:
    return f"{s.mean:+6.2f} +-{s.ci95:4.2f}  SD {s.sd:4.2f}  r {s.r:5.2f}"


def print_row(name: str, pairs: dict) -> dict[str, OffsetStats]:
    stats = {axis: offset_stats(*pairs[axis]) for axis in AXES}
    n = stats["lateral"].n
    print(f"{name:<14} {n:4d} | {fmt(stats['lateral'])} | {fmt(stats['height'])}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=Path("output"))
    parser.add_argument("--pro", nargs="+", default=["pro_video1"], help="pro video names")
    args = parser.parse_args()

    per_video = {}
    for path in sorted(args.out_dir.glob("*/metrics.json")):
        pairs = load_pairs(path)
        if len(pairs["lateral"][0]) >= 2:
            per_video[path.parent.name] = pairs

    header = f"{'video':<14} {'n':>4} | {'lateral offset (ball - wrist)':<31} | height offset"
    print(header + "\n" + "-" * len(header))
    for name, pairs in per_video.items():
        print_row(name, pairs)

    user = [p for name, p in per_video.items() if name not in args.pro]
    pro = [p for name, p in per_video.items() if name in args.pro]
    if not (user and pro):
        print("\nNeed ball clicks on both user and pro videos for the group comparison.")
        return
    print("-" * len(header))
    user_stats = print_row("user (all)", concat(user))
    pro_stats = print_row("pro (all)", concat(pro))
    print()
    for axis in AXES:
        diff, half = mean_difference(user_stats[axis], pro_stats[axis])
        print(f"pro - user mean offset, {axis:<7}: {diff:+.2f} +-{half:.2f} torso lengths")


if __name__ == "__main__":
    main()
