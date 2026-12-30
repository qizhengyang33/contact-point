"""Pro reference distribution of the contact point (M4, D4, D15).

Inputs per pro video: the measured contacts (``metrics.json`` from scripts/analyze.py) and a
clip table that says, for each stretch of frames, who plays, how the camera is placed and
whether the stretch is used for the reference:

    data/annotations/pro_clips.csv
    video,start_frame,end_frame,player,camera,use,note
    pro_video1.mp4,700,3500,Djokovic,rear,1,
    pro_video1.mp4,24000,25463,Zverev,rear_high,0,D15: elevated camera

A downloaded single-player video needs one row covering all its frames.

Compilations repeat shots (an intro montage reuses clips from later sections), which would
count one forehand two or three times. Repeats are found by comparing small grey thumbnails
of the contact frames, allowing a few frames of offset because the same shot may be labeled
one frame apart. The earliest occurrence is kept.
"""

import csv
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CLIP_FIELDS = ["video", "start_frame", "end_frame", "player", "camera", "use", "note"]
PERCENTILES = (10, 25, 50, 75, 90)
AXES = ("lateral", "height")
MIN_SHOTS_PER_PLAYER = 3  # with 1/n weights (D16), one shot would speak for a whole player
# Mean absolute grey-level difference (0-255) between 160x90 thumbnails. Measured on five pro
# videos: <= 2.23 for the same shot (22 pairs), >= 2.45 for different shots (the closest:
# consecutive rallies of one player from a fixed camera, where only the player moves).
# The margin is small, so check the repeats listed in reference.csv by eye.
DUPLICATE_MAX_DIFF = 2.35
DUPLICATE_MAX_SHIFT = 3  # frames


@dataclass(frozen=True)
class ProClip:
    """A stretch of frames [start_frame, end_frame) of one pro video."""

    video: str
    start_frame: int
    end_frame: int
    player: str
    camera: str  # "rear" (behind the baseline, ~1-2 m high) or "rear_high" (from a stand)
    use: bool
    note: str = ""


def load_clips(csv_path: Path) -> list[ProClip]:
    with csv_path.open(newline="") as f:
        return [
            ProClip(
                row["video"],
                int(row["start_frame"]),
                int(row["end_frame"]),
                row["player"],
                row["camera"],
                row["use"].strip() == "1",
                row.get("note", "") or "",
            )
            for row in csv.DictReader(f)
        ]


def clip_for(clips: Sequence[ProClip], video: str, frame: int) -> ProClip | None:
    """The clip containing ``frame`` of ``video``, or None if no clip covers it."""
    for clip in clips:
        if clip.video == video and clip.start_frame <= frame < clip.end_frame:
            return clip
    return None


def find_duplicates(
    frames: Sequence[int],
    thumbnail: Callable[[int], np.ndarray],
    max_diff: float = DUPLICATE_MAX_DIFF,
    max_shift: int = DUPLICATE_MAX_SHIFT,
) -> dict[int, int]:
    """Map each repeated contact frame to the earliest frame showing the same shot.

    ``thumbnail(i)`` returns a small grey image of frame ``i``. Two contacts ``a < b`` are the
    same shot if the thumbnail of ``a`` matches that of ``b + k`` for some ``|k| <=
    max_shift`` (mean absolute difference <= ``max_diff``). Frames not in the result are
    unique (or the first of their group).
    """
    ordered = sorted(frames)
    duplicate_of: dict[int, int] = {}
    for j, b in enumerate(ordered):
        shifted = [thumbnail(b + k) for k in range(-max_shift, max_shift + 1)]
        for a in ordered[:j]:
            if a in duplicate_of:
                continue  # compare with the first of each group only
            ta = thumbnail(a)
            if min(float(np.abs(ta - s).mean()) for s in shifted) <= max_diff:
                duplicate_of[b] = a
                break
    return duplicate_of


def player_weights(players: Sequence[str]) -> np.ndarray:
    """Weight 1/n for each shot of a player with n shots, so every player counts the same.

    Without it, a player with many shots in the footage would pull the reference toward
    their own style (D15).
    """
    n_of = Counter(players)
    return np.array([1.0 / n_of[p] for p in players])


def weighted_percentile(values: Sequence[float], q: float, weights: Sequence[float]) -> float:
    """The ``q``-th percentile (0-100) of ``values`` with ``weights``.

    Each sorted value sits at the middle of its share of the total weight; the percentile
    is interpolated linearly between those positions (clamped at the ends).
    """
    v = np.asarray(values, float)
    w = np.asarray(weights, float)
    order = np.argsort(v)
    v, w = v[order], w[order]
    positions = (np.cumsum(w) - 0.5 * w) / w.sum()
    return float(np.interp(q / 100.0, positions, v))


def percentile_summary(
    values: Sequence[float], weights: Sequence[float] | None = None
) -> dict[str, float]:
    """n and the PERCENTILES of ``values`` (keys "n", "p10", "p25", ...); equal weights
    when ``weights`` is None."""
    w = np.ones(len(values)) if weights is None else weights
    summary: dict[str, float] = {"n": len(values)}
    for q in PERCENTILES:
        summary[f"p{q}"] = round(weighted_percentile(values, q, w), 3)
    return summary


def percentile_rank(
    value: float, reference: Sequence[float], weights: Sequence[float] | None = None
) -> float:
    """Percentage of the ``reference`` weight below ``value`` (ties count half), 0-100."""
    ref = np.asarray(reference, float)
    w = np.ones(len(ref)) if weights is None else np.asarray(weights, float)
    below = w[ref < value].sum() + 0.5 * w[ref == value].sum()
    return float(100.0 * below / w.sum())


def player_bootstrap_interval(
    groups: Sequence[Sequence[float]], q: float, n_boot: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """90% interval of the ``q``-th percentile, resampling players, then shots per player.

    Shots of one player are alike, so they are not independent samples: resampling players
    shows how much the percentile depends on which players happen to be in the reference.
    Each resampled player counts the same (weight 1/n per shot), as in the reference itself.
    """
    rng = np.random.default_rng(seed)
    arrays = [np.asarray(g, float) for g in groups]
    estimates = []
    for _ in range(n_boot):
        picked = [arrays[i] for i in rng.integers(0, len(arrays), len(arrays))]
        values = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in picked])
        weights = np.concatenate([np.full(len(g), 1.0 / len(g)) for g in picked])
        estimates.append(weighted_percentile(values, q, weights))
    lo, hi = np.percentile(estimates, [5, 95])
    return round(float(lo), 3), round(float(hi), 3)


def load_used_reference(csv_path: Path) -> tuple[dict[str, np.ndarray], list[str]]:
    """Ball lateral/height of the used contacts in ``reference.csv`` and their players."""
    with csv_path.open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "used"]
    values = {axis: np.array([float(r[f"ball_{axis}"]) for r in rows]) for axis in AXES}
    return values, [r["player"] for r in rows]


def drop_sparse_players(rows: list[dict], min_shots: int = MIN_SHOTS_PER_PLAYER) -> None:
    """Mark used rows of players with fewer than ``min_shots`` used shots as excluded."""
    counts = Counter(r["player"] for r in rows if r["status"] == "used")
    for r in rows:
        if r["status"] == "used" and counts[r["player"]] < min_shots:
            r["status"] = "excluded"
            r["reason"] = f"fewer than {min_shots} shots of this player (D16)"
