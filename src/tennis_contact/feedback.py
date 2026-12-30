"""Compare the user's contact point with the pro reference and phrase one sentence (M5, D5).

The verdict per axis comes from the user's pro percentile (players weighted equally, D16).
The sentence is built from templates; it never states more than the numbers support: a
"low"/"high" verdict is only stated firmly when the user's value lies beyond the whole
90% interval of the pro p10/p90 (M4 showed those edges are uncertain). Only a firm verdict comes
with a tip: many good players differ a little, and the rear view shows only part of the contact.
"""

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from tennis_contact.metrics import ContactPoint
from tennis_contact.reference import (
    AXES,
    load_used_reference,
    percentile_rank,
    percentile_summary,
    player_bootstrap_interval,
    player_weights,
)

# Upper limits (exclusive) of the percentile bands.
BANDS = ((10.0, "low"), (25.0, "slightly_low"), (75.0, "typical"), (90.0, "slightly_high"))
LAST_BAND = "high"

# Height in torso lengths above the hip joint, mapped to words (0 = hip joint, 1 = shoulder).
HEIGHT_LEVELS = (
    (-0.2, "thigh height"),
    (0.2, "hip height"),
    (0.45, "waist height"),
    (0.8, "chest height"),
)
TOP_LEVEL = "shoulder height"
WAIST_TOP = 0.45  # a contact above this counts as "above the waist"

MIN_PLAYER_SHOTS = 20  # used shots a pro needs to be offered for a one-to-one comparison
MIN_SHOTS = 8  # fewer user forehands than this: say the result is preliminary


@dataclass(frozen=True)
class AxisResult:
    axis: str  # "lateral" or "height"
    value: float  # user's median, torso lengths
    rank: float  # pro percentile of ``value``, 0-100
    band: str  # see BANDS
    confident: bool  # low/high only: beyond the whole 90% interval of the pro p10/p90


def band_of(rank: float) -> str:
    """Percentile band name of a pro percentile rank (0-100)."""
    for limit, name in BANDS:
        if rank < limit:
            return name
    return LAST_BAND


def axis_result(
    axis: str, value: float, rank: float, edge_intervals: dict[str, tuple[float, float]]
) -> AxisResult:
    """Verdict for one axis. ``edge_intervals`` holds the 90% intervals of "p10" and "p90"."""
    band = band_of(rank)
    confident = (band == "high" and value > edge_intervals["p90"][1]) or (
        band == "low" and value < edge_intervals["p10"][0]
    )
    return AxisResult(axis, value, rank, band, confident)


def height_level(height: float) -> str:
    """Body landmark nearest to a contact height (torso lengths above the hip joint)."""
    for limit, name in HEIGHT_LEVELS:
        if height < limit:
            return name
    return TOP_LEVEL


def _degree(result: AxisResult) -> str:
    if result.band.startswith("slightly"):
        return "a little "
    return "" if result.confident else "probably "


def feedback_sentence(
    height: AxisResult,
    lateral: AxisResult | None,
    pro_height_median: float,
    player: str | None = None,
    subject: str | None = None,
) -> str:
    """One sentence about the axis furthest from the pro middle (both typical: say so).

    There is a tip only when the difference from the whole reference is clear (``confident``). A
    smaller one is called what it is, and being different from one pro is no mistake.

    ``lateral`` is None when no forehand allowed measuring it.

    ``player`` is the pro compared with; None means the whole reference. ``subject`` is the name of
    the person filmed; None means the user, who is addressed as "you". Others get no tip.
    """
    you_meet = f"{subject} meets" if subject else "You meet"
    your = f"{subject}'s" if subject else "Your"
    body = "the body" if subject else "your body"
    others = player or "most pros"
    whose = f"{player}'s" if player else "the pro"
    who_meet = "who usually meets" if player else "who meet"
    measured = [r for r in (height, lateral) if r is not None]
    worst = max(measured, key=lambda r: (r.confident, abs(r.rank - 50)))
    if worst.band == "typical" and lateral is None:
        return (
            f"{your} contact height ({height_level(height.value)}) is within the middle half of "
            f"{whose} range."
        )
    if worst.band == "typical":
        return (
            f"{your} contact point is within the middle half of "
            f"{whose} range, both in height "
            f"({height_level(height.value)}) and in distance from {body}."
        )
    degree = _degree(worst)
    if worst is height:
        high = worst.band.endswith("high")
        verdict = (
            f"{you_meet} the ball at about {height_level(height.value)}, "
            f"{degree}{'higher' if high else 'lower'} than {others}, {who_meet} it around "
            f"{height_level(pro_height_median)}"
        )
        tip = (
            "try letting the ball drop a little more before you hit"
            if high
            else "try to take the ball a little earlier, before it drops"
        )
    elif worst.band.endswith("low"):
        verdict = f"{you_meet} the ball {degree}closer to {body} than {others}"
        tip = "give yourself more room by stopping a little farther from the ball"
    else:
        verdict = f"{you_meet} the ball {degree}farther from {body} than {others}"
        tip = "move a little closer to the ball so you are not reaching for it"
    if worst.band.startswith("slightly"):
        range_of = f"{player}'s" if player else "their"
        return f"{verdict}, which is still within {range_of} usual range."
    if worst.confident and not player and not subject:
        return f"{verdict}; {tip}."
    return f"{verdict}."


def pro_zone_px(
    hip: tuple[float, float], torso: float, summary: dict, low: int, high: int
) -> tuple[int, int, int, int]:
    """Pixel box (x0, y0, x1, y1) where pros' p``low``-p``high`` contacts would lie for a
    player with this hip midpoint and torso length (image y points down)."""
    lat, hgt = summary["lateral"], summary["height"]
    x0 = hip[0] + lat[f"p{low}"] * torso
    x1 = hip[0] + lat[f"p{high}"] * torso
    y0 = hip[1] - hgt[f"p{high}"] * torso
    y1 = hip[1] - hgt[f"p{low}"] * torso
    return round(x0), round(y0), round(x1), round(y1)


@dataclass(frozen=True)
class Reference:
    """The pro reference written by build_reference.py."""

    summary: dict  # percentiles and their 90% intervals, per axis
    values: dict[str, np.ndarray]  # ball lateral/height of every used contact
    players: list[str]  # player of each contact
    player: str | None = None  # set when the reference is a single pro

    @classmethod
    def load(cls, ref_dir: Path) -> "Reference":
        summary = json.loads((ref_dir / "reference_summary.json").read_text())
        values, players = load_used_reference(ref_dir / "reference.csv")
        return cls(summary, values, players)

    def choices(self) -> list[str]:
        """Pros with enough shots for a one-to-one comparison, most shots first."""
        counts = Counter(self.players).most_common()
        return [player for player, n in counts if n >= MIN_PLAYER_SHOTS]

    def of_player(self, player: str) -> "Reference":
        """The reference made of this pro's shots only."""
        mine = np.array([p == player for p in self.players])
        if not mine.any():
            raise ValueError(f"no contacts of {player}")
        values = {axis: v[mine] for axis, v in self.values.items()}
        summary = {}
        for axis, v in values.items():
            summary[axis] = percentile_summary(v)
            summary[axis]["interval90"] = {
                f"p{q}": player_bootstrap_interval([v], q) for q in (10, 50, 90)
            }
        return Reference(summary, values, [player] * int(mine.sum()), player)

    def share_above_waist(self) -> float:
        """Percentage of the pro contacts above the waist (players weighted the same)."""
        return 100 - percentile_rank(WAIST_TOP, self.values["height"], player_weights(self.players))


@dataclass(frozen=True)
class Assessment:
    results: dict[str, AxisResult]  # without "lateral" if no forehand allowed measuring it
    sentence: str
    typical: int  # index of the forehand closest to the user's medians
    count: int  # number of forehands
    above_waist: int = 0  # how many of them were met above the waist
    lateral_count: int | None = None  # forehands with a lateral distance; None: all of them

    @property
    def has_tip(self) -> bool:
        """Is anything clearly different from the pros, so that advice is justified?"""
        return any(result.confident for result in self.results.values())

    @property
    def preliminary(self) -> bool:
        return self.count < MIN_SHOTS


def assess(
    points: Sequence[ContactPoint], reference: Reference, subject: str | None = None
) -> Assessment:
    """Compare the median of the user's ball contact points with the pro reference (D17).

    ``subject`` names the person filmed when it is not the user (the example of the page).

    Points whose lateral distance is NaN (camera angle) count for the height only.
    """
    if not points:
        raise ValueError("no contact points to assess")
    weights = player_weights(reference.players)
    results = {}
    for axis in AXES:
        user = np.array([getattr(p, axis) for p in points])
        user = user[~np.isnan(user)]
        if not len(user):
            continue
        value = float(np.median(user))
        rank = percentile_rank(value, reference.values[axis], weights)
        result = axis_result(axis, value, rank, reference.summary[axis]["interval90"])
        if len(user) < MIN_SHOTS:  # too few forehands for a firm verdict
            result = replace(result, confident=False)
        results[axis] = result
    sentence = feedback_sentence(
        results["height"],
        results.get("lateral"),
        reference.summary["height"]["p50"],
        reference.player,
        subject,
    )
    distances = np.array([p.height - results["height"].value for p in points])
    if "lateral" in results:  # then the example is a forehand that has both
        distances = np.hypot(distances, [p.lateral - results["lateral"].value for p in points])
    typical = int(np.nanargmin(np.abs(distances)))
    above_waist = sum(p.height > WAIST_TOP for p in points)
    lateral_count = sum(not np.isnan(p.lateral) for p in points)
    return Assessment(results, sentence, typical, len(points), above_waist, lateral_count)
