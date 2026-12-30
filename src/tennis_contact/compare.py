"""How well the wrist stands in for the ball, and whether that holds across players (D6).

For each contact with a clicked ball, the offset ``ball - wrist`` is taken on each axis
(lateral, height), both measured at the same frame and in torso lengths. If the wrist is a
good proxy, the offset is nearly constant: its spread (SD) is small and ball and wrist are
strongly correlated. If the mean offset differs between two groups (the user and the pros),
comparing wrists would carry that difference as a bias, and the ball is needed.
"""

from dataclasses import dataclass

import numpy as np

Z_95 = 1.96


@dataclass(frozen=True)
class OffsetStats:
    """Ball-minus-wrist offset on one axis over ``n`` contacts."""

    n: int
    mean: float
    sd: float
    r: float  # Pearson correlation between wrist and ball (NaN if undefined)

    @property
    def ci95(self) -> float:
        """Half-width of the 95% confidence interval of the mean (normal approximation)."""
        return Z_95 * self.sd / np.sqrt(self.n) if self.n > 1 else float("nan")


def offset_stats(wrist: np.ndarray, ball: np.ndarray) -> OffsetStats:
    """Statistics of ``ball - wrist`` for paired 1-D arrays."""
    wrist, ball = np.asarray(wrist, float), np.asarray(ball, float)
    offset = ball - wrist
    n = len(offset)
    sd = float(np.std(offset, ddof=1)) if n > 1 else float("nan")
    defined = n > 2 and np.std(wrist) > 0 and np.std(ball) > 0
    r = float(np.corrcoef(wrist, ball)[0, 1]) if defined else float("nan")
    return OffsetStats(n=n, mean=float(np.mean(offset)), sd=sd, r=r)


def mean_difference(a: OffsetStats, b: OffsetStats) -> tuple[float, float]:
    """Difference of mean offsets ``b - a`` and the half-width of its 95% interval
    (Welch-style: the two groups may have different spreads)."""
    diff = b.mean - a.mean
    half = Z_95 * float(np.sqrt(a.sd**2 / a.n + b.sd**2 / b.n))
    return diff, half
