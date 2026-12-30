import numpy as np
import pytest

from tennis_contact.compare import OffsetStats, mean_difference, offset_stats


def test_constant_offset_has_zero_spread_and_perfect_correlation() -> None:
    wrist = np.array([0.8, 1.0, 1.1, 0.9])
    stats = offset_stats(wrist, wrist + 0.5)
    assert stats.n == 4
    assert stats.mean == pytest.approx(0.5)
    assert stats.sd == pytest.approx(0.0, abs=1e-12)
    assert stats.r == pytest.approx(1.0)


def test_offset_mean_sd_and_interval() -> None:
    stats = offset_stats(np.zeros(4), np.array([1.0, 2.0, 3.0, 4.0]))
    assert stats.mean == pytest.approx(2.5)
    assert stats.sd == pytest.approx(np.sqrt(5 / 3))  # sample SD
    assert stats.ci95 == pytest.approx(1.96 * np.sqrt(5 / 3) / 2)
    assert np.isnan(stats.r)  # the wrist does not vary: correlation undefined


def test_mean_difference_is_b_minus_a_with_welch_interval() -> None:
    a = OffsetStats(n=16, mean=0.9, sd=0.08, r=0.9)
    b = OffsetStats(n=25, mean=1.2, sd=0.2, r=0.8)
    diff, half = mean_difference(a, b)
    assert diff == pytest.approx(0.3)
    assert half == pytest.approx(1.96 * np.sqrt(0.08**2 / 16 + 0.2**2 / 25))
