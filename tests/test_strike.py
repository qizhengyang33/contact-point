import numpy as np
import pytest

from tennis_contact.ball import BALL, RACKET, Detection
from tennis_contact.strike import (
    LAGS_S,
    Look,
    corrected_times,
    profiles,
    sound_is_late,
    sound_lag,
    strike_score,
    strike_time,
)

HIP = np.array([0.0, 0.0])
WRIST = np.array([100.0, 0.0])  # torso 100 px: the wrist is one torso length right of the hips
TORSO = 100.0
OFFSETS = np.arange(-17, 4) / 60


def seen(class_id: int, x: float, y: float = 0.0, score: float = 0.9) -> Detection:
    return Detection(x, y, 10, 10, score, class_id)


def shot(time_s: float, late_s: float, strength: float = 1.0) -> Look:
    """The ball is on the racket ``late_s`` before the sound."""
    return Look(time_s, OFFSETS, strength * np.exp(-(((OFFSETS + late_s) / 0.015) ** 2)))


def test_ball_on_the_racket_scores_high_and_apart_low() -> None:
    racket = seen(RACKET, 180)
    assert strike_score([racket, seen(BALL, 185)], WRIST, HIP, TORSO) > 0.9
    assert strike_score([racket, seen(BALL, 180, -90)], WRIST, HIP, TORSO) < 0.01
    assert strike_score([racket], WRIST, HIP, TORSO) == 0


def test_no_strike_with_the_arm_at_the_body_or_the_ball_on_the_left() -> None:
    hit = [seen(RACKET, 180), seen(BALL, 185)]
    assert strike_score(hit, WRIST, np.array([80.0, 0.0]), TORSO) == 0
    assert strike_score([seen(RACKET, 20), seen(BALL, 20)], WRIST, HIP, TORSO) == 0


def test_delay_shared_by_the_shots_is_removed() -> None:
    looks = [shot(t, 0.14) for t in (1.0, 4.0, 7.0, 10.0)]
    assert corrected_times(looks) == pytest.approx([x.time_s - 0.14 for x in looks], abs=0.01)


def test_each_scene_has_its_own_delay() -> None:
    looks = [shot(t, 0.14) for t in range(0, 15, 3)] + [shot(t, 0.07) for t in range(100, 115, 3)]
    late = np.array([x.time_s for x in looks]) - corrected_times(looks)
    assert late == pytest.approx([0.14] * 5 + [0.07] * 5, abs=0.012)


def test_sound_in_step_or_nothing_to_see_changes_nothing() -> None:
    for looks in ([shot(1, 0.0), shot(4, 0.01)], [shot(1, 0.14, 0.02), shot(4, 0.14, 0.02)]):
        assert sound_lag(profiles(looks).mean(0), 1.3) == 0
        assert corrected_times(looks) == [1, 4]


def test_video_is_late_only_if_the_picture_leaves_no_doubt() -> None:
    late = [shot(t, 0.14) for t in range(4)]
    assert sound_is_late(late, 8)
    assert not sound_is_late(late[:2], 8)  # too few shots
    assert not sound_is_late([*late, shot(5, 0.0)], 8)  # one of five fits the sound


def test_profile_has_one_column_per_delay() -> None:
    assert profiles([shot(1, 0.1)]).shape == (1, len(LAGS_S))


def test_without_sound_the_picture_decides_if_it_shows_the_ball() -> None:
    assert strike_time(shot(5, 0.05)) == pytest.approx(4.95, abs=0.01)
    assert strike_time(shot(5, 0.05, 0.01)) == 5
    assert strike_time(Look(5, np.array([]), np.array([]))) == 5
