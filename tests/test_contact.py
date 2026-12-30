import numpy as np
import pytest

from tennis_contact.contact import (
    ContactEstimate,
    detect_contacts,
    detect_swings,
    fill_gaps,
    gaussian_smooth,
    hit_time_from_audio,
    impact_time_near,
    match_to_labels,
    swing_windows,
    torso_length,
    wrist_velocity,
)
from tennis_contact.pose import KP, PoseTrack


def make_track(
    wrist_x: np.ndarray,
    fps: float = 120.0,
    torso_px: float = 200.0,
    wrist_y: np.ndarray | None = None,
) -> PoseTrack:
    """Static body with torso length ``torso_px``; only the right wrist moves."""
    n = len(wrist_x)
    kp = np.zeros((n, 17, 2))
    kp[:, [KP["left_shoulder"], KP["right_shoulder"]], 1] = 100.0
    kp[:, [KP["left_hip"], KP["right_hip"]], 1] = 100.0 + torso_px
    kp[:, KP["right_wrist"], 0] = wrist_x
    kp[:, KP["right_wrist"], 1] = 250.0 if wrist_y is None else wrist_y
    return PoseTrack(kp, np.ones((n, 17)), np.zeros((n, 4)), fps)


def test_torso_length_is_shoulder_to_hip_midpoint() -> None:
    assert torso_length(make_track(np.zeros(5), torso_px=180)) == 180


def test_fill_gaps_interpolates_over_time() -> None:
    values = np.array([[0.0], [np.nan], [4.0]])
    assert fill_gaps(values, np.array([0.0, 0.5, 1.0]))[1, 0] == 2.0


def test_smoothing_is_skipped_below_half_a_frame() -> None:
    values = np.random.default_rng(0).normal(size=(30, 2))
    times = np.arange(30) / 30
    assert gaussian_smooth(values, times, 0.01) is values
    assert gaussian_smooth(values, np.arange(30) / 240, 0.01).std() < values.std()


def test_wrist_velocity_is_in_torso_lengths_per_second() -> None:
    times = np.arange(240) / 120
    track = make_track(1000 - 400 * times, torso_px=200)  # 400 px/s to the left
    v = wrist_velocity(track, times)
    assert np.allclose(v[20:-20, 0], -2.0)
    assert np.allclose(v[:, 1], 0.0)


def swing_velocity(times: np.ndarray, centers: list[float], direction: float) -> np.ndarray:
    """Gaussian speed bumps (peak 10 torso/s) moving the wrist up (-1) or down (+1)."""
    vy = sum(10 * np.exp(-0.5 * ((times - c) / 0.05) ** 2) for c in centers)
    return np.stack([np.zeros_like(times), direction * vy], axis=1)


def test_detect_swings_ignores_faster_downward_motion() -> None:
    times = np.arange(0, 6, 1 / 120)
    swings = swing_velocity(times, [1.0, 3.0], -1.0)
    lowering = 2 * swing_velocity(times, [1.5, 3.5], 1.0)  # racket lowered, twice as fast
    peaks = detect_swings(swings + lowering, times)
    assert np.allclose(times[peaks], [1.0, 3.0])


def test_detect_swings_keeps_one_peak_per_gap() -> None:
    times = np.arange(0, 3, 1 / 120)
    v = swing_velocity(times, [1.0, 1.3], -1.0)  # second bump 0.3 s later: same swing
    assert len(detect_swings(v, times)) == 1


def crossing(times: np.ndarray, centers: list[float]) -> np.ndarray:
    """Wrist x that goes from right (150 px) to left (-100 px) of the body at each swing."""
    x = np.full_like(times, 150.0)
    for c in centers:
        near = np.abs(times - c) < 0.9
        x[near] = np.interp(times[near] - c, [0.0, 0.25, 0.5, 0.9], [150.0, -100.0, -100.0, 150.0])
    return x


def test_hit_time_from_audio_finds_loudest_click_in_window() -> None:
    sr = 1000
    transient = np.full(3000, 0.01)
    transient[1450] = 1.0  # hit, 50 ms before the swing peak at 1.5 s
    transient[1100] = 5.0  # louder sound outside the window (other court)
    t, ratio = hit_time_from_audio(transient, sr, 1.5)
    assert t == 1.45
    assert ratio > 50


def test_hit_is_found_when_the_wrist_peak_comes_early() -> None:
    sr = 1000
    transient = np.full(3000, 0.01)
    transient[1500 + 130] = 1.0  # peak up to 120 ms before the hit, plus the sound delay
    t, _ = hit_time_from_audio(transient, sr, 1.5)
    assert t == 1.63


def test_detect_contacts_drops_silent_swings_and_uses_wrist_without_audio() -> None:
    fps, sr = 120.0, 1000
    times = np.arange(0, 4, 1 / fps)
    # wrist moves up at up to 10 torso lengths (200 px) per second
    y = 500 + 200 * np.cumsum(swing_velocity(times, [1.0, 3.0], -1.0)[:, 1]) / fps
    track = make_track(crossing(times, [1.0, 3.0]), fps, wrist_y=y)
    transient = np.full(4000, 0.01)
    transient[960 + 13] = 1.0  # first swing hits at 0.96 s, heard 13 ms later
    with_audio = detect_contacts(track, times, transient, sr)
    assert [e.source for e in with_audio] == ["audio"]  # second swing: no hit sound
    assert abs(with_audio[0].time_s - 0.96) < 1 / fps
    assert with_audio[0].impact_s == pytest.approx(0.96)
    without_audio = detect_contacts(track, times, None, sr)
    assert [e.source for e in without_audio] == ["wrist", "wrist"]
    assert abs(without_audio[1].time_s - 3.0) < 2 / fps


def test_backhands_and_split_steps_are_not_forehands() -> None:
    fps, sr = 120.0, 1000
    times = np.arange(0, 7, 1 / fps)
    y = 500 + 200 * np.cumsum(swing_velocity(times, [1.0, 3.0, 5.0], -1.0)[:, 1]) / fps
    x = np.select([times < 2, times < 4], [-150.0, 20.0], crossing(times, [5.0]))
    transient = np.full(7000, 0.01)
    transient[[973, 2973, 4973]] = 1.0  # a loud hit each time
    found = detect_contacts(make_track(x, fps, wrist_y=y), times, transient, sr)
    assert [round(e.time_s, 1) for e in found] == [5.0]


def test_a_backswing_during_the_opponents_hit_is_not_a_contact() -> None:
    fps, sr = 120.0, 1000
    times = np.arange(0, 6, 1 / fps)
    y = 500 + 200 * np.cumsum(swing_velocity(times, [1.0, 4.0], -1.0)[:, 1]) / fps
    transient = np.full(6000, 0.01)
    transient[[973, 3973]] = 1.0
    x = crossing(times, [4.0])  # the first time the wrist goes up but stays on the right
    found = detect_contacts(make_track(x, fps, wrist_y=y), times, transient, sr)
    assert [round(e.time_s, 1) for e in found] == [4.0]


def test_a_faster_move_on_the_other_side_does_not_hide_a_forehand() -> None:
    fps, sr = 120.0, 1000
    times = np.arange(0, 4, 1 / fps)
    up = swing_velocity(times, [1.0], -1.0) + 1.5 * swing_velocity(times, [1.7], -1.0)
    y = 500 + 200 * np.cumsum(up[:, 1]) / fps
    x = np.interp(times, [1.05, 1.4], [150.0, -100.0])  # follow-through to the left side
    transient = np.full(4000, 0.01)
    transient[973] = 1.0
    found = detect_contacts(make_track(x, fps, wrist_y=y), times, transient, sr)
    assert [round(e.time_s, 2) for e in found] == [0.96]


def test_swings_of_a_person_not_clearly_in_view_are_dropped() -> None:
    fps, sr = 120.0, 1000
    times = np.arange(0, 7, 1 / fps)
    y = 500 + 200 * np.cumsum(swing_velocity(times, [1.0, 3.0, 5.0], -1.0)[:, 1]) / fps
    track = make_track(crossing(times, [1.0, 3.0, 5.0]), fps, wrist_y=y)
    transient = np.full(7000, 0.01)
    transient[[973, 2973, 4973]] = 1.0
    track.scores[(times > 0.9) & (times < 1.1)] = 0.2  # a guess, not a person
    far = (times > 4.5) & (times < 5.5)  # the opponent, five times smaller
    track.keypoints[far, :, 1] /= 5
    track.keypoints[far, :, 0] /= 5
    found = detect_contacts(track, times, transient, sr)
    assert [round(e.time_s, 1) for e in found] == [3.0]


def test_match_to_labels_reports_misses_and_extra_detections() -> None:
    times = np.arange(0, 10, 0.01)
    estimates = [
        ContactEstimate(102, 1.02, 105, "audio", 40.0),
        ContactEstimate(700, 7.00, 705, "audio", 40.0),  # nothing labeled there
    ]
    matches, extra = match_to_labels(estimates, [100, 400], times)
    assert [m.estimate is not None for m in matches] == [True, False]
    assert np.isclose(matches[0].error_s, 0.02)
    assert np.isnan(matches[1].error_s)
    assert [e.frame for e in extra] == [700]


def test_impact_time_near_label_uses_audio_or_returns_none() -> None:
    sr = 1000
    transient = np.full(3000, 0.01)
    transient[1020] = 1.0  # heard at 1.020 s -> impact at 1.007 s
    assert impact_time_near(transient, sr, 1.0) == pytest.approx(1.007)
    assert impact_time_near(transient, sr, 2.0) is None  # silence near that label


def test_swing_windows_reach_back_to_a_hit_before_a_late_wrist_peak() -> None:
    fps, sr = 30.0, 1000
    times = np.arange(0, 6, 1 / fps)
    y = 500 + 200 * np.cumsum(swing_velocity(times, [2.0, 4.0], -1.0)[:, 1]) / fps
    track = make_track(crossing(times, [2.0, 4.0]), fps, wrist_y=y)
    transient = np.full(6000, 0.01)
    transient[1700] = 1.0  # 0.3 s before the first peak; no hit near the second one
    assert detect_contacts(track, times, transient, sr) == []
    mask = swing_windows(track, times, transient, sr)
    assert times[mask].min() == pytest.approx(1.3, abs=0.07)
    assert times[mask].max() == pytest.approx(2.5, abs=0.07)
    without_audio = swing_windows(track, times, None, sr)
    assert without_audio[times == 4.0].all()


def test_only_precise_frames_of_a_two_stage_track_can_be_a_swing() -> None:
    fps, sr = 120.0, 1000
    times = np.arange(0, 4, 1 / fps)
    y = 500 + 200 * np.cumsum(swing_velocity(times, [1.0, 3.0], -1.0)[:, 1]) / fps
    track = make_track(crossing(times, [1.0, 3.0]), fps, wrist_y=y)
    track.precise = times > 2
    transient = np.full(4000, 0.01)
    transient[[973, 2973]] = 1.0
    assert [round(e.time_s, 1) for e in detect_contacts(track, times, transient, sr)] == [3.0]
