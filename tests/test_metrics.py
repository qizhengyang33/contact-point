import numpy as np
import pytest

from tennis_contact.metrics import (
    BodyFrame,
    body_frame,
    contact_point,
    interpolate_at,
    smoothed_keypoints,
    wrist_contact_point,
    wrist_contact_point_at,
    wrist_sensitivity,
)
from tennis_contact.pose import KP, PoseTrack

HIP = (500.0, 600.0)
TORSO = 200.0


def standing_keypoints(n: int) -> np.ndarray:
    """Hips centered on HIP, shoulders TORSO pixels above them."""
    kp = np.zeros((n, 17, 2))
    kp[:, KP["left_hip"]] = (HIP[0] - 40, HIP[1])
    kp[:, KP["right_hip"]] = (HIP[0] + 40, HIP[1])
    kp[:, KP["left_shoulder"]] = (HIP[0] - 60, HIP[1] - TORSO)
    kp[:, KP["right_shoulder"]] = (HIP[0] + 60, HIP[1] - TORSO)
    return kp


def test_contact_point_is_offset_from_hip_in_torso_lengths() -> None:
    body = BodyFrame(hip=np.array(HIP), shoulder=np.array([500.0, 400.0]), torso=TORSO)
    p = contact_point(np.array([800.0, 400.0]), body)  # 1.5 torso right, at shoulder height
    assert p.lateral == pytest.approx(1.5)
    assert p.height == pytest.approx(1.0)
    below_hip = contact_point(np.array([400.0, 700.0]), body)
    assert (below_hip.lateral, below_hip.height) == pytest.approx((-0.5, -0.5))


def test_metrics_do_not_depend_on_image_scale() -> None:
    times = np.arange(10) / 30
    kp = standing_keypoints(10)
    kp[:, KP["right_wrist"]] = (800.0, 400.0)
    small = kp * 0.5
    a = wrist_contact_point(kp, times, 5)
    b = wrist_contact_point(small, times, 5)
    assert (a.lateral, a.height) == pytest.approx((b.lateral, b.height))


def test_torso_length_is_median_around_contact() -> None:
    times = np.arange(30) / 30
    kp = standing_keypoints(30)
    kp[15, [KP["left_shoulder"], KP["right_shoulder"]], 1] += 100  # one leaning frame
    assert body_frame(kp, times, 15).torso == pytest.approx(TORSO)


def test_wrist_is_not_smoothed_at_30_fps_but_body_is() -> None:
    times = np.arange(30) / 30
    kp = standing_keypoints(30)
    kp[:, KP["right_wrist"], 0] = np.arange(30) * 60.0 + np.where(np.arange(30) % 2, 5, -5)
    kp[:, KP["left_hip"], 0] += np.where(np.arange(30) % 2, 5, -5)  # jitter
    track = PoseTrack(kp, np.ones((30, 17)), np.zeros((30, 4)), 30.0)
    smooth = smoothed_keypoints(track, times)
    assert np.array_equal(smooth[:, KP["right_wrist"]], kp[:, KP["right_wrist"]])
    assert np.abs(np.diff(smooth[5:-5, KP["left_hip"], 0])).max() < 5


def test_sensitivity_grows_with_frame_offset_for_a_moving_wrist() -> None:
    times = np.arange(20) / 30
    kp = standing_keypoints(20)
    kp[:, KP["right_wrist"]] = np.stack([600 + 20.0 * np.arange(20), np.full(20, 500.0)], 1)
    shifts = wrist_sensitivity(kp, times, 10)
    assert shifts[1] == pytest.approx(0.1)  # 20 px / 200 px torso
    assert shifts[-2] == pytest.approx(0.2)


def test_interpolate_at_is_linear_between_frames_and_clamped() -> None:
    times = np.array([0.0, 0.1, 0.2])
    values = np.array([[0.0], [10.0], [30.0]])
    assert interpolate_at(values, times, 0.15)[0] == pytest.approx(20.0)
    assert interpolate_at(values, times, 0.1)[0] == pytest.approx(10.0)
    assert interpolate_at(values, times, 5.0)[0] == pytest.approx(30.0)


def test_wrist_point_between_frames_lies_between_frame_values() -> None:
    times = np.arange(20) / 30
    kp = standing_keypoints(20)
    kp[:, KP["right_wrist"]] = np.stack([600 + 60.0 * np.arange(20), np.full(20, 500.0)], 1)
    at_frame = wrist_contact_point(kp, times, 10)
    assert wrist_contact_point_at(kp, times, times[10]).lateral == pytest.approx(at_frame.lateral)
    half = wrist_contact_point_at(kp, times, (times[10] + times[11]) / 2)
    assert half.lateral == pytest.approx(at_frame.lateral + 0.15)  # half of 60 px / 200 px
