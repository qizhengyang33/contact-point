from pathlib import Path

import cv2
import numpy as np
import pytest

from tennis_contact.metrics import BodyFrame
from tennis_contact.pose import KP
from tennis_contact.session import (
    CLIP_S,
    Session,
    Shot,
    clip_span,
    example_from,
    pose_stride,
    upsample_keypoints,
    view_box,
    window_around,
    with_ball,
)


def make_session() -> Session:
    times = np.arange(20) / 30
    keypoints = np.zeros((20, 17, 2))
    keypoints[:, [KP["left_hip"], KP["right_hip"]]] = (100.0, 200.0)
    keypoints[:, [KP["left_shoulder"], KP["right_shoulder"]]] = (100.0, 150.0)  # torso 50 px
    images = [cv2.imencode(".jpg", np.full((300, 400, 3), 40 * k, np.uint8))[1] for k in range(5)]
    return Session(
        times,
        keypoints,
        400,
        [Shot(10, 8, images, found=[None, None, (5.0, 6.0), (7.0, 8.0), None])],
    )


def test_pose_stride_keeps_at_least_about_30_fps() -> None:
    assert [pose_stride(f) for f in (24, 29.97, 59.94, 120, 203)] == [1, 1, 2, 4, 7]


def test_window_is_limited_in_frames_and_by_the_video() -> None:
    assert window_around(50, np.arange(100) / 30) == (47, 7)  # 0.1 s = 3 frames each side
    assert window_around(50, np.arange(100) / 240) == (42, 17)  # at most 8 each side
    assert window_around(1, np.arange(100) / 30) == (0, 5)
    assert window_around(50, np.arange(100) / 240, widen=3) == (26, 49)  # no audio
    assert window_around(99, np.arange(100) / 30) == (96, 4)


def test_upsample_keypoints_interpolates_between_pose_frames() -> None:
    known = np.array([0.0, 1.0])
    keypoints = np.stack([np.zeros((17, 2)), np.full((17, 2), 10.0)])
    full = upsample_keypoints(keypoints, known, np.array([0.0, 0.25, 1.0]))
    assert full.shape == (3, 17, 2)
    assert full[:, 0, 0] == pytest.approx([0.0, 2.5, 10.0])


def test_ball_starts_at_the_detected_one() -> None:
    assert make_session().shots[0].ball == (5.0, 6.0)


def test_stepping_moves_the_image_and_the_ball_and_stops_at_the_ends() -> None:
    shot = make_session().shots[0]
    shot.move_ball(1.0, 2.0)
    shot.counted = True
    shot.step(1)
    assert (shot.frame, shot.ball, shot.counted) == (11, (7.0, 8.0), None)
    assert shot.image[0, 0, 0] == pytest.approx(120, abs=2)
    shot.step(10)
    assert (shot.frame, shot.ball) == (12, None)
    shot.move_ball(1.0, 2.0)
    shot.step(1)  # already at the last frame: nothing changes, the click is kept
    assert (shot.frame, shot.ball) == (12, (1.0, 2.0))


def test_moving_the_ball_needs_a_new_confirmation() -> None:
    shot = make_session().shots[0]
    shot.counted = True
    shot.move_ball(1.0, 2.0)
    assert (shot.ball, shot.counted) == ((1.0, 2.0), None)


def test_points_are_in_torso_lengths_and_only_of_confirmed_shots() -> None:
    session = make_session()
    session.shots[0].move_ball(200.0, 175.0)
    assert session.points() == []
    session.shots[0].counted = False
    assert session.points() == []
    session.shots[0].counted = True
    ((shot, point),) = session.points()
    assert shot is session.shots[0]
    assert (point.lateral, point.height) == pytest.approx((2.0, 0.5))


def test_far_to_the_side_only_the_height_is_measured() -> None:
    session = make_session()  # hips at 100 of 400 px: the left end of the range
    session.shots[0].counted = True
    assert not session.at_an_angle(session.shots[0])
    for hip_x, angled in ((99, True), (220, False), (221, True)):
        session.keypoints[:, :, 0] = hip_x
        assert session.at_an_angle(session.shots[0]) is angled
        ((_, point),) = session.points()
        assert np.isnan(point.lateral) == angled and not np.isnan(point.height)


def test_view_box_is_clipped_to_the_image() -> None:
    body = BodyFrame(np.array([100.0, 200.0]), np.array([100.0, 150.0]), 50.0)
    assert view_box(body, 250, 260) == (20, 100, 250, 260)


def test_example_keeps_the_first_confirmed_forehands_with_few_pictures(tmp_path: Path) -> None:
    session = make_session()
    session.shots.append(Shot(15, 13, session.shots[0].images, found=[None] * 5))  # no ball
    example_from(session, 8).save(tmp_path / "example.pkl")
    example = Session.load(tmp_path / "example.pkl")
    (shot,) = example.shots
    assert (shot.first, shot.frame, len(shot.images)) == (8, 10, 5)
    assert shot.image.shape == (300, 400, 3)
    ((_, point),) = example.points()
    session.shots[0].counted = True
    assert point == session.points()[0][1]


def test_clip_is_two_minutes_long_wherever_it_starts() -> None:
    times = 0.5 + np.arange(200 * 30) / 30  # 200 s at 30 fps, the first timestamp is not 0
    assert clip_span(times, 0) == (0, CLIP_S * 30)
    assert clip_span(times, 52) == (52 * 30, (52 + CLIP_S) * 30)
    first, stop = clip_span(times, 190)  # too late: moved forward to keep the full length
    assert stop >= len(times) - 1 and stop - first == pytest.approx(CLIP_S * 30, abs=1)
    assert clip_span(times[:300], 0) == (0, 300)  # a short video is used completely
    assert clip_span(times[:300], 5) == (0, 300)


def test_swings_without_a_ball_are_left_out_unless_the_ball_is_hard_to_see() -> None:
    hit = Shot(0, 0, [], [None, (5.0, 5.0), None])
    swing = Shot(9, 9, [], [None, None, None])
    assert with_ball([hit, swing, hit], [1, 0, 1]) == [hit, hit]
    assert with_ball([hit, swing, swing], [1, 0, 0]) == [hit, swing, swing]
    assert with_ball([], []) == []


def test_a_ball_seen_twice_beside_the_wrist_keeps_the_hit_once_may_be_a_mistake() -> None:
    hit = Shot(0, 0, [], [None, (5.0, 5.0), None])
    flying_past, mistake = Shot(9, 9, [], [None] * 3), Shot(20, 20, [], [None] * 3)
    assert with_ball([hit, flying_past, mistake], [1, 2, 1]) == [hit, flying_past]
