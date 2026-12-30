import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from tennis_contact.annotations import ContactLabel, load_ball_points, load_labels
from tennis_contact.labeling import (
    AUDIO_STRIP_H,
    INFO_H,
    TIMELINE_H,
    LabelingSession,
    _on_mouse,
    handle_key,
    next_contact,
    next_peak,
    render,
)


@pytest.fixture
def session(tmp_path: Path) -> LabelingSession:
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    for i in range(20):
        cv2.imwrite(str(frames_dir / f"{i:06d}.jpg"), np.full((360, 640, 3), i * 10, np.uint8))
    return LabelingSession(
        video_name="clip.mov",
        frames_dir=frames_dir,
        times_s=np.arange(20) / 30,
        envelope=np.random.default_rng(0).uniform(size=20),
        peaks=np.array([5, 12]),
        csv_path=tmp_path / "contacts.csv",
        ball_csv_path=tmp_path / "ball_points.csv",
        full_width=1280,  # cache is shown at half resolution
    )


def test_next_peak_in_both_directions() -> None:
    peaks = np.array([5, 12])
    assert next_peak(peaks, 0, 1) == 5
    assert next_peak(peaks, 5, 1) == 12
    assert next_peak(peaks, 12, -1) == 5
    assert next_peak(peaks, 13, 1) == 13  # no later peak: stay


def test_step_keys_are_clamped_to_the_video(session: LabelingSession) -> None:
    handle_key(session, ord("A"))
    assert session.index == 0
    handle_key(session, ord("D"))
    handle_key(session, ord("D"))
    assert session.index == 19


def test_label_key_saves_to_csv_and_x_removes_it(session: LabelingSession) -> None:
    session.seek(7)
    handle_key(session, ord("c"))
    saved = load_labels(session.csv_path)
    assert [(lb.frame, lb.tag) for lb in saved] == [(7, "close")]
    session.seek(9)
    handle_key(session, ord("x"))
    assert load_labels(session.csv_path) == []


def test_quit_key_returns_false(session: LabelingSession) -> None:
    assert handle_key(session, ord("q")) is False
    assert handle_key(session, ord("d")) is True


def test_render_stacks_frame_audio_strip_and_timeline(session: LabelingSession) -> None:
    image = render(session)
    assert image.shape == (360 + AUDIO_STRIP_H + TIMELINE_H, 640, 3)


def test_windows_are_defined_in_time_not_frames(session: LabelingSession) -> None:
    assert session.frames_in(1 / 3) == 10  # fixture is 30 fps
    session.times_s = np.arange(20) / 120
    assert session.frames_in(1 / 3) == 40
    assert session.frames_in(0.001) == 1


def test_big_step_scales_with_frame_rate(session: LabelingSession) -> None:
    session.times_s = np.arange(20) / 15  # big step = 5 frames at 15 fps
    handle_key(session, ord("D"))
    assert session.index == 5


def test_next_contact_jumps_between_labels() -> None:
    assert next_contact([5, 12], 0, 1) == 5
    assert next_contact([5, 12], 5, 1) == 12
    assert next_contact([5, 12], 12, -1) == 5
    assert next_contact([5, 12], 12, 1) == 12


def test_click_on_labeled_frame_stores_ball_in_full_resolution(session: LabelingSession) -> None:
    session.labels = [ContactLabel("clip.mov", 7, 7 / 30, "good")]
    session.seek(7)
    _on_mouse(cv2.EVENT_LBUTTONDOWN, 300, 200, 0, session)
    (ball,) = load_ball_points(session.ball_csv_path)
    assert (ball.frame, ball.x, ball.y) == (7, 600.0, 400.0)


def test_click_on_unlabeled_frame_or_info_bar_stores_nothing(session: LabelingSession) -> None:
    session.seek(3)
    _on_mouse(cv2.EVENT_LBUTTONDOWN, 300, 200, 0, session)
    session.labels = [ContactLabel("clip.mov", 3, 0.1, "good")]
    _on_mouse(cv2.EVENT_LBUTTONDOWN, 300, INFO_H - 1, 0, session)
    assert load_ball_points(session.ball_csv_path) == []


def test_o_marks_ball_not_visible_and_deleting_label_drops_ball(session: LabelingSession) -> None:
    session.seek(7)
    handle_key(session, ord("g"))
    handle_key(session, ord("o"))
    (ball,) = load_ball_points(session.ball_csv_path)
    assert math.isnan(ball.x)
    handle_key(session, ord("x"))
    assert load_ball_points(session.ball_csv_path) == []


def test_render_with_magnifier_keeps_image_size(session: LabelingSession) -> None:
    session.labels = [ContactLabel("clip.mov", 0, 0.0, "good")]
    for mouse in [(5, INFO_H + 5), (635, 355), (320, 180)]:
        session.mouse = mouse
        assert render(session).shape == (360 + AUDIO_STRIP_H + TIMELINE_H, 640, 3)
