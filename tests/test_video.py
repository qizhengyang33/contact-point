import subprocess
from pathlib import Path

import numpy as np
import pytest

from tennis_contact.video import (
    duration,
    extract_frames_to_jpeg,
    first_frame,
    frame_times,
    iter_frames,
    iter_window,
    probe_video,
    read_frames,
    scaled_size,
)


def test_probe_reads_basic_properties(tiny_video: Path) -> None:
    info = probe_video(tiny_video)
    assert (info.width, info.height) == (320, 240)
    assert info.num_frames == 30
    assert abs(info.measured_fps - 30) < 0.1
    assert info.has_audio
    assert not info.is_variable_frame_rate


def test_rotation_flag_swaps_width_and_height(rotated_video: Path) -> None:
    info = probe_video(rotated_video)
    assert abs(info.rotation) == 90
    assert (info.width, info.height) == (240, 320)
    first = next(iter_frames(rotated_video))
    assert first.shape == (320, 240, 3)


def test_iter_frames_yields_every_frame(tiny_video: Path) -> None:
    frames = list(iter_frames(tiny_video, target_width=160))
    assert len(frames) == 30
    assert frames[0].shape == (120, 160, 3)


def test_jpeg_cache_matches_frame_count(tiny_video: Path, tmp_path: Path) -> None:
    assert extract_frames_to_jpeg(tiny_video, tmp_path, target_width=160) == 30
    assert (tmp_path / "000000.jpg").exists()
    assert (tmp_path / "000029.jpg").exists()


def test_scaled_size_keeps_aspect_and_even_height() -> None:
    assert scaled_size(1920, 1080, 960) == (960, 540)
    assert scaled_size(1280, 720, None) == (1280, 720)
    assert scaled_size(640, 480, 1000) == (640, 480)  # never upscale
    assert scaled_size(1000, 333, 500)[1] % 2 == 0


def test_first_frame_is_a_small_picture_or_none(tiny_video: Path, tmp_path: Path) -> None:
    picture = first_frame(tiny_video, width=80)
    assert picture is not None and picture.shape[1] == 80
    not_a_video = tmp_path / "notes.txt"
    not_a_video.write_text("hello")
    assert first_frame(not_a_video) is None
    assert not np.array_equal(first_frame(tiny_video, width=80, start_s=0.8), picture)


def test_duration_is_read_from_the_header_or_none(tiny_video: Path, tmp_path: Path) -> None:
    assert duration(tiny_video) == pytest.approx(1.0, abs=0.05)
    not_a_video = tmp_path / "notes.txt"
    not_a_video.write_text("hello")
    assert duration(not_a_video) is None


def test_hidden_frames_of_a_trimmed_video_are_not_counted(tiny_video: Path, tmp_path: Path) -> None:
    trimmed = tmp_path / "trimmed.mp4"
    cut = ["ffmpeg", "-v", "error", "-ss", "0.5", "-i", str(tiny_video), "-c", "copy", str(trimmed)]
    subprocess.run(cut, check=True)  # the frames from the last key frame on stay in the file
    times = frame_times(trimmed)
    frames = list(iter_frames(trimmed))
    assert len(times) == len(frames) < 30
    assert np.array_equal(read_frames(trimmed, times, 5, 1)[0], frames[5])


def test_every_third_frame_is_the_same_as_dropping_the_others_later(tiny_video: Path) -> None:
    every, third = list(iter_frames(tiny_video)), list(iter_frames(tiny_video, step=3))
    assert len(third) == 10
    assert all(np.array_equal(a, b) for a, b in zip(third, every[::3], strict=True))
    window = list(iter_window(probe_video(tiny_video), frame_times(tiny_video), 7, 4, 3))
    assert all(np.array_equal(a, b) for a, b in zip(window, every[7:17:3], strict=True))
