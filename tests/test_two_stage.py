from pathlib import Path

import numpy as np
import pytest

from tennis_contact import two_stage
from tennis_contact.pose import PoseTrack
from tennis_contact.two_stage import TwoStagePose, stretches
from tennis_contact.video import frame_times, probe_video, read_frames


class _FakeScanner:
    """The small model: every keypoint at 1; nobody found in frame 4."""

    def run(self, frames, num_frames: int, fps: float) -> PoseTrack:  # noqa: ANN001
        assert len(list(frames)) == num_frames
        boxes = np.zeros((num_frames, 4))
        boxes[:, 0] = np.arange(num_frames)
        boxes[4] = np.nan
        return PoseTrack(
            np.ones((num_frames, 17, 2)), np.ones((num_frames, 17)), boxes, fps
        )  # fmt: skip


def test_stretches_are_the_runs_of_true() -> None:
    assert stretches(np.array([1, 1, 0, 0, 1, 0, 1], bool)) == [(0, 2), (4, 5), (6, 7)]
    assert stretches(np.zeros(3, bool)) == []


@pytest.mark.parametrize(("stride", "first"), [(1, 0), (2, 0), (1, 7), (2, 7)])
def test_large_model_replaces_the_keypoints_only_inside_the_windows(
    tiny_video: Path, monkeypatch: pytest.MonkeyPatch, stride: int, first: int
) -> None:
    info, raw_times = probe_video(tiny_video), frame_times(tiny_video)
    windows = np.zeros(len(raw_times[first::stride]), bool)
    windows[[2, 3, 4, 9]] = True
    monkeypatch.setattr(two_stage, "swing_windows", lambda *_: windows)
    seen = []

    def precise_model(frame: np.ndarray, bboxes: list) -> tuple[np.ndarray, np.ndarray]:
        seen.append((int(bboxes[0][0]), frame))
        return np.full((1, 17, 2), 5.0), np.full((1, 17), 0.7)

    pose = object.__new__(TwoStagePose)  # skip __init__: no model files
    pose.scanner, pose.precise_model = _FakeScanner(), precise_model
    reports: list[float] = []
    track = pose.run(info, raw_times, stride, None, 1000, reports.append, (first, len(raw_times)))

    assert [i for i, _ in seen] == [2, 3, 9]  # with the box of the same frame
    for i, frame in seen:  # and the right picture
        assert np.array_equal(frame, read_frames(tiny_video, raw_times, first + i * stride, 1)[0])
    assert track.precise is not None
    assert np.flatnonzero(track.precise).tolist() == [2, 3, 9]
    assert (track.keypoints[[2, 3, 9]] == 5).all() and (track.keypoints[[0, 4, 5]] == 1).all()
    assert reports == sorted(reports) and reports[-1] == 1.0
