from pathlib import Path

import numpy as np

from tennis_contact.pose import (
    PoseEstimator,
    PoseTrack,
    box_from_keypoints,
    frames_near,
    iou,
    pick_hitter,
)


def test_iou_of_identical_disjoint_and_half_overlapping_boxes() -> None:
    a = np.array([0, 0, 10, 10])
    assert iou(a, a) == 1.0
    assert iou(a, np.array([20, 20, 30, 30])) == 0.0
    assert abs(iou(a, np.array([5, 0, 15, 10])) - 50 / 150) < 1e-9


def test_pick_hitter_takes_largest_box_without_history() -> None:
    boxes = np.array([[0, 0, 10, 10], [100, 100, 200, 300], [50, 50, 60, 60]])
    assert pick_hitter(boxes, previous=None) == 1


def test_pick_hitter_follows_previous_box_among_similar_sizes() -> None:
    boxes = np.array([[0, 0, 100, 200], [300, 0, 410, 200]])
    previous = np.array([2, 2, 98, 198])
    assert pick_hitter(boxes, previous) == 0


def test_pick_hitter_drops_a_small_far_person_it_was_tracking() -> None:
    # Tracking the feeder (small box) by mistake: the large near person must win.
    boxes = np.array([[1700, 500, 1750, 650], [500, 400, 850, 1050]])
    previous = np.array([1700, 500, 1750, 650])
    assert pick_hitter(boxes, previous) == 1


def test_pick_hitter_falls_back_to_largest_when_track_is_lost() -> None:
    boxes = np.array([[0, 0, 50, 100], [300, 0, 500, 400]])
    previous = np.array([900, 900, 950, 950])  # overlaps nothing
    assert pick_hitter(boxes, previous) == 1


def test_box_from_keypoints_adds_margin_and_clips() -> None:
    kpts = np.array([[10, 10], [110, 10], [10, 210], [110, 210], [60, 110]] + [[0, 0]] * 12,
                    dtype=float)  # fmt: skip
    scores = np.array([0.9] * 5 + [0.0] * 12)
    box = box_from_keypoints(kpts, scores, image_size=(1000, 1000), margin=0.1)
    assert np.allclose(box, [0, 0, 120, 230])  # x1 clipped at 0: 10 - 10 = 0, y1 = 10 - 20 < 0


def test_box_from_keypoints_needs_enough_confident_points() -> None:
    kpts = np.zeros((17, 2))
    scores = np.array([0.9] * 4 + [0.1] * 13)
    assert box_from_keypoints(kpts, scores, image_size=(100, 100)) is None


def test_pose_track_round_trip(tmp_path: Path) -> None:
    track = PoseTrack(
        keypoints=np.random.default_rng(0).uniform(size=(5, 17, 2)).astype(np.float32),
        scores=np.ones((5, 17), np.float32),
        boxes=np.full((5, 4), np.nan, np.float32),
        fps=30.0,
    )
    track.save(tmp_path / "pose.npz")
    loaded = PoseTrack.load(tmp_path / "pose.npz")
    assert np.allclose(loaded.keypoints, track.keypoints)
    assert np.isnan(loaded.boxes).all()
    assert loaded.fps == 30.0


def test_frames_near_marks_windows_and_clips_at_the_ends() -> None:
    mask = frames_near([1, 8], num_frames=10, radius=2)
    assert mask.tolist() == [True, True, True, True, False, False, True, True, True, True]


class _FakeDetector:
    def __init__(self) -> None:
        self.calls: list[int] = []

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        self.calls.append(int(frame[0, 0, 0]))  # the frame index is stored in the pixels
        return np.array([[10, 10, 60, 110]], np.float32)


def _fake_pose(frame: np.ndarray, bboxes: list) -> tuple[np.ndarray, np.ndarray]:
    x1, y1, x2, y2 = bboxes[0]
    kpts = np.stack([np.linspace(x1, x2, 17), np.linspace(y1, y2, 17)], axis=1)
    return kpts[None], np.full((1, 17), 0.9)


def test_run_skips_inactive_frames_and_redetects_at_each_window() -> None:
    estimator = object.__new__(PoseEstimator)  # skip __init__: no model files
    estimator.detector = _FakeDetector()
    estimator.pose_model = _fake_pose
    estimator.detect_every = 100
    estimator.min_mean_score = 0.4
    frames = [np.full((200, 200, 3), i, np.uint8) for i in range(12)]
    active = frames_near([2, 9], num_frames=12, radius=1)  # frames 1-3 and 8-10

    track = estimator.run(frames, num_frames=12, fps=30.0, active=active)

    assert np.isnan(track.keypoints[~active]).all()
    assert not np.isnan(track.keypoints[active]).any()
    assert estimator.detector.calls == [1, 8]  # tracking restarts after the gap


class _EmptyCourtDetector(_FakeDetector):
    """Nobody in the picture until frame 12."""

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        found = super().__call__(frame)
        return found if frame[0, 0, 0] >= 12 else np.empty((0, 4), np.float32)


def test_run_looks_less_often_while_nobody_is_there_and_recovers() -> None:
    estimator = object.__new__(PoseEstimator)
    estimator.detector = _EmptyCourtDetector()
    estimator.pose_model = _fake_pose
    estimator.detect_every = 5
    estimator.min_mean_score = 0.4
    frames = [np.full((200, 200, 3), i, np.uint8) for i in range(18)]

    track = estimator.run(frames, num_frames=18, fps=30.0)

    assert estimator.detector.calls == [0, 1, 2, 5, 10, 15]
    assert np.isnan(track.keypoints[:15]).all()
    assert not np.isnan(track.keypoints[15:]).any()
