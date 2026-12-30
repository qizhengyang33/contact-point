"""2-D pose estimation of the hitter in every frame.

Two-stage, top-down: a person detector (YOLOX) finds people, we pick the hitter, and a pose
model (RTMPose) estimates 17 COCO keypoints inside the hitter's box. Both models come from
`rtmlib` (ONNX Runtime, Apache-2.0).

The detector is the slow part (~240 ms per 1080p frame on an M2 CPU), so it runs only every
``detect_every`` frames. In between, the hitter's box is taken from the previous frame's
keypoints, enlarged by a margin. The detector also re-runs when the pose confidence drops
(e.g. after a cut in an edited video). When it finds nobody several times in a row (empty
court, camera on the ground) it is no longer repeated on every frame, which would be several
times slower than tracking.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tennis_contact.cpu import limit_threads

KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]  # fmt: skip
KP = {name: i for i, name in enumerate(KEYPOINT_NAMES)}

SKELETON = [
    ("left_shoulder", "right_shoulder"), ("left_hip", "right_hip"),
    ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"),
    ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
    ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
]  # fmt: skip

# Model files (downloaded by rtmlib on first use to ~/.cache/rtmlib).
_ONNX = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
DETECTOR_URL = _ONNX + "yolox_m_8xb8-300e_humanart-c2c7a14a.zip"
POSE_MODELS = {  # name -> (file, input width and height)
    "x": (_ONNX + "rtmpose-x_simcc-body7_pt-body7_700e-384x288-71d7b7e9_20230629.zip", (288, 384)),
    "m": (_ONNX + "rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip", (192, 256)),
}

MAX_MISSES = 3  # after so many frames without a clear person, look only every few frames


@dataclass
class PoseTrack:
    """Hitter keypoints for every frame of a video. Missing frames hold NaN."""

    keypoints: np.ndarray  # (num_frames, 17, 2) pixel coordinates, full resolution
    scores: np.ndarray  # (num_frames, 17) confidence in [0, 1]
    boxes: np.ndarray  # (num_frames, 4) hitter box x1, y1, x2, y2
    fps: float
    precise: np.ndarray | None = None  # (num_frames,) bool, see two_stage.py; None: all frames

    @property
    def num_frames(self) -> int:
        return len(self.keypoints)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        extra = {} if self.precise is None else {"precise": self.precise}
        np.savez_compressed(path, keypoints=self.keypoints, scores=self.scores,
                            boxes=self.boxes, fps=self.fps, **extra)  # fmt: skip

    @classmethod
    def load(cls, path: Path) -> "PoseTrack":
        data = np.load(path)
        precise = data.get("precise")
        return cls(data["keypoints"], data["scores"], data["boxes"], float(data["fps"]), precise)


def box_area(box: np.ndarray) -> float:
    return float(max(box[2] - box[0], 0) * max(box[3] - box[1], 0))


def iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection over union of two x1, y1, x2, y2 boxes."""
    inter = np.concatenate([np.maximum(a[:2], b[:2]), np.minimum(a[2:], b[2:])])
    overlap = box_area(inter)
    union = box_area(a) + box_area(b) - overlap
    return overlap / union if union > 0 else 0.0


def pick_hitter(
    boxes: np.ndarray, previous: np.ndarray | None, min_iou: float = 0.1,
    min_relative_area: float = 0.5,
) -> int:  # fmt: skip
    """Index of the hitter among detected ``boxes``.

    From a camera behind the baseline the hitter is the person closest to the camera, i.e. the
    largest box. Only boxes at least ``min_relative_area`` of the largest are candidates, so a
    small far-away person (the feeder, players on other courts) is never chosen, even if we
    were tracking them before. Among the candidates, follow the one that overlaps the previous
    hitter box most (keeps identity when two people are similar in size).
    """
    areas = np.array([box_area(b) for b in boxes])
    candidates = np.flatnonzero(areas >= min_relative_area * areas.max())
    if previous is not None:
        overlaps = np.array([iou(boxes[i], previous) for i in candidates])
        if overlaps.max() >= min_iou:
            return int(candidates[overlaps.argmax()])
    return int(np.argmax(areas))


def box_from_keypoints(
    keypoints: np.ndarray, scores: np.ndarray, image_size: tuple[int, int],
    margin: float = 0.25, min_score: float = 0.3,
) -> np.ndarray | None:  # fmt: skip
    """Box around confident keypoints, enlarged by ``margin`` on every side, clipped to image.

    ``image_size`` is (width, height). Returns None if too few keypoints are confident.
    """
    pts = keypoints[scores >= min_score]
    if len(pts) < 5:
        return None
    (x1, y1), (x2, y2) = pts.min(axis=0), pts.max(axis=0)
    dx, dy = (x2 - x1) * margin, (y2 - y1) * margin
    width, height = image_size
    return np.array([max(x1 - dx, 0), max(y1 - dy, 0), min(x2 + dx, width), min(y2 + dy, height)])


def frames_near(centers: Iterable[int], num_frames: int, radius: int) -> np.ndarray:
    """Boolean mask of the frames within ``radius`` frames of any of ``centers``.

    Used to run pose only around labeled contacts in a long video (the pro compilation),
    where most frames are other shots, cuts and serves.
    """
    mask = np.zeros(num_frames, bool)
    for c in centers:
        mask[max(c - radius, 0) : min(c + radius + 1, num_frames)] = True
    return mask


def load_pose_model(name: str, device: str):  # noqa: ANN201 (rtmlib is imported late)
    """RTMPose "x" or "m". Called with a frame and boxes, returns keypoints and scores."""
    from rtmlib import RTMPose  # imported here: loading the models is slow

    url, input_size = POSE_MODELS[name]
    model = RTMPose(url, model_input_size=input_size, device=device)
    limit_threads(model)
    return model


class PoseEstimator:
    """Detector + pose model, run frame by frame over one video."""

    def __init__(
        self, device: str = "mps", detect_every: int = 10, min_mean_score: float = 0.4,
        model: str = "x",
    ):  # fmt: skip
        from rtmlib import YOLOX  # imported here: loading the models is slow

        # The detector fails under CoreML (output shape mismatch), so it always runs on CPU.
        self.detector = YOLOX(DETECTOR_URL, model_input_size=(640, 640), device="cpu")
        limit_threads(self.detector)
        self.pose_model = load_pose_model(model, device)
        self.detect_every = detect_every
        self.min_mean_score = min_mean_score

    def _detect_hitter(self, frame: np.ndarray, previous: np.ndarray | None) -> np.ndarray | None:
        boxes = np.asarray(self.detector(frame)).reshape(-1, 4)
        if len(boxes) == 0:
            return None
        return boxes[pick_hitter(boxes, previous)]

    def run(
        self, frames: Iterable[np.ndarray], num_frames: int, fps: float,
        active: np.ndarray | None = None,
    ) -> PoseTrack:  # fmt: skip
        """Pose of the hitter in every frame, or only where ``active`` (bool mask) is True.

        Skipped frames hold NaN. Tracking restarts at each active stretch, so the hitter is
        picked afresh by the detector there (the video may have cut in between).
        """
        keypoints = np.full((num_frames, 17, 2), np.nan, np.float32)
        scores = np.zeros((num_frames, 17), np.float32)
        boxes = np.full((num_frames, 4), np.nan, np.float32)

        tracked: np.ndarray | None = None  # box predicted from the previous frame's keypoints
        last_detected: np.ndarray | None = None
        misses = 0  # detections in a row without a clear person
        for i, frame in enumerate(frames):
            if i >= num_frames:
                break
            if active is not None and not active[i]:
                tracked = last_detected = None
                misses = 0
                continue
            if misses >= MAX_MISSES and i % self.detect_every != 0:
                continue
            box = tracked
            if box is None or i % self.detect_every == 0:
                previous = tracked if tracked is not None else last_detected
                box = self._detect_hitter(frame, previous)
                last_detected = box
            if box is None:
                tracked = None
                misses += 1
                continue
            kpts, kpt_scores = self.pose_model(frame, bboxes=[box])
            keypoints[i], scores[i], boxes[i] = kpts[0], kpt_scores[0], box

            image_size = (frame.shape[1], frame.shape[0])
            confident = kpt_scores[0].mean() >= self.min_mean_score
            tracked = box_from_keypoints(kpts[0], kpt_scores[0], image_size) if confident else None
            misses = 0 if tracked is not None else misses + 1
            if (i + 1) % 300 == 0:
                print(f"  pose: {i + 1}/{num_frames} frames", flush=True)
        return PoseTrack(keypoints, scores, boxes, fps)
