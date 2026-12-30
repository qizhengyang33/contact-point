"""Find the ball near the hitter's right wrist at the contact frame (M5c).

A general object detector (YOLOX trained on COCO, Apache-2.0) looks at a square crop around
the wrist instead of the whole frame. At contact the ball is one racket length from the wrist
(0.7-1.3 torso lengths on our labels), so the crop always holds it, the ball is larger in the
detector's input than it would be in the full frame, and most other balls are left out.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from tennis_contact.cpu import session_options

# Official YOLOX-s weights, downloaded on first use to ~/.cache/rtmlib (36 MB).
MODEL_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx"
CROP_HALF = 2.5  # half side of the crop, torso lengths (compared in RESULTS R11)
SEARCH_RADIUS = 1.5  # torso lengths around the wrist
MIN_SCORE = 0.1
INPUT_SIZE = 640
BALL, RACKET = 32, 38  # COCO class indices
STRIDES = (8, 16, 32)
NMS_IOU = 0.45


@dataclass(frozen=True)
class Detection:
    x: float  # box center, pixels of the image the crop was taken from
    y: float
    width: float
    height: float
    score: float
    class_id: int


def crop_square(image: np.ndarray, center: np.ndarray, half: float, size: int) -> np.ndarray:
    """Square of side 2 * ``half`` around ``center``, resized to ``size``; gray outside."""
    scale = size / (2 * half)
    matrix = np.array(
        [[scale, 0, size / 2 - scale * center[0]], [0, scale, size / 2 - scale * center[1]]]
    )
    return cv2.warpAffine(image, matrix, (size, size), borderValue=(114, 114, 114))


def decode(output: np.ndarray, size: int = INPUT_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """Raw YOLOX output (n, 5 + classes) to boxes (cx, cy, w, h) in input pixels and scores."""
    offsets, steps = [], []
    for stride in STRIDES:
        cells = size // stride
        ys, xs = np.mgrid[:cells, :cells]
        offsets.append(np.stack([xs.ravel(), ys.ravel()], axis=1))
        steps.append(np.full((cells * cells, 1), stride))
    grid, stride = np.concatenate(offsets), np.concatenate(steps)
    boxes = np.concatenate([(output[:, :2] + grid) * stride, np.exp(output[:, 2:4]) * stride], 1)
    return boxes, output[:, 4:5] * output[:, 5:]


class BallDetector:
    def __init__(self, model_url: str = MODEL_URL, device: str = "mps"):
        import onnxruntime  # imported here: loading is slow
        from rtmlib.tools.file import download_checkpoint

        providers = ["CPUExecutionProvider"]
        if device == "mps":
            providers.insert(0, "CoreMLExecutionProvider")
        self.session = onnxruntime.InferenceSession(
            download_checkpoint(model_url), session_options(), providers=providers
        )
        self.input_name = self.session.get_inputs()[0].name

    def detect(
        self, image: np.ndarray, center: np.ndarray, half: float,
        classes: tuple[int, ...] = (BALL, RACKET), min_score: float = 0.01,
    ) -> list[Detection]:  # fmt: skip
        """Objects of ``classes`` in the square around ``center``, best score first."""
        crop = crop_square(image, center, half, INPUT_SIZE)
        blob = crop.transpose(2, 0, 1)[None].astype(np.float32)
        boxes, scores = decode(self.session.run(None, {self.input_name: blob})[0][0])
        found = []
        for class_id in classes:
            score = scores[:, class_id]
            keep = np.flatnonzero(score >= min_score)
            corners = np.hstack([boxes[keep, :2] - boxes[keep, 2:] / 2, boxes[keep, 2:]])
            for i in cv2.dnn.NMSBoxes(corners.tolist(), score[keep].tolist(), min_score, NMS_IOU):
                x, y, w, h = boxes[keep[i]] * (2 * half / INPUT_SIZE)
                left, top = center[0] - half, center[1] - half
                found.append(Detection(left + x, top + y, w, h, float(score[keep[i]]), class_id))
        return sorted(found, key=lambda d: -d.score)

    def find(
        self, image: np.ndarray, wrist: np.ndarray, torso: float
    ) -> tuple[float, float] | None:
        """Center of the ball being hit, in image pixels, or None."""
        return self.look(image, wrist, torso)[0]

    def look(
        self, image: np.ndarray, wrist: np.ndarray, torso: float
    ) -> tuple[tuple[float, float] | None, bool]:
        """The ball being hit, as in ``find``, and whether any ball is near, on either side."""
        detections = self.detect(image, wrist, CROP_HALF * torso, (BALL,))
        ball = pick_ball(detections, wrist, torso)
        center = (float(ball.x), float(ball.y)) if ball else None
        return center, bool(balls_near(detections, wrist, torso))


def balls_near(
    detections: list[Detection], wrist: np.ndarray, torso: float, min_score: float = MIN_SCORE
) -> list[Detection]:
    """The balls near the wrist, on either side, in the order of ``detections``."""
    return [
        d
        for d in detections
        if d.class_id == BALL
        and d.score >= min_score
        and np.hypot(d.x - wrist[0], d.y - wrist[1]) <= SEARCH_RADIUS * torso
    ]


def pick_ball(
    detections: list[Detection], wrist: np.ndarray, torso: float, min_score: float = MIN_SCORE
) -> Detection | None:
    """The most confident ball near the wrist and to the right of it.

    Seen from behind, a right-hander's racket is to the right of the wrist at contact. This
    leaves out balls lying on the court and a ball printed on a player's shirt.
    """
    near = balls_near(detections, wrist, torso, min_score)  # sorted by score
    return next((d for d in near if d.x > wrist[0]), None)
