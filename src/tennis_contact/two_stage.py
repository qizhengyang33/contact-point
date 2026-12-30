"""Two-stage pose: a small model on the whole video, a large one only around the swings (D3).

On a CPU the large model (RTMPose-x) needs about 130 ms per frame, the small one (RTMPose-m) about
20. The small one sees every swing, but its wrist jumps now and then, which gave late contact frames
(R14). So it only chooses where to look (``contact.swing_windows``), and inside these windows, about
a fifth of the video, the large model replaces its keypoints. Contacts are detected, and contact
points measured, on the large model's frames; the small model's frames in between only
contribute to the median body size.

The large model gets the boxes of the small model's track, so no second person search is needed and
both follow the same person.
"""

from collections.abc import Callable

import numpy as np

from tennis_contact.contact import swing_windows
from tennis_contact.pose import PoseEstimator, PoseTrack, load_pose_model
from tennis_contact.video import VideoInfo, iter_window

SCAN_SHARE = 0.5  # part of the progress bar for the first stage


def stretches(mask: np.ndarray) -> list[tuple[int, int]]:
    """First and one-past-last index of every run of True in ``mask``."""
    edges = np.flatnonzero(np.diff(np.concatenate([[False], mask, [False]]).astype(int)))
    return [(int(a), int(b)) for a, b in edges.reshape(-1, 2)]


class TwoStagePose:
    def __init__(self, device: str, detect_every: int):
        self.scanner = PoseEstimator(device=device, detect_every=detect_every, model="m")
        self.precise_model = load_pose_model("x", device)

    def run(
        self, info: VideoInfo, raw_times: np.ndarray, stride: int,
        transient: np.ndarray | None, sample_rate: int,
        report: Callable[[float], None] = lambda _: None,
        span: tuple[int, int] | None = None,
    ) -> PoseTrack:  # fmt: skip
        """Pose on every ``stride``-th frame. ``raw_times`` are the timestamps of all frames.

        ``span`` limits it to a part of the video: first and one-past-last frame. The track and
        ``transient`` then start at the first frame of that part.
        """
        first, stop = span or (0, len(raw_times))
        times = raw_times[first:stop:stride] - raw_times[first]

        def scanned_frames():  # noqa: ANN202
            frames = iter_window(info, raw_times, first, len(times), stride)
            for i, frame in enumerate(frames):
                if i % 10 == 0:
                    report(SCAN_SHARE * min(i / len(times), 1.0))
                yield frame

        track = self.scanner.run(scanned_frames(), len(times), info.measured_fps / stride)
        if np.isnan(track.keypoints).all():
            return track  # nobody in the video
        windows = swing_windows(track, times, transient, sample_rate)
        return self._refine(
            track, info, raw_times, first, stride, windows,
            lambda x: report(SCAN_SHARE + (1 - SCAN_SHARE) * x),
        )  # fmt: skip

    def _refine(
        self, track: PoseTrack, info: VideoInfo, raw_times: np.ndarray, first: int, stride: int,
        windows: np.ndarray, report: Callable[[float], None],
    ) -> PoseTrack:  # fmt: skip
        """Replace the keypoints inside ``windows`` with those of the large model.

        ``first`` is the frame of the video where the track starts.
        """
        keypoints, scores = track.keypoints.copy(), track.scores.copy()
        precise = windows & ~np.isnan(track.boxes).any(axis=1)
        done = 0
        for start, stop in stretches(windows):
            frames = iter_window(info, raw_times, first + start * stride, stop - start, stride)
            for i, frame in enumerate(frames, start):
                if precise[i]:
                    kpts, kpt_scores = self.precise_model(frame, bboxes=[track.boxes[i]])
                    keypoints[i], scores[i] = kpts[0], kpt_scores[0]
                done += 1
                report(done / windows.sum())
        return PoseTrack(keypoints, scores, track.boxes, track.fps, precise)
