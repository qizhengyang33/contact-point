"""One user video from upload to feedback, without any user-interface code (M5b).

Steps: ``analyze`` finds the forehands (pose + contact detection) and marks the ball in each
(M5c), the user confirms or corrects them, ``Session.points`` gives the contact points for
``feedback.assess``. The web page (``webapp.py``) only displays this; a phone app could use
the same functions behind an API.
"""

import pickle
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from tennis_contact.audio import is_usable, load_audio
from tennis_contact.ball import CROP_HALF, BallDetector
from tennis_contact.contact import ContactEstimate, detect_contacts, nearest_frame
from tennis_contact.metrics import (
    BodyFrame,
    ContactPoint,
    body_frame,
    contact_point,
    smoothed_keypoints,
)
from tennis_contact.pose import KP
from tennis_contact.strike import (
    CHECK_SHOTS,
    LOOK_S,
    SCENE_GAIN,
    VIDEO_GAIN,
    Look,
    corrected_times,
    sound_is_late,
    strike_score,
    strike_time,
    wrist_prior,
)
from tennis_contact.two_stage import TwoStagePose
from tennis_contact.video import VideoInfo, frame_times, iter_window, probe_video, read_frames
from tennis_contact.visualize import blur_face

SAMPLE_RATE = 48000
POSE_FPS = 29.0  # pose on every k-th frame so that at least this rate remains
DETECT_EVERY = 30  # pose frames between person searches, about 1 s: as good as 10, faster (R14)
CLIP_S = 120.0  # analyzed at once; from a longer video the user chooses this much
MAX_DURATION_S = 1800.0  # of the uploaded video, because its whole sound is loaded
WINDOW_S = 0.1  # how far the user can step from the detected contact frame ...
WINDOW_FRAMES = (3, 8)  # ... but at least / at most this many frames
LOOK_FPS = 60.0  # frame rate at which the hit is looked for in the picture
MIN_BALL_PICTURES = 2  # with a ball on either side of the wrist, if none is where it is hit
MIN_BALL_SHARE = 0.5  # share of the shots with a ball needed to leave out the others
POSE_SHARE = 0.8  # part of the progress for the pose; the rest is for the hits and the ball
NO_AUDIO_FACTOR = 3  # wider window when only the wrist gave the contact (off by up to 90 ms)
JPEG_QUALITY = 95
EXAMPLE_JPEG_QUALITY = 85
EXAMPLE_RADIUS = 3  # frames kept on each side of the contact in the example of the page

# The ball is met in front of the body. Seen at an angle, that forward distance moves it sideways:
# the lateral distance shrinks by about 0.1 torso lengths for every 10% of the picture width the
# player stands farther right (R12, R13). Outside this part of the picture it is not used. The
# range is centered on where the pros of the reference stand.
LATERAL_RANGE = (0.25, 0.55)  # hip position, 0 = left edge, 1 = right edge

# Part of the image shown for clicking, in torso lengths from the hip midpoint. The ball is
# about 2 to the right (R7), so there is more room on that side.
VIEW_LEFT, VIEW_RIGHT, VIEW_UP, VIEW_DOWN = 1.6, 3.6, 2.0, 1.3


class VideoError(ValueError):
    """The video cannot be analyzed; the message is meant for the user."""


@dataclass
class Shot:
    """One detected forehand, and what the user did with it."""

    frame: int  # contact frame; starts at the detected one, the user can step
    first: int  # index of images[0] in the video
    images: list[np.ndarray]  # JPEG-encoded full-resolution frames around the contact
    found: list[tuple[float, float] | None]  # detected ball in each image, full-resolution pixels
    ball: tuple[float, float] | None = None  # the detected ball, or where the user clicked
    counted: bool | None = None  # True: confirmed, False: skipped, None: not looked at yet

    def __post_init__(self) -> None:
        if self.ball is None:
            self.ball = self.found[self.frame - self.first]

    @property
    def image(self) -> np.ndarray:
        return cv2.imdecode(self.images[self.frame - self.first], cv2.IMREAD_COLOR)

    def step(self, delta: int) -> None:
        """Move the contact frame; ball and confirmation belonged to the old frame."""
        frame = min(max(self.frame + delta, self.first), self.first + len(self.images) - 1)
        if frame != self.frame:
            self.frame, self.ball, self.counted = frame, self.found[frame - self.first], None

    def move_ball(self, x: float, y: float) -> None:
        self.ball, self.counted = (x, y), None


@dataclass
class Session:
    times: np.ndarray  # timestamps of every frame, from 0
    keypoints: np.ndarray  # (n, 17, 2) smoothed, one per video frame
    width: int  # of the video, pixels
    shots: list[Shot] = field(default_factory=list)
    player: str | None = None  # name of the pro in the example of the page; None: the user

    def save(self, path: Path) -> None:
        path.write_bytes(pickle.dumps(self))

    @classmethod
    def load(cls, path: Path) -> "Session":
        """Only for files written by ``save`` on our side: loading a pickle can run code."""
        return pickle.loads(path.read_bytes())

    def body(self, shot: Shot) -> BodyFrame:
        return body_frame(self.keypoints, self.times, shot.frame)

    def at_an_angle(self, shot: Shot) -> bool:
        """Is the player too far to the side of the picture for the lateral distance?"""
        low, high = LATERAL_RANGE
        return not low <= self.body(shot).hip[0] / self.width <= high

    def points(self) -> list[tuple[Shot, ContactPoint]]:
        """The confirmed forehands and their contact points; lateral is NaN if at an angle."""
        points = []
        for shot in self.shots:
            if shot.counted and shot.ball:
                point = contact_point(np.array(shot.ball), self.body(shot))
                if self.at_an_angle(shot):
                    point = replace(point, lateral=float("nan"))
                points.append((shot, point))
        return points


def example_from(session: Session, count: int) -> Session:
    """The first ``count`` forehands with a ball, confirmed; fewer pictures, the face blurred."""
    shots = []
    for shot in [s for s in session.shots if s.ball][:count]:
        first = max(shot.frame - EXAMPLE_RADIUS, shot.first)
        keep = slice(first - shot.first, shot.frame - shot.first + EXAMPLE_RADIUS + 1)
        quality = [cv2.IMWRITE_JPEG_QUALITY, EXAMPLE_JPEG_QUALITY]
        torso = session.body(shot).torso
        images = []
        for frame, image in enumerate(shot.images[keep], first):
            picture = cv2.imdecode(image, cv2.IMREAD_COLOR)
            picture = blur_face(picture, session.keypoints[frame], torso)
            images.append(cv2.imencode(".jpg", picture, quality)[1])
        shots.append(Shot(shot.frame, first, images, shot.found[keep], shot.ball, counted=True))
    end = int(np.searchsorted(session.times, session.times[shots[-1].frame] + 2.0))
    return Session(session.times[:end], session.keypoints[:end], session.width, shots)


def view_box(body: BodyFrame, width: int, height: int) -> tuple[int, int, int, int]:
    """Pixel box (x0, y0, x1, y1) around the player and the ball, clipped to the image."""
    x, y = body.hip
    t = body.torso
    return (
        max(round(x - VIEW_LEFT * t), 0),
        max(round(y - VIEW_UP * t), 0),
        min(round(x + VIEW_RIGHT * t), width),
        min(round(y + VIEW_DOWN * t), height),
    )


def pose_stride(fps: float) -> int:
    """Run pose on every k-th frame: contact detection works as well at 30 fps (R8)."""
    return max(int(fps / POSE_FPS), 1)


def window_around(frame: int, times: np.ndarray, widen: int = 1) -> tuple[int, int]:
    """First frame and number of frames the user can step through around ``frame``."""
    radius = round(WINDOW_S / float(np.median(np.diff(times))))
    radius = widen * min(max(radius, WINDOW_FRAMES[0]), WINDOW_FRAMES[1])
    first = max(frame - radius, 0)
    return first, min(frame + radius, len(times) - 1) - first + 1


def upsample_keypoints(keypoints: np.ndarray, known: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Interpolate (m, 17, 2) keypoints at the ``known`` times to all ``times``."""
    flat = keypoints.reshape(len(known), -1)
    full = np.stack([np.interp(times, known, flat[:, j]) for j in range(flat.shape[1])], 1)
    return full.reshape(len(times), *keypoints.shape[1:])


def clip_span(raw_times: np.ndarray, start_s: float) -> tuple[int, int]:
    """First and one-past-last frame of the ``CLIP_S`` seconds from ``start_s`` on.

    A start too close to the end is moved forward, so that the clip is as long as possible.
    """
    times = raw_times - raw_times[0]
    start_s = max(min(start_s, float(times[-1]) - CLIP_S), 0.0)
    first, stop = np.searchsorted(times, [start_s, start_s + CLIP_S])
    return int(first), int(stop) if stop < len(times) else len(times)


def load_transient(video: Path) -> np.ndarray:
    """Absolute first difference of the sound: hits stand out as short peaks (D7)."""
    samples = load_audio(video, SAMPLE_RATE)
    return np.abs(np.diff(samples, prepend=samples[:1]))


def analyze(
    video: Path,
    pose: TwoStagePose,
    detector: BallDetector,
    report: Callable[[float], None] = lambda _: None,
    start_s: float = 0.0,
) -> Session:
    """Find the forehands in the ``CLIP_S`` seconds of ``video`` from ``start_s`` on.

    ``report`` receives the progress from 0 to 1. All times and frames of the session count from the
    start of the clip.
    """
    try:
        info = probe_video(video)
    except Exception as error:
        raise VideoError("This file could not be read as a video.") from error
    if info.duration_s > MAX_DURATION_S:
        raise VideoError(
            f"The video is {info.duration_s / 60:.0f} minutes long; please trim it to "
            f"{MAX_DURATION_S / 60:.0f} minutes or less."
        )
    raw_times = frame_times(video)
    if len(raw_times) < 10:
        raise VideoError("The video is too short.")
    span = clip_span(raw_times, start_s)
    times = raw_times[slice(*span)] - raw_times[span[0]]

    stride = pose_stride(info.measured_fps)
    known = times[::stride]
    transient = None
    if info.has_audio:
        offset = float(raw_times[span[0]] - raw_times[0])
        transient = load_transient(video)
        transient = transient[round(offset * SAMPLE_RATE) :][: round(CLIP_S * SAMPLE_RATE)]
        if not is_usable(transient, SAMPLE_RATE):
            transient = None  # then the picture finds the hits
    track = pose.run(
        info, raw_times, stride, transient, SAMPLE_RATE, lambda x: report(POSE_SHARE * x), span
    )
    if np.isnan(track.keypoints).all():
        raise VideoError("No player was found in this video.")

    keypoints = upsample_keypoints(smoothed_keypoints(track, known), known, times)
    session = Session(times, keypoints, info.width)
    clip = Clip(info, raw_times, span[0], times, keypoints)
    estimates = detect_contacts(track, known, transient, SAMPLE_RATE)

    def report_hits(done: float) -> None:
        report(POSE_SHARE + (1 - POSE_SHARE) * done)

    hits = check_hits(clip, estimates, detector, lambda x: report_hits(x / 2))
    ball_pictures = []  # per shot
    for i, (time_s, estimate) in enumerate(zip(hits, estimates, strict=True)):
        report_hits(0.5 + 0.5 * i / len(estimates))
        frame = nearest_frame(times, time_s)
        first, count = window_around(
            frame, times, 1 if estimate.source == "audio" else NO_AUDIO_FACTOR
        )
        images = read_frames(video, raw_times, clip.start + first, count)
        if frame - first >= len(images):
            continue
        found, pictures = find_balls(detector, images, keypoints, times, first)
        encoded = [
            cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1]
            for image in images
        ]
        session.shots.append(Shot(frame, first, encoded, found))
        ball_pictures.append(pictures)
    session.shots = with_ball(session.shots, ball_pictures)
    return session


def with_ball(shots: list[Shot], ball_pictures: list[int]) -> list[Shot]:
    """Leave out swings without a ball: practice swings during which something else made a sound.

    A ball where it is hit, right of the wrist, is enough. A ball flying in or away can be on the
    left; ``ball_pictures`` counts the pictures of each shot with a ball on either side, and one
    alone may be a mistake of the detector (D7, R18). If the ball is missing in most shots, the
    video is too dark or blurred to tell, and all are kept.
    """
    seen = [
        shot
        for shot, pictures in zip(shots, ball_pictures, strict=True)
        if any(shot.found) or pictures >= MIN_BALL_PICTURES
    ]
    return seen if len(seen) >= MIN_BALL_SHARE * len(shots) else shots


def find_balls(
    detector: BallDetector, images: list[np.ndarray], keypoints: np.ndarray, times: np.ndarray,
    first: int,
) -> tuple[list[tuple[float, float] | None], int]:  # fmt: skip
    """The ball being hit in each of the consecutive ``images`` (the first is frame ``first``),
    and the number of images with a ball near the wrist, on either side."""
    looks = [
        detector.look(image, keypoints[f, KP["right_wrist"]], body_frame(keypoints, times, f).torso)
        for f, image in enumerate(images, first)
    ]
    return [ball for ball, _ in looks], sum(near for _, near in looks)


@dataclass(frozen=True)
class Clip:
    """The analyzed part of a video."""

    info: VideoInfo
    raw_times: np.ndarray  # timestamps of all frames of the video
    start: int  # frame of the video where the clip starts
    times: np.ndarray  # of the frames of the clip, from 0
    keypoints: np.ndarray  # one per frame of the clip


def look_at_hit(clip: Clip, time_s: float, peak_s: float, detector: BallDetector) -> Look:
    """Is the ball on the racket in the frames around ``time_s``? ``peak_s`` is the wrist peak."""
    times = clip.times
    step = max(round(clip.info.measured_fps / LOOK_FPS), 1)
    first, stop = np.searchsorted(times, [time_s + LOOK_S[0], time_s + LOOK_S[1]])
    frames = range(int(first), int(stop), step)
    scores = []
    images = iter_window(
        clip.info, clip.raw_times, clip.start + frames.start, len(frames), step
    )  # fmt: skip
    for frame, image in zip(frames, images):  # noqa: B905 (the last frames may be missing)
        body = body_frame(clip.keypoints, times, frame)
        wrist = clip.keypoints[frame, KP["right_wrist"]]
        found = detector.detect(image, wrist, CROP_HALF * body.torso, min_score=0.05)
        scores.append(strike_score(found, wrist, body.hip, body.torso))
    seen = times[list(frames)[: len(scores)]]
    return Look(time_s, seen - time_s, np.array(scores) * wrist_prior(seen - peak_s))


def check_hits(
    clip: Clip,
    estimates: list[ContactEstimate],
    detector: BallDetector,
    report: Callable[[float], None] = lambda _: None,
) -> list[float]:
    """Contact time of each estimate, checked against the picture (``strike.py``).

    With sound, a few shots show whether it is in step with the picture; only if not, all shots are
    looked at and the delay is removed. Without sound the picture gives the time.
    """
    looks: dict[int, Look] = {}

    def look(shots: Iterable[int]) -> list[Look]:
        for i in shots:
            if i not in looks:
                looks[i] = look_at_hit(clip, starts[i], peaks[i], detector)
                report(len(looks) / len(estimates))
        return [looks[i] for i in shots]

    if not estimates:
        return []
    everything = range(len(estimates))
    if estimates[0].source != "audio":
        starts = peaks = [e.time_s for e in estimates]
        return [strike_time(x) for x in look(everything)]
    starts, peaks = [e.impact_s for e in estimates], [e.swing_s for e in estimates]
    spread = np.linspace(0, len(estimates) - 1, min(CHECK_SHOTS, len(estimates))).round()
    if not sound_is_late(look([int(i) for i in spread]), SCENE_GAIN):
        return starts
    looks_at_all = look(everything)
    return corrected_times(looks_at_all) if sound_is_late(looks_at_all, VIDEO_GAIN) else starts
