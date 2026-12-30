"""Automatic contact-frame detection: wrist speed finds the swing, audio finds the hit.

Two stages (D7, updated in M2):

1. Swing: the right wrist's image speed, in torso lengths per second, has one large peak
   per forehand. Only *upward* wrist motion counts: a forehand swings low to high, while
   lowering the racket after the finish is often even faster but moves the wrist down.
   Upward speed peaks above ``min_speed`` and at least ``min_gap_s`` apart are swings.
   Only swings that start with the wrist on the right of the body count: seen from behind,
   that is a right-hander's forehand. Backhands start on the left, and in the split step
   (when the opponent hits) the hands are in front of the body.
   On its own this peak is a poor contact estimate: it comes 50-90 ms *after* contact,
   because near contact the wrist moves mostly toward the net, i.e. along the camera axis,
   and its image speed peaks only in the follow-through.
2. Hit: the loudest audio transient in a short window around the wrist peak. Restricting
   the search to that window removes most sounds from other courts. The sound reaches the
   camera ``sound_delay_s`` after the impact (about 13 ms for a camera ~4.5 m away).

A swing is dropped if the hitter is not clearly in view (``in_view``), if the wrist does not move
to the left afterwards (``swings_across``: it was a backswing), or if it has no clear hit sound:
it is a practice swing, a toss or another arm movement, not a contact. Only when the video has no
audio at all is the wrist peak returned as the estimate, marked as such.

``swing_windows`` uses the same rules with a wider sound window on the track of a small, less exact
pose model, to choose the parts of the video worth a large model (``two_stage.py``).
"""

from dataclasses import dataclass

import numpy as np

from tennis_contact.pose import KP, PoseTrack

SPEED_SMOOTH_S = 0.01  # Gaussian sigma for wrist positions before differentiating
MIN_SWING_SPEED = 5.0  # torso lengths per second
MIN_SWING_GAP_S = 1.0
FOREHAND_SIDE = 0.6  # the wrist was this far right of the hips (torso lengths) ...
FOREHAND_SIDE_WINDOW_S = 0.25  # ... at some time in the last ... seconds before the wrist peak
MIN_CROSSING = 0.4  # the wrist then moves at least this far left (torso lengths) ...
CROSSING_WINDOW_S = 0.3  # ... within this time after the wrist peak
VIEW_WINDOW_S = 0.2  # around the swing, the hitter must be ...
MIN_BODY_SCORE = 0.5  # ... detected with this confidence (shoulders and hips)
MIN_RELATIVE_TORSO = 0.4  # ... and not much smaller than usual: then it is the opponent
AUDIO_WINDOW_S = (-0.15, 0.15)  # search window for the hit, relative to the wrist peak
SOUND_DELAY_S = 0.013  # sound travel time to the camera (~4.5 m)
MIN_AUDIO_RATIO = 10.0  # hit transient vs median transient in the window; below: no hit
# The small pose model sometimes puts the wrist peak up to 0.35 s late (a jump in the
# follow-through, R14), so the hit is searched farther back, and the large model gets the time from
# before the real peak (0.35 s + FOREHAND_SIDE_WINDOW_S) to after the follow-through.
ROUGH_AUDIO_WINDOW_S = (-0.4, 0.15)
PRECISE_WINDOW_S = (-0.7, 0.5)  # relative to the wrist peak of the small model


@dataclass(frozen=True)
class ContactEstimate:
    frame: int
    time_s: float  # from the first frame
    swing_frame: int  # frame of the wrist-speed peak
    source: str  # "audio" or "wrist"
    audio_ratio: float  # loudest / median transient in the window (0 without audio)
    impact_s: float = float("nan")  # exact impact time from the audio, between frames
    swing_s: float = float("nan")  # time of the wrist-speed peak


def torso_length(track: PoseTrack) -> float:
    """Median distance from shoulder midpoint to hip midpoint, in pixels (D6)."""
    kp = track.keypoints
    shoulders = kp[:, [KP["left_shoulder"], KP["right_shoulder"]]].mean(axis=1)
    hips = kp[:, [KP["left_hip"], KP["right_hip"]]].mean(axis=1)
    return float(np.nanmedian(np.linalg.norm(shoulders - hips, axis=1)))


def fill_gaps(values: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Linearly interpolate NaN rows of a (n, d) array over time."""
    out = values.copy()
    for j in range(values.shape[1]):
        valid = ~np.isnan(values[:, j])
        if valid.any():
            out[:, j] = np.interp(times, times[valid], values[valid, j])
    return out


def gaussian_smooth(values: np.ndarray, times: np.ndarray, sigma_s: float) -> np.ndarray:
    """Smooth each column of ``values`` with a Gaussian of ``sigma_s`` seconds.

    The kernel is built in frames from the median frame step; below half a frame of sigma
    (30 fps with 10 ms) there is nothing to smooth and the input is returned.
    """
    sigma = sigma_s / float(np.median(np.diff(times)))
    if sigma < 0.5:
        return values
    radius = int(3 * sigma)
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(values, ((radius, radius), (0, 0)), mode="edge")
    return np.stack(
        [np.convolve(padded[:, j], kernel, mode="valid") for j in range(values.shape[1])], 1
    )


def wrist_velocity(track: PoseTrack, times: np.ndarray) -> np.ndarray:
    """Right-wrist velocity (n, 2) in torso lengths per second, using real timestamps.

    Timestamps, not a frame rate, so variable-frame-rate video (self_feed6) is handled.
    """
    wrist = fill_gaps(track.keypoints[:, KP["right_wrist"]], times) / torso_length(track)
    return np.gradient(gaussian_smooth(wrist, times, SPEED_SMOOTH_S), times, axis=0)


def wrist_lateral(track: PoseTrack, times: np.ndarray) -> np.ndarray:
    """Per frame: how far the right wrist is right of the hips, in torso lengths."""
    kp = fill_gaps(track.keypoints.reshape(track.num_frames, -1), times).reshape(-1, 17, 2)
    hips = kp[:, [KP["left_hip"], KP["right_hip"]]].mean(axis=1)
    shoulders = kp[:, [KP["left_shoulder"], KP["right_shoulder"]]].mean(axis=1)
    torso = np.linalg.norm(shoulders - hips, axis=1)
    return (kp[:, KP["right_wrist"], 0] - hips[:, 0]) / np.maximum(torso, 1e-6)


def forehand_side(lateral: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Per frame: was the right wrist clearly right of the hips just before (bool)?"""
    right = lateral >= FOREHAND_SIDE
    first = np.searchsorted(times, times - FOREHAND_SIDE_WINDOW_S)
    count = np.concatenate([[0], np.cumsum(right)])  # frames on the right before each index
    return count[1:] > count[first]


def swings_across(lateral: np.ndarray, times: np.ndarray, swing: int) -> bool:
    """Does the wrist move from right to left around the frame ``swing``, as in a forehand?

    False when the racket is only taken back while running to a ball. Together with the sound of
    the opponent's hit that looked like a contact.
    """
    before = (times >= times[swing] - FOREHAND_SIDE_WINDOW_S) & (times <= times[swing])
    after = (times >= times[swing]) & (times <= times[swing] + CROSSING_WINDOW_S)
    return bool(lateral[before].max() - lateral[after].min() >= MIN_CROSSING)


def in_view(track: PoseTrack, times: np.ndarray, swing: int) -> bool:
    """Is the hitter clearly visible around the frame ``swing``?

    False when the hitter has left the picture and the tracker holds on to the far opponent, a
    person walking past the camera, or nothing at all.
    """
    near = np.abs(times - times[swing]) <= VIEW_WINDOW_S
    joints = [KP[f"{side}_{part}"] for side in ("left", "right") for part in ("shoulder", "hip")]
    if np.min(np.mean(track.scores[near][:, joints], axis=1)) < MIN_BODY_SCORE:
        return False
    part = PoseTrack(track.keypoints[near], track.scores[near], track.boxes[near], track.fps)
    return torso_length(part) >= MIN_RELATIVE_TORSO * torso_length(track)


def detect_swings(
    velocity: np.ndarray,
    times: np.ndarray,
    allowed: np.ndarray | None = None,
    min_speed: float = MIN_SWING_SPEED,
    min_gap_s: float = MIN_SWING_GAP_S,
) -> np.ndarray:
    """Frames of forehand wrist-speed peaks.

    Speed counts only while the wrist moves up in the image (y decreasing). A frame is a
    swing peak if that speed is above ``min_speed`` and the highest within ``min_gap_s`` on
    each side. Without the upward condition, lowering the racket ~0.5 s after the finish
    (often faster than the swing in image space) hid most forehands. Frames where ``allowed``
    is False do not count at all, so they cannot hide a swing next to them either.
    """
    speed = np.where(velocity[:, 1] < 0, np.linalg.norm(velocity, axis=1), 0.0)
    if allowed is not None:
        speed = np.where(allowed, speed, 0.0)
    peaks: list[int] = []
    for i in np.flatnonzero(speed > min_speed):
        lo = np.searchsorted(times, times[i] - min_gap_s)
        hi = np.searchsorted(times, times[i] + min_gap_s, side="right")
        is_peak = speed[i] == speed[lo:hi].max()
        is_new = not peaks or times[i] - times[peaks[-1]] > min_gap_s  # ties
        if is_peak and is_new:
            peaks.append(int(i))
    return np.asarray(peaks, dtype=int)


def hit_time_from_audio(
    transient: np.ndarray,
    sample_rate: int,
    swing_time_s: float,
    window_s: tuple[float, float] = AUDIO_WINDOW_S,
) -> tuple[float, float]:
    """Time of the loudest transient near ``swing_time_s``, and how much it stands out.

    ``transient`` is the absolute first difference of the waveform (see ``audio.py``);
    sample 0 is at time 0. Returns (time in seconds, loudest / median transient).
    """
    lo = max(int((swing_time_s + window_s[0]) * sample_rate), 0)
    hi = min(int((swing_time_s + window_s[1]) * sample_rate), len(transient))
    if hi - lo < 2:
        return swing_time_s, 0.0
    segment = transient[lo:hi]
    k = int(np.argmax(segment))
    return (lo + k) / sample_rate, float(segment[k] / (np.median(segment) + 1e-9))


def nearest_frame(times: np.ndarray, t: float) -> int:
    return int(np.argmin(np.abs(times - t)))


def swing_windows(
    track: PoseTrack, times: np.ndarray, transient: np.ndarray | None, sample_rate: int
) -> np.ndarray:
    """Bool mask of the frames around everything that may be a forehand in a rough ``track``.

    Looser than ``detect_contacts``: a candidate too many costs time, a missing one is a missed
    forehand.
    """
    allowed = forehand_side(wrist_lateral(track, times), times)
    mask = np.zeros(track.num_frames, bool)
    for swing in detect_swings(wrist_velocity(track, times), times, allowed):
        t = float(times[swing])
        if not in_view(track, times, swing):
            continue
        if transient is not None:
            _, ratio = hit_time_from_audio(transient, sample_rate, t, ROUGH_AUDIO_WINDOW_S)
            if ratio < MIN_AUDIO_RATIO:
                continue
        mask |= (times >= t + PRECISE_WINDOW_S[0]) & (times <= t + PRECISE_WINDOW_S[1])
    return mask


def detect_contacts(
    track: PoseTrack,
    times: np.ndarray,
    transient: np.ndarray | None,
    sample_rate: int,
    sound_delay_s: float = SOUND_DELAY_S,
    min_audio_ratio: float = MIN_AUDIO_RATIO,
) -> list[ContactEstimate]:
    """One contact estimate per forehand swing that hit the ball.

    ``times`` are frame timestamps from the first frame; the audio is assumed to start at
    the same instant (true for the iPhone files checked so far). In a two-stage track only the
    ``precise`` frames can be a swing.
    """
    velocity = wrist_velocity(track, times)
    lateral = wrist_lateral(track, times)
    allowed = forehand_side(lateral, times)
    if track.precise is not None:
        allowed &= track.precise
    estimates = []
    for swing in detect_swings(velocity, times, allowed):
        if not in_view(track, times, swing) or not swings_across(lateral, times, swing):
            continue
        t_swing = float(times[swing])
        if transient is None:
            t, source, ratio = t_swing, "wrist", 0.0
        else:
            hit, ratio = hit_time_from_audio(transient, sample_rate, t_swing)
            if ratio < min_audio_ratio:
                continue  # swing without a hit
            t, source = hit - sound_delay_s, "audio"
        frame = nearest_frame(times, t)
        estimates.append(
            ContactEstimate(frame, float(times[frame]), int(swing), source, ratio, t, t_swing)
        )
    return estimates


LABEL_AUDIO_WINDOW_S = (-0.05, 0.08)  # around a labeled frame: label error + sound delay


def impact_time_near(
    transient: np.ndarray,
    sample_rate: int,
    time_s: float,
    sound_delay_s: float = SOUND_DELAY_S,
    min_audio_ratio: float = MIN_AUDIO_RATIO,
) -> float | None:
    """Exact impact time near a manually labeled contact at ``time_s``, from the audio.

    The window is narrow because the label is already within a frame or two of the hit.
    Returns None if no clear hit sound is found there.
    """
    hit, ratio = hit_time_from_audio(transient, sample_rate, time_s, LABEL_AUDIO_WINDOW_S)
    return hit - sound_delay_s if ratio >= min_audio_ratio else None


@dataclass(frozen=True)
class Match:
    label_frame: int
    label_time_s: float
    estimate: ContactEstimate | None  # None: the swing was missed

    @property
    def error_s(self) -> float:
        """Estimated minus labeled time (positive: estimate too late). NaN if missed."""
        return np.nan if self.estimate is None else self.estimate.time_s - self.label_time_s


def match_to_labels(
    estimates: list[ContactEstimate],
    label_frames: list[int],
    times: np.ndarray,
    max_distance_s: float = 0.15,
) -> tuple[list[Match], list[ContactEstimate]]:
    """Pair each label with the nearest unused estimate within ``max_distance_s``.

    Returns the matches (one per label, estimate None if missed) and the estimates that
    matched no label (false detections, or forehands that were not labeled).
    """
    unused = list(estimates)
    matches = []
    for frame in sorted(label_frames):
        t = float(times[frame])
        best = min(unused, key=lambda e: abs(e.time_s - t), default=None)
        if best is not None and abs(best.time_s - t) <= max_distance_s:
            unused.remove(best)
            matches.append(Match(frame, t, best))
        else:
            matches.append(Match(frame, t, None))
    return matches, unused
