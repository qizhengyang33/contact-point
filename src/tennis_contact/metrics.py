"""Contact-point metrics in body units (D6).

At the contact frame, a point P (the right wrist, or the ball when it was clicked) is
measured relative to the hitter's body, seen from behind:

    lateral = (P_x - hip_x) / torso      small: too close to the body; large: too far
    height  = (hip_y - P_y) / torso      0 at hip level, about 1 at shoulder level

hip = midpoint of the hips, torso = distance from the shoulder midpoint to the hip midpoint.
Image x grows to the right (the player's right from behind) and y grows downward.

Smoothing. Keypoints jitter by a few pixels from frame to frame. The body reference (hips,
shoulders) moves slowly, so it is smoothed with ``BODY_SMOOTH_S``. The wrist moves fast near
contact (about 0.3 torso lengths per frame at 30 fps), so it gets only ``WRIST_SMOOTH_S``,
which is a no-op at 30 fps. The torso length is the median over ``TORSO_WINDOW_S`` around
contact, because it shrinks in single frames when the trunk leans or rotates, while the
camera distance changes only slowly.

Sub-frame timing (M3b). The impact happens between two frames. At 30 fps the wrist moves
~0.35 torso lengths per frame near contact, more than the spread between a player's
contacts, so the nearest frame is not good enough. When the impact time is known from the
audio (~3 ms precision, D7), all keypoints are linearly interpolated to that time.
"""

from dataclasses import dataclass

import numpy as np

from tennis_contact.contact import fill_gaps, gaussian_smooth
from tennis_contact.pose import KP, PoseTrack

BODY_SMOOTH_S = 0.03
WRIST_SMOOTH_S = 0.01
TORSO_WINDOW_S = 0.5  # seconds on each side of the contact
SENSITIVITY_OFFSETS = (-2, -1, 1, 2)  # frames


@dataclass(frozen=True)
class BodyFrame:
    """Body reference at one frame, in pixels."""

    hip: np.ndarray  # (2,) midpoint of the hips
    shoulder: np.ndarray  # (2,) midpoint of the shoulders
    torso: float  # torso length used as the unit


@dataclass(frozen=True)
class ContactPoint:
    lateral: float
    height: float


def smoothed_keypoints(track: PoseTrack, times: np.ndarray) -> np.ndarray:
    """(n, 17, 2) keypoints with gaps filled; body smoothed more than the right wrist."""
    n = track.num_frames
    flat = fill_gaps(track.keypoints.reshape(n, -1), times)
    body = gaussian_smooth(flat, times, BODY_SMOOTH_S).reshape(n, 17, 2)
    wrist = gaussian_smooth(flat, times, WRIST_SMOOTH_S).reshape(n, 17, 2)
    body[:, KP["right_wrist"]] = wrist[:, KP["right_wrist"]]
    return body


def body_frame(keypoints: np.ndarray, times: np.ndarray, frame: int) -> BodyFrame:
    """Hip and shoulder midpoints at ``frame``; torso length as a median around it."""
    hips = keypoints[:, [KP["left_hip"], KP["right_hip"]]].mean(axis=1)
    shoulders = keypoints[:, [KP["left_shoulder"], KP["right_shoulder"]]].mean(axis=1)
    near = np.abs(times - times[frame]) <= TORSO_WINDOW_S
    torso = float(np.median(np.linalg.norm(shoulders[near] - hips[near], axis=1)))
    return BodyFrame(hips[frame], shoulders[frame], torso)


def contact_point(point: np.ndarray, body: BodyFrame) -> ContactPoint:
    """Lateral offset and height of ``point`` (pixels) in torso lengths from the hip."""
    return ContactPoint(
        lateral=float((point[0] - body.hip[0]) / body.torso),
        height=float((body.hip[1] - point[1]) / body.torso),
    )


def wrist_contact_point(keypoints: np.ndarray, times: np.ndarray, frame: int) -> ContactPoint:
    return contact_point(keypoints[frame, KP["right_wrist"]], body_frame(keypoints, times, frame))


def wrist_sensitivity(keypoints: np.ndarray, times: np.ndarray, frame: int) -> dict[int, float]:
    """How far the wrist contact point moves (torso lengths) if the contact frame is off by
    -2..+2 frames. Large values mean the metric depends strongly on getting the frame right.
    """
    base = wrist_contact_point(keypoints, times, frame)
    shifts = {}
    for offset in SENSITIVITY_OFFSETS:
        other = frame + offset
        if 0 <= other < len(keypoints):
            p = wrist_contact_point(keypoints, times, other)
            shifts[offset] = float(np.hypot(p.lateral - base.lateral, p.height - base.height))
    return shifts


def interpolate_at(values: np.ndarray, times: np.ndarray, t: float) -> np.ndarray:
    """Per-frame ``values`` (n, ...) linearly interpolated at time ``t`` (clamped)."""
    i = int(np.clip(np.searchsorted(times, t), 1, len(times) - 1))
    w = float(np.clip((t - times[i - 1]) / (times[i] - times[i - 1]), 0.0, 1.0))
    return (1 - w) * values[i - 1] + w * values[i]


def wrist_contact_point_at(keypoints: np.ndarray, times: np.ndarray, t: float) -> ContactPoint:
    """Wrist contact point at the exact impact time ``t``, between frames."""
    kp = interpolate_at(keypoints, times, t)
    nearest = int(np.argmin(np.abs(times - t)))
    body = BodyFrame(
        hip=kp[[KP["left_hip"], KP["right_hip"]]].mean(axis=0),
        shoulder=kp[[KP["left_shoulder"], KP["right_shoulder"]]].mean(axis=0),
        torso=body_frame(keypoints, times, nearest).torso,
    )
    return contact_point(kp[KP["right_wrist"]], body)
