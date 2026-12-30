"""When does the picture show the ball on the racket? It checks, or replaces, the hit sound.

The sound gives the exact moment of the hit only if it is in step with the picture. In files
straight from a phone it is; in videos that were edited, downloaded or sent through an app it can be
0.06-0.18 s late, by the same amount for all shots of a scene (R17). Frames would then be shown long
after the hit.

``strike_score`` rates one frame: is the ball at the racket, an arm's length and a racket away from
the player? One shot alone is unreliable (a ball in front of the racket looks the same as a ball on
it), so ``sound_lag`` adds up neighboring shots: only the right delay puts all of them on a
frame with the ball on the racket. Without usable sound, ``strike_time`` takes the best frame
near the wrist peak of the shot.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from tennis_contact.ball import BALL, RACKET, Detection

LOOK_S = (-0.28, 0.06)  # frames looked at, relative to the contact time to check
LAGS_S = np.arange(-0.03, 0.2501, 0.005)  # delays of the sound that are tried
LAG_SMOOTH = 5  # average over this many delays (25 ms): a hit is visible in about one frame
MIN_LAG_S = 0.03  # smaller ones are not corrected: the sound is more exact than the picture
NEIGHBORS = 5  # shots that share a delay ...
SCENE_S = 30.0  # ... if they are this close in time: compilations change the delay with the scene
VIDEO_WEIGHT = 0.5  # of the mean over all shots, added to the neighbors
MIN_SUPPORT = 0.06  # mean score needed to believe a delay ...
# How much better than no delay it must be. Strict for the video as a whole: late videos reach 16
# to 63, bad pictures of a video in step 6.6 (R17). In a video known to be late, a scene needs less.
VIDEO_GAIN = 8.0
SCENE_GAIN = 1.3
MIN_SHOTS = 3  # fewer say too little about the video
CHECK_SHOTS = 6  # looked at first, spread over the video; if they fit the sound, the others are not

WRIST_PEAK_DELAY_S = 0.05  # the wrist peak comes this much after the hit, plus or minus ...
WRIST_PEAK_SPREAD_S = 0.05  # ... this (D7)
MIN_STRIKE = 0.1  # weaker evidence than this: keep the wrist peak

# In torso lengths, seen from behind (right-hander)
MIN_ARM = 0.4  # wrist right of the hips
RACKET_REACH = (0.3, 1.4)  # wrist to racket center
BALL_REACH = (0.55, 1.4)  # wrist to ball: 0.66-1.25 on our labels (D19)
MIN_BALL_RIGHT = 0.3  # the ball is at least this far right of the wrist
ON_RACKET = 0.25  # distance ball to racket center at which the score has fallen to 1/e


@dataclass(frozen=True)
class Look:
    """Scores of the frames around one shot."""

    time_s: float  # contact time to check
    offsets: np.ndarray  # seconds of each frame after ``time_s``
    scores: np.ndarray  # strike_score times wrist_prior

    def at(self, offsets: np.ndarray) -> np.ndarray:
        return np.interp(offsets, self.offsets, self.scores, left=0.0, right=0.0)


def strike_score(
    detections: Sequence[Detection], wrist: np.ndarray, hip: np.ndarray, torso: float
) -> float:
    """0-1: how much does this frame look like the ball on the racket of the player?"""
    if (wrist[0] - hip[0]) / torso < MIN_ARM:
        return 0.0

    def within(d: Detection, reach: tuple[float, float], right: float) -> bool:
        distance = np.hypot(d.x - wrist[0], d.y - wrist[1]) / torso
        return reach[0] < distance < reach[1] and (d.x - wrist[0]) / torso > right

    rackets = [d for d in detections if d.class_id == RACKET and within(d, RACKET_REACH, 0)]
    balls = [d for d in detections if d.class_id == BALL and within(d, BALL_REACH, MIN_BALL_RIGHT)]
    best = 0.0
    for racket in rackets[:2]:  # best score first
        for ball in balls:
            apart = np.hypot(ball.x - racket.x, ball.y - racket.y) / torso
            sure = min(ball.score / 0.3, 1.0) * min(racket.score / 0.2, 1.0)
            best = max(best, float(np.exp(-((apart / ON_RACKET) ** 2)) * sure))
    return best


def wrist_prior(after_peak_s: np.ndarray) -> np.ndarray:
    """0-1: can the hit be this long after the wrist peak (negative: before)?

    Without it, the ball flying in was taken for the hit in dark, blurred videos (R17).
    """
    return np.exp(-0.5 * ((after_peak_s + WRIST_PEAK_DELAY_S) / WRIST_PEAK_SPREAD_S) ** 2)


def sound_lag(profile: np.ndarray, min_gain: float) -> float:
    """Delay of the sound that puts the shots on the ball best.

    0 unless that is ``min_gain`` times better than no delay. ``profile`` is the mean score of some
    shots for each of ``LAGS_S``.
    """
    smooth = np.convolve(profile, np.ones(LAG_SMOOTH) / LAG_SMOOTH, "same")
    best = int(np.argmax(smooth))
    in_step = smooth[np.abs(LAGS_S) < MIN_LAG_S / 2].max()
    late = LAGS_S[best] >= MIN_LAG_S and smooth[best] >= max(MIN_SUPPORT, min_gain * in_step)
    return float(LAGS_S[best]) if late else 0.0


def sound_is_late(looks: Sequence[Look], min_gain: float) -> bool:
    return len(looks) >= MIN_SHOTS and sound_lag(profiles(looks).mean(0), min_gain) > 0


def profiles(looks: Sequence[Look]) -> np.ndarray:
    """One row per shot: its score for each of ``LAGS_S``."""
    return np.array([look.at(-LAGS_S) for look in looks])


def corrected_times(looks: Sequence[Look]) -> list[float]:
    """Contact times with the delay of the sound removed.

    Each shot is judged with its neighbors, and with half the weight by the whole video.
    """
    times = np.array([look.time_s for look in looks])
    rows = profiles(looks)
    corrected = []
    for time_s in times:
        nearest = np.argsort(np.abs(times - time_s), kind="stable")[:NEIGHBORS]
        scene = nearest[np.abs(times[nearest] - time_s) <= SCENE_S]
        profile = (rows[scene].mean(0) + VIDEO_WEIGHT * rows.mean(0)) / (1 + VIDEO_WEIGHT)
        corrected.append(float(time_s) - sound_lag(profile, SCENE_GAIN))
    return corrected


def strike_time(look: Look) -> float:
    """Contact time of a shot without sound; ``look`` is around the wrist peak."""
    if not len(look.scores) or look.scores.max() < MIN_STRIKE:
        return look.time_s
    return look.time_s + float(look.offsets[int(np.argmax(look.scores))])
