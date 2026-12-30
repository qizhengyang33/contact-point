"""Audio loading and a simple per-frame "hit loudness" signal.

A ball-on-strings impact is a short, sharp sound. Taking the first difference of the
waveform acts as a crude high-pass filter: it boosts sharp transients (impacts) relative to
slow, low-frequency sounds (wind, footsteps, voices). For each video frame we keep the
largest transient in a window around that frame's timestamp.
"""

import json
import subprocess
from pathlib import Path

import numpy as np

DEFAULT_SAMPLE_RATE = 22050

# iPhone videos exported from Cinematic mode have their sound this much too late. The value is
# the silence every AAC encoder puts at the start (2112 samples at 48 kHz); the exported sound was
# encoded twice, so it is probably left in once. Checked by eye on 14 hits (D7).
CINEMATIC_TAG = "com.apple.quicktime.cinematic-video-intent"
CINEMATIC_DELAY_S = 2112 / 48000

SILENCE = 0.003  # loudest transient below this: the sound track is empty
CLEAR_RATIO = 10.0  # a sound stands out if it is this much louder than the median of its second
MIN_CLEAR_SECONDS = 0.1  # share of seconds with such a sound; our videos have at least 0.59 (R17)


def sound_lag(path: Path) -> float:
    """Seconds by which the sound of this file is known to be late against the picture."""
    # fmt: off
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format_tags", "-of", "json", str(path)]
    # fmt: on
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    tags = json.loads(out).get("format", {}).get("tags", {})
    return CINEMATIC_DELAY_S if tags.get(CINEMATIC_TAG) == "1" else 0.0


def load_audio(path: Path, sample_rate: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
    """Decode the first audio track to mono float32 samples in [-1, 1].

    Sample 0 belongs to the first video frame; a known lag of the sound is cut off.
    """
    # fmt: off
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(path),
        "-map", "0:a:0", "-ac", "1", "-ar", str(sample_rate),
        "-f", "f32le", "-",
    ]
    # fmt: on
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32)[round(sound_lag(path) * sample_rate) :]


def transient_envelope(
    samples: np.ndarray, sample_rate: int, times_s: np.ndarray, window_s: float
) -> np.ndarray:
    """Max absolute first difference of the waveform in a window centered on each time.

    Args:
        samples: mono waveform.
        sample_rate: samples per second.
        times_s: one timestamp per video frame (seconds, relative to the audio start).
        window_s: window width, typically one frame duration.
    """
    transient = np.abs(np.diff(samples, prepend=samples[:1]))
    half = max(int(window_s * sample_rate / 2), 1)
    centers = np.round(times_s * sample_rate).astype(int)
    envelope = np.zeros(len(times_s), dtype=np.float32)
    for i, c in enumerate(centers):
        lo, hi = max(c - half, 0), min(c + half, len(transient))
        if lo < hi:
            envelope[i] = transient[lo:hi].max()
    return envelope


def find_peaks(envelope: np.ndarray, min_gap: int, threshold_mads: float = 8.0) -> np.ndarray:
    """Indices of loud, isolated peaks in ``envelope``.

    A peak must be (1) the maximum within ``min_gap`` samples on each side and
    (2) above ``median + threshold_mads * MAD``, a robust threshold that adapts to the
    background noise level of each recording.
    """
    if len(envelope) == 0:
        return np.array([], dtype=int)
    median = np.median(envelope)
    mad = np.median(np.abs(envelope - median)) + 1e-9
    threshold = median + threshold_mads * mad

    peaks = []
    for i in np.flatnonzero(envelope > threshold):
        lo, hi = max(i - min_gap, 0), min(i + min_gap + 1, len(envelope))
        if envelope[i] == envelope[lo:hi].max() and (not peaks or i - peaks[-1] > min_gap):
            peaks.append(int(i))
    return np.asarray(peaks, dtype=int)


def is_usable(transient: np.ndarray, sample_rate: int) -> bool:
    """Can hits be heard at all? False for an empty sound track and for steady loud noise.

    On a court something stands out in most seconds: a hit, a bounce, a voice, a step.
    """
    if not len(transient) or transient.max() < SILENCE:
        return False
    whole = len(transient) // sample_rate * sample_rate
    if not whole:
        return True
    seconds = transient[:whole].reshape(-1, sample_rate)
    clear = seconds.max(axis=1) >= CLEAR_RATIO * np.median(seconds, axis=1)
    return bool(clear.mean() >= MIN_CLEAR_SECONDS)
