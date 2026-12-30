import subprocess
from pathlib import Path

import numpy as np

from tennis_contact.audio import (
    CINEMATIC_DELAY_S,
    CINEMATIC_TAG,
    find_peaks,
    is_usable,
    load_audio,
    sound_lag,
    transient_envelope,
)


def test_sound_of_cinematic_exports_is_moved_earlier(tiny_video: Path, tmp_path: Path) -> None:
    cinematic = tmp_path / "cinematic.mov"
    # fmt: off
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(tiny_video), "-c", "copy",
         "-movflags", "use_metadata_tags", "-metadata", f"{CINEMATIC_TAG}=1", str(cinematic)],
        check=True,
    )
    # fmt: on
    assert sound_lag(tiny_video) == 0.0
    assert sound_lag(cinematic) == CINEMATIC_DELAY_S
    plain, moved = load_audio(tiny_video, 48000), load_audio(cinematic, 48000)
    assert np.allclose(moved[:10000], plain[2112:12112], atol=1e-4)


def test_envelope_is_high_only_near_a_click() -> None:
    sr = 1000
    samples = np.zeros(2 * sr, dtype=np.float32)
    samples[1000] = 1.0  # a click at t = 1.0 s
    times = np.arange(0, 2, 0.1)  # 20 "frames"
    env = transient_envelope(samples, sr, times, window_s=0.1)
    assert env.argmax() == 10
    assert env[0] == 0 and env[-1] == 0


def test_find_peaks_returns_isolated_loud_events() -> None:
    rng = np.random.default_rng(0)
    env = rng.uniform(0, 0.05, size=300)
    env[[50, 52, 200]] = [1.0, 0.8, 0.9]  # 52 is too close to 50 and quieter
    assert find_peaks(env, min_gap=10).tolist() == [50, 200]


def test_find_peaks_on_silence_returns_nothing() -> None:
    assert find_peaks(np.zeros(100), min_gap=5).size == 0
    assert find_peaks(np.array([]), min_gap=5).size == 0


def test_sound_is_usable_unless_it_is_empty_or_drowned_in_noise() -> None:
    rate, rng = 8000, np.random.default_rng(0)
    quiet = np.abs(rng.normal(0, 0.001, 20 * rate))
    hits = quiet.copy()
    hits[:: 4 * rate] = 0.1  # one hit every four seconds
    assert is_usable(hits, rate)
    assert not is_usable(np.zeros(20 * rate), rate)
    assert not is_usable(np.maximum(hits, np.abs(rng.normal(0, 0.03, 20 * rate))), rate)
