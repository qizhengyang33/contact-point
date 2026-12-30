"""check_hits: when is the picture asked, and what happens with its answer?"""

import numpy as np
import pytest

import tennis_contact.session as session
from tennis_contact.contact import ContactEstimate
from tennis_contact.strike import Look

OFFSETS = np.arange(-17, 4) / 60


def estimate(time_s: float, source: str = "audio") -> ContactEstimate:
    return ContactEstimate(0, time_s, 0, source, 50.0, time_s, time_s)


@pytest.fixture
def looked(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Every hit is seen ``late`` seconds before the time that is checked."""
    seen = {"late": 0.0, "times": []}

    def look(clip: object, time_s: float, peak_s: float, detector: object) -> Look:
        seen["times"].append(time_s)
        scores = np.exp(-(((OFFSETS + seen["late"]) / 0.015) ** 2))
        return Look(time_s, OFFSETS, scores)

    monkeypatch.setattr(session, "look_at_hit", look)
    return seen


def test_sound_in_step_is_kept_after_a_few_looks(looked: dict) -> None:
    times = [3.0 * i for i in range(20)]
    assert session.check_hits(None, [estimate(t) for t in times], None) == times
    assert len(looked["times"]) == session.CHECK_SHOTS


def test_late_sound_is_corrected_in_every_shot(looked: dict) -> None:
    looked["late"] = 0.14
    times = np.array([3.0 * i for i in range(20)])
    found = session.check_hits(None, [estimate(t) for t in times], None)
    assert found == pytest.approx(times - 0.14, abs=0.01)
    assert sorted(looked["times"]) == list(times)  # each one looked at once


def test_without_sound_the_picture_gives_the_time(looked: dict) -> None:
    looked["late"] = 0.05
    found = session.check_hits(None, [estimate(3.0, "wrist"), estimate(6.0, "wrist")], None)
    assert found == pytest.approx([2.95, 5.95], abs=0.01)


def test_nothing_to_check(looked: dict) -> None:
    assert session.check_hits(None, [], None) == []
