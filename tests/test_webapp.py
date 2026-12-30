import re
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("gradio")

import tennis_contact.webapp as webapp  # noqa: E402
from tennis_contact.feedback import Assessment, AxisResult, Reference  # noqa: E402
from tennis_contact.session import Session, Shot  # noqa: E402
from tennis_contact.webapp import (  # noqa: E402
    around_view,
    clip_text,
    clock,
    needs_clip,
    progress_html,
    scales_html,
    visitor,
)


def test_clock_shows_minutes_and_seconds() -> None:
    assert [clock(t) for t in (0, 9.9, 65.2, 120)] == ["0:00", "0:09", "1:05", "2:00"]


def test_progress_shows_the_time_the_counts_and_one_dot_per_forehand() -> None:
    times = np.arange(101) * 0.9997  # the last frame starts just before 100 s
    shots = [Shot(frame, frame, [np.zeros(1)], [None]) for frame in (10, 25, 80)]
    shots[0].counted, shots[1].counted = True, False
    html = progress_html(Session(times, np.zeros((101, 17, 2)), 1920, shots), 2)
    assert "<b>1:19</b> of 1:40" in html
    assert "1 confirmed · 1 skipped · 1 left" in html
    assert re.findall(r'<i class="([^"]+)" style="left:([\d.]+)%"', html) == [
        ("confirmed", "10.0"),
        ("skipped", "25.0"),
        ("open current", "80.0"),
    ]
    assert 'title="Forehand 2, 0:24, skipped"' in html


def test_result_says_how_many_forehands_were_filmed_at_an_angle() -> None:
    reference = Reference({}, {"height": np.array([0.1, 0.2])}, ["A", "B"])
    height = AxisResult("height", 0.1, 40, "typical", False)
    both = {"height": height, "lateral": AxisResult("lateral", 2.0, 50, "typical", False)}
    some = scales_html(Assessment(both, "", 0, 12, 0, 9), reference)
    assert "3 of your forehands were too far" in some and "Distance from body" in some
    none = scales_html(Assessment({"height": height}, "", 0, 12, 0, 0), reference)
    assert "12 of your forehands were too far" in none and "Distance from body" not in none
    assert "too far to the side" not in scales_html(Assessment(both, "", 0, 12, 0, 12), reference)


def test_visitor_is_the_address_added_by_the_proxy_not_a_made_up_one() -> None:
    client = SimpleNamespace(host="10.0.0.1")
    for header, address in ({"x-forwarded-for": "1.1.1.1, 2.2.2.2"}, "2.2.2.2"), ({}, "10.0.0.1"):
        assert visitor(SimpleNamespace(headers=header, client=client)) == address


def test_own_video_waits_behind_a_button_while_the_example_is_shown() -> None:
    def button(showing: str, own_status: str) -> str | None:
        update = around_view(showing, own_status)[1]
        return update["value"] if update["visible"] else None

    assert button("example", "") is None  # nothing uploaded
    assert "not ready yet" in button("example", "running")
    assert "is ready" in button("example", "ready")
    assert "could not be analyzed" in button("example", "failed")
    assert button("upload", "running") is None  # the progress is on this step
    assert "is ready" in button("upload", "ready")
    assert button("own", "ready") is None


def test_only_the_example_is_marked_as_an_example() -> None:
    assert [around_view(s, "ready")[0]["visible"] for s in ("example", "upload", "own")] == [
        True,
        False,
        False,
    ]


def test_result_of_the_example_names_the_pro_instead_of_the_user() -> None:
    reference = Reference({}, {"height": np.array([0.1, 0.2])}, ["A", "B"])
    height = AxisResult("height", 0.1, 40, "typical", False)
    html = scales_html(Assessment({"height": height}, "", 0, 4, 1, 2), reference, "Djokovic")
    assert "1 of Djokovic's 4 forehands" in html and "Based on 4 of Djokovic's forehands" in html
    assert "your" not in html


def test_only_a_long_video_needs_a_choice() -> None:
    assert [needs_clip(x) for x in (None, 20, 120.4, 122, 1800, 1801)] == [
        False,
        False,
        False,
        True,
        True,
        False,  # refused by the analysis with a message
    ]


def test_bar_covers_two_minutes_of_the_video() -> None:
    html = clip_text(240)
    assert "--clip-share: 50.0%" in html and "0:00 – 2:00</b> of 4:00" in html


def test_analysis_reports_its_stage(monkeypatch: pytest.MonkeyPatch) -> None:
    def analyze(
        video: Path, pose: object, detector: object, report: Callable, start: float
    ) -> object:
        for done in np.array([0.1, 0.8, 1.0]):  # numpy numbers, as in the real analysis
            report(done)
        return SimpleNamespace(shots=["a shot"])

    monkeypatch.setattr(webapp, "analyze", analyze)
    monkeypatch.setattr(webapp, "models", lambda: (None, None))
    shown = []
    progress = lambda done, desc: shown.append(desc)  # noqa: E731
    webapp.find_forehands("video.mp4", 0.0, progress)
    assert shown[1:] == ["Following your body", "Finding the hits", "Finding the hits"]
