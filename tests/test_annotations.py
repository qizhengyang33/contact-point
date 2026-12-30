import math
from pathlib import Path

import pytest

from tennis_contact.annotations import (
    BallPoint,
    ContactLabel,
    load_ball_points,
    load_labels,
    merge_adjacent,
    remove_nearest,
    save_ball_points,
    save_labels,
    set_ball_point,
    set_label,
)


def test_save_then_load_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "contacts.csv"
    labels = [ContactLabel("b.mov", 5, 0.1667, "far"), ContactLabel("a.mov", 9, 0.3, "good")]
    save_labels(path, labels)
    loaded = load_labels(path)
    assert [(lb.video, lb.frame, lb.tag) for lb in loaded] == [
        ("a.mov", 9, "good"),
        ("b.mov", 5, "far"),
    ]


def test_missing_file_means_no_labels(tmp_path: Path) -> None:
    assert load_labels(tmp_path / "nope.csv") == []


def test_unknown_tag_is_rejected() -> None:
    with pytest.raises(ValueError):
        ContactLabel("a.mov", 1, 0.0, "late")


def test_set_label_replaces_same_frame() -> None:
    labels = [ContactLabel("a.mov", 10, 0.3, "good")]
    labels = set_label(labels, ContactLabel("a.mov", 10, 0.3, "close"))
    assert [lb.tag for lb in labels] == ["close"]


def test_remove_nearest_only_within_distance() -> None:
    labels = [ContactLabel("a.mov", 10, 0.3, "good"), ContactLabel("a.mov", 40, 1.3, "far")]
    assert len(remove_nearest(labels, "a.mov", 25, max_distance=5)) == 2
    remaining = remove_nearest(labels, "a.mov", 37, max_distance=5)
    assert [lb.frame for lb in remaining] == [10]


def test_merge_adjacent_keeps_earliest_frame_per_contact() -> None:
    labels = [
        ContactLabel("a.mov", 162, 5.400, "good"),
        ContactLabel("a.mov", 161, 5.367, "good"),
        ContactLabel("a.mov", 205, 6.833, "good"),
        ContactLabel("b.mov", 162, 5.400, "good"),
    ]
    merged = merge_adjacent(labels)
    assert [(lb.video, lb.frame) for lb in merged] == [
        ("a.mov", 161),
        ("a.mov", 205),
        ("b.mov", 162),
    ]


def test_ball_points_round_trip_including_not_visible(tmp_path: Path) -> None:
    path = tmp_path / "ball_points.csv"
    points = [BallPoint("a.mov", 9, 812.5, 403.0), BallPoint("a.mov", 3, math.nan, math.nan)]
    save_ball_points(path, points)
    loaded = load_ball_points(path)
    assert [(p.frame, p.visible) for p in loaded] == [(3, False), (9, True)]
    assert (loaded[1].x, loaded[1].y) == (812.5, 403.0)
    assert load_ball_points(tmp_path / "missing.csv") == []


def test_set_ball_point_replaces_same_frame() -> None:
    points = [BallPoint("a.mov", 9, 1.0, 2.0), BallPoint("b.mov", 9, 5.0, 6.0)]
    points = set_ball_point(points, BallPoint("a.mov", 9, 3.0, 4.0))
    assert sorted((p.video, p.x) for p in points) == [("a.mov", 3.0), ("b.mov", 5.0)]
