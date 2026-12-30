from pathlib import Path

import numpy as np
import pytest

from tennis_contact.reference import (
    clip_for,
    drop_sparse_players,
    find_duplicates,
    load_clips,
    percentile_rank,
    percentile_summary,
    player_bootstrap_interval,
    player_weights,
    weighted_percentile,
)


def test_load_clips_and_find_the_clip_of_a_frame(tmp_path: Path) -> None:
    path = tmp_path / "pro_clips.csv"
    path.write_text(
        "video,start_frame,end_frame,player,camera,use,note\n"
        "a.mp4,0,100,P1,rear,1,\n"
        "a.mp4,100,200,P2,rear_high,0,D15: elevated camera\n"
    )
    clips = load_clips(path)
    assert clips[0].use and not clips[1].use
    assert clips[1].note == "D15: elevated camera"
    assert clip_for(clips, "a.mp4", 99).player == "P1"
    assert clip_for(clips, "a.mp4", 100).player == "P2"  # end_frame is exclusive
    assert clip_for(clips, "a.mp4", 200) is None
    assert clip_for(clips, "b.mp4", 5) is None


def _video_of_shots(shots: dict[range, int]) -> dict[int, np.ndarray]:
    """Frames whose thumbnails are random images, one image per shot (repeats share one)."""
    rng = np.random.default_rng(0)
    images = {seed: rng.uniform(0, 255, (9, 16)) for seed in set(shots.values())}
    return {i: images[seed] for frames, seed in shots.items() for i in frames}


def test_find_duplicates_maps_repeats_to_the_first_occurrence() -> None:
    # Shot 1 appears at frames 0-19 and again at 100-119, labeled one frame later the second
    # time; shot 2 at 50-69 appears only once.
    frames = _video_of_shots({range(0, 20): 1, range(50, 70): 2, range(100, 120): 1})
    result = find_duplicates([10, 60, 111], frames.__getitem__, max_shift=2)
    assert result == {111: 10}


def test_find_duplicates_groups_three_copies_under_the_earliest() -> None:
    frames = _video_of_shots({range(0, 10): 1, range(20, 30): 1, range(40, 50): 1})
    assert find_duplicates([45, 5, 25], frames.__getitem__, max_shift=1) == {25: 5, 45: 5}


def test_percentile_summary_and_rank() -> None:
    summary = percentile_summary([1, 2, 3, 4, 5])
    assert summary["n"] == 5
    assert summary["p50"] == 3
    # each value sits at the middle of its 1/5 share: 1 at 10%, 2 at 30%
    assert summary["p25"] == pytest.approx(1.75)
    assert summary["p10"] == 1 and summary["p90"] == 5
    assert percentile_rank(3.0, [1, 2, 3, 4, 5]) == pytest.approx(50.0)
    assert percentile_rank(10.0, [1, 2, 3]) == 100.0


def test_player_bootstrap_interval_collapses_when_players_agree() -> None:
    same = [[1.0, 1.0], [1.0, 1.0, 1.0]]
    assert player_bootstrap_interval(same, 90, n_boot=50) == (1.0, 1.0)


def test_player_bootstrap_interval_is_wide_when_players_differ() -> None:
    lo, hi = player_bootstrap_interval([[0.0] * 5, [1.0] * 5], 50, n_boot=500)
    assert lo == 0.0 and hi == 1.0


def test_player_weights_make_each_player_count_the_same() -> None:
    weights = player_weights(["A", "A", "A", "B"])
    assert weights == pytest.approx([1 / 3, 1 / 3, 1 / 3, 1.0])


def test_weighted_percentile_and_rank_with_one_player_dominating_the_shots() -> None:
    values = [0.0] * 9 + [10.0]
    players = ["A"] * 9 + ["B"]
    assert weighted_percentile(values, 50, [1.0] * 10) == 0.0  # pooled: A decides
    weights = player_weights(players)
    # A and B each hold half the weight: the median moves off A's value toward B
    assert weighted_percentile(values, 25, weights) == 0.0
    assert 0.0 < weighted_percentile(values, 50, weights) < 10.0
    assert weighted_percentile(values, 90, weights) == 10.0
    assert percentile_rank(5.0, values, weights) == pytest.approx(50.0)
    assert percentile_rank(5.0, values) == pytest.approx(90.0)


def test_drop_sparse_players_excludes_players_with_too_few_used_shots() -> None:
    rows = [{"player": "A", "status": "used", "reason": ""} for _ in range(3)]
    rows += [{"player": "B", "status": "used", "reason": ""}]
    rows += [{"player": "B", "status": "excluded", "reason": "repeat of frame 1"}]
    drop_sparse_players(rows, min_shots=3)
    assert [r["status"] for r in rows] == ["used"] * 3 + ["excluded", "excluded"]
    assert "fewer than 3" in rows[3]["reason"]
    assert rows[4]["reason"] == "repeat of frame 1"
