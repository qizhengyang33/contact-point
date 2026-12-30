import numpy as np
import pytest

from tennis_contact.feedback import (
    AxisResult,
    Reference,
    assess,
    axis_result,
    band_of,
    feedback_sentence,
    height_level,
    pro_zone_px,
)
from tennis_contact.metrics import ContactPoint

EDGES = {"p10": (-0.25, -0.05), "p90": (0.4, 1.0)}


def typical(axis: str, value: float = 0.0) -> AxisResult:
    return AxisResult(axis, value, 50.0, "typical", False)


def test_band_of_uses_the_percentile_limits() -> None:
    assert [band_of(r) for r in (5, 10, 24.9, 50, 75, 89.9, 90, 99)] == [
        "low",
        "slightly_low",
        "slightly_low",
        "typical",
        "slightly_high",
        "slightly_high",
        "high",
        "high",
    ]


def test_high_is_confident_only_beyond_the_whole_p90_interval() -> None:
    assert not axis_result("height", 0.8, 95, EDGES).confident  # inside 0.4-1.0
    assert axis_result("height", 1.2, 99, EDGES).confident
    assert axis_result("height", -0.3, 3, EDGES).confident  # below p10 interval
    assert not axis_result("height", 0.8, 85, EDGES).confident  # slightly_high: never


def test_height_level_words() -> None:
    assert height_level(0.0) == "hip height"
    assert height_level(0.72) == "chest height"
    assert height_level(1.1) == "shoulder height"
    assert height_level(-0.4) == "thigh height"


def test_sentence_picks_the_axis_furthest_from_the_middle() -> None:
    height = AxisResult("height", 0.72, 88, "slightly_high", False)
    sentence = feedback_sentence(height, typical("lateral", 2.0), pro_height_median=0.06)
    assert "chest height" in sentence and "a little higher" in sentence
    assert "around hip height" in sentence
    assert sentence.endswith("which is still within their usual range.")

    close = AxisResult("lateral", 1.2, 4, "low", True)
    sentence = feedback_sentence(height, close, pro_height_median=0.06)
    assert sentence.startswith("You meet the ball closer to your body")
    assert "probably" not in sentence  # confident
    assert "give yourself more room" in sentence


def test_sentence_hedges_an_uncertain_extreme_and_praises_typical() -> None:
    high = AxisResult("height", 0.8, 95, "high", False)
    sentence = feedback_sentence(high, typical("lateral"), 0.06)
    assert "probably higher" in sentence
    assert ";" not in sentence  # not clear enough for a tip
    assert "within the middle half" in feedback_sentence(typical("height"), typical("lateral"), 0)


def test_pro_zone_is_scaled_to_the_users_body() -> None:
    summary = {
        "lateral": {"p25": 2.0, "p75": 2.5},
        "height": {"p25": -0.1, "p75": 0.3},
    }
    # hip at (100, 500), torso 200 px: x 100+400..100+500, y 500-60..500+20 (y down)
    assert pro_zone_px((100.0, 500.0), 200.0, summary, 25, 75) == (500, 440, 600, 520)


def test_axis_result_keeps_value_and_rank() -> None:
    r = axis_result("lateral", 1.97, 38.0, EDGES)
    assert (r.value, r.rank, r.band) == (pytest.approx(1.97), 38.0, "typical")


def test_assess_uses_medians_and_never_is_firm_with_few_forehands() -> None:
    values = np.linspace(0, 1, 11)
    axis = {"p50": 0.5, "interval90": {"p10": (0.0, 0.2), "p90": (0.8, 1.0)}}
    reference = Reference(
        {"lateral": axis, "height": axis}, {"lateral": values, "height": values}, ["A"] * 11
    )
    shots = [ContactPoint(0.5, h) for h in (1.0, 1.5, 9.0)]
    few = assess(shots, reference)
    assert few.results["height"].value == 1.5  # the median ignores the outlier
    assert (few.results["height"].band, few.typical, few.count) == ("high", 1, 3)
    assert few.preliminary and "probably higher" in few.sentence
    many = assess(shots * 3, reference)
    assert many.results["height"].confident and "probably" not in many.sentence


def test_forehands_at_an_angle_count_for_the_height_only() -> None:
    values = np.linspace(0, 1, 11)
    axis = {"p50": 0.5, "interval90": {"p10": (0.0, 0.2), "p90": (0.8, 1.0)}}
    reference = Reference(
        {"lateral": axis, "height": axis}, {"lateral": values, "height": values}, ["A"] * 11
    )
    nan = float("nan")
    some = assess([ContactPoint(nan, 0.5)] * 9 + [ContactPoint(0.05, 0.6)], reference)
    assert (some.count, some.lateral_count, some.typical) == (10, 1, 9)
    assert some.results["lateral"].value == 0.05 and "probably closer" in some.sentence
    none = assess([ContactPoint(nan, h) for h in (0.4, 0.5, 0.9)], reference)
    assert "lateral" not in none.results and none.typical == 1
    assert "height" in none.sentence and "distance" not in none.sentence


def two_player_reference() -> Reference:
    heights = np.concatenate([np.linspace(0, 0.3, 20), np.linspace(0.5, 0.9, 4)])
    laterals = np.full(24, 2.0) + np.linspace(-0.2, 0.2, 24)
    axis = {"p50": 0.2, "interval90": {"p10": (0.0, 0.1), "p90": (0.8, 1.0)}}
    values = {"lateral": laterals, "height": heights}
    return Reference({"lateral": axis, "height": axis}, values, ["Low"] * 20 + ["High"] * 4)


def test_only_pros_with_enough_shots_can_be_chosen() -> None:
    assert two_player_reference().choices() == ["Low"]
    with pytest.raises(ValueError):
        two_player_reference().of_player("Nobody")


def test_comparison_with_one_pro_uses_only_that_pro_and_names_them() -> None:
    low = two_player_reference().of_player("Low")
    assert len(low.values["height"]) == 20 and low.summary["height"]["p50"] == pytest.approx(0.15)
    result = assess([ContactPoint(2.0, 0.6)] * 10, low)
    assert result.results["height"].rank == 100
    assert "higher than Low, who usually meets it around hip height" in result.sentence
    assert "pros" not in result.sentence
    typical_shot = assess([ContactPoint(float(low.summary["lateral"]["p50"]), 0.15)] * 10, low)
    assert "middle half of Low's range" in typical_shot.sentence


def test_share_above_the_waist_weights_players_the_same() -> None:
    reference = two_player_reference()
    assert reference.share_above_waist() == pytest.approx(50)  # 0 of 20 and 4 of 4
    assert reference.of_player("Low").share_above_waist() == 0
    result = assess([ContactPoint(2.0, h) for h in (0.1, 0.5, 0.7)], reference)
    assert (result.above_waist, result.count) == (2, 3)


def test_sentence_about_a_pro_names_him_and_gives_no_tip() -> None:
    for height, lateral in (
        (typical("height"), typical("lateral")),
        (AxisResult("height", 0.7, 95.0, "high", True), typical("lateral")),
        (AxisResult("height", -0.3, 5.0, "low", True), None),
        (typical("height"), AxisResult("lateral", 1.5, 5.0, "low", True)),
        (typical("height"), AxisResult("lateral", 2.8, 95.0, "high", True)),
    ):
        sentence = feedback_sentence(height, lateral, 0.16, subject="Djokovic")
        assert sentence.startswith("Djokovic") and "you" not in sentence.lower()
        assert ";" not in sentence and sentence.endswith(".")


def test_a_clear_difference_goes_before_a_larger_uncertain_one() -> None:
    height = AxisResult("height", 0.9, 99, "high", False)
    lateral = AxisResult("lateral", 1.6, 4, "low", True)
    assert "closer to your body" in feedback_sentence(height, lateral, 0.16)


def test_being_different_from_one_pro_gives_no_tip() -> None:
    for band, rank, firm in (
        ("low", 1.0, True),
        ("low", 5.0, False),
        ("slightly_low", 15.0, False),
    ):
        close = AxisResult("lateral", 1.6, rank, band, firm)
        sentence = feedback_sentence(typical("height"), close, 0.16, player="Sinner")
        assert "than Sinner" in sentence and ";" not in sentence and "give yourself" not in sentence
        assert ("within Sinner's usual range" in sentence) == (band == "slightly_low")
