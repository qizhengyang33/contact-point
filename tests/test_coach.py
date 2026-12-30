from types import SimpleNamespace

import anthropic

from tennis_contact.coach import (
    BASE_URL,
    MAX_QUESTIONS,
    NO_ANSWER,
    TOO_LONG,
    TOO_MANY,
    answer_question,
    coaching_note,
    deepseek_client,
    facts,
    is_safe,
    question_facts,
)
from tennis_contact.feedback import Assessment, AxisResult


def assessment(count: int = 12) -> Assessment:
    return Assessment(
        {
            "height": AxisResult("height", 0.72, 92, "high", False),
            "lateral": AxisResult("lateral", 1.97, 30, "typical", False),
        },
        "You meet the ball at about chest height, probably higher than most pros.",
        0,
        count,
    )


def fake_client(text: str = "", stop: str = "end_turn", error: Exception | None = None):
    def create(**kwargs):
        if error:
            raise error
        return SimpleNamespace(stop_reason=stop, content=[SimpleNamespace(type="text", text=text)])

    return SimpleNamespace(messages=SimpleNamespace(create=create))


def test_facts_keep_the_hedge_and_contain_no_numbers() -> None:
    text = facts(assessment())
    assert "Contact height: about chest height, probably higher than most pros." in text
    assert "Distance from the body: typical of pros." in text
    assert is_safe(text)
    assert "preliminary" not in text and "preliminary" in facts(assessment(count=3))


def test_unmeasured_distance_is_said_and_gets_no_number() -> None:
    height = {"height": AxisResult("height", 0.72, 92, "high", False)}
    text = question_facts(Assessment(height, "Too high.", 0, 12, 0, 0), 243, 24)
    assert "Distance from the body: not measured" in text
    assert "92% of pro contacts are lower" in text and "closer" not in text


def test_note_is_used_only_when_complete_and_without_digits() -> None:
    a = assessment()
    assert coaching_note(a, fake_client(" Nice contact. ")) == "Nice contact."
    assert coaching_note(a, fake_client("You are 92% higher.")) is None
    assert coaching_note(a, fake_client("Nice", stop="refusal")) is None
    assert coaching_note(a, fake_client("")) is None


def test_api_problems_fall_back_to_the_rule_sentence() -> None:
    assert coaching_note(assessment(), fake_client(error=anthropic.AnthropicError("no"))) is None


def test_without_a_key_there_is_no_client_and_no_note(monkeypatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", " ")
    assert deepseek_client() is None
    assert coaching_note(assessment()) is None


def test_client_sends_the_key_to_deepseek_only(monkeypatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-value")
    assert str(deepseek_client().base_url).startswith(BASE_URL)


def test_answers_may_only_use_numbers_from_the_result() -> None:
    source = question_facts(assessment(), 186, 22)
    assert "92% of pro contacts are lower" in source
    good = "In general yes: 92% of pro shots are lower."
    assert answer_question("Is it high?", source, client=fake_client(good)) == good
    for bad in ("Your swing is 120 km/h.", "```python```", "x" * 701, ""):
        assert answer_question("Why?", source, client=fake_client(bad)) == NO_ANSWER


def test_question_limits_need_no_call() -> None:
    source = question_facts(assessment(), 186, 22)
    never = fake_client(error=AssertionError("must not be called"))
    assert answer_question("x" * 301, source, client=never) == TOO_LONG
    assert answer_question("  ", source, client=never) == NO_ANSWER
    assert answer_question("Why?", source, [("q", "a")] * MAX_QUESTIONS, never) == TOO_MANY


def test_failed_question_gives_a_message() -> None:
    client = fake_client(error=anthropic.AnthropicError("no"))
    assert answer_question("Why?", "facts", client=client) == NO_ANSWER


def test_advice_is_rejected_unless_the_difference_is_clear() -> None:
    advice = "You meet the ball high. Try to let the ball drop a little more."
    unclear = assessment()
    assert "There is no tip" in facts(unclear)
    assert coaching_note(unclear, fake_client(advice)) is None
    clear = Assessment({"height": AxisResult("height", 0.9, 97, "high", True)}, "...", 0, 12)
    assert "There is no tip" not in facts(clear)
    assert coaching_note(clear, fake_client(advice)) == advice
