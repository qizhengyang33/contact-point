from datetime import date

from tennis_contact.limits import DailyLimit


def test_limits_per_visitor_and_in_total_start_again_the_next_day() -> None:
    day = [date(2026, 12, 27)]
    limit = DailyLimit(per_visitor=2, total=3, today=lambda: day[0])
    assert [limit.allow("a") for _ in range(3)] == [True, True, False]
    assert [limit.allow("b") for _ in range(2)] == [True, False]  # three in total
    day[0] = date(2026, 12, 28)
    assert limit.allow("a")
