"""Birthday arithmetic (app/clock.py): age_on for access (step 3), nth_birthday for eligibility (step 4).

Every test passes explicit dates; none reads the real clock.
"""

from datetime import date, timedelta

import pytest

from app.clock import age_on, nth_birthday


@pytest.mark.parametrize("on, expected", [
    (date(2026, 12, 8), 12),
    (date(2032, 5, 9), 17),   # the day before the 18th birthday
    (date(2032, 5, 10), 18),  # the birthday itself
])
def test_age_counts_whole_years_and_waits_for_the_birthday(on, expected):
    assert age_on(date(2014, 5, 10), on) == expected  # Meera's birth date


def test_a_february_29_birthday_counts_as_march_1_in_other_years():
    born = date(2008, 2, 29)
    assert age_on(born, date(2026, 2, 28)) == 17
    assert age_on(born, date(2026, 3, 1)) == 18


@pytest.mark.parametrize("born, n, expected", [
    (date(2006, 2, 20), 26, date(2032, 2, 20)),  # Arjun turns 26 (the end of child coverage)
    (date(2014, 5, 10), 18, date(2032, 5, 10)),  # Meera turns 18 (the end of the subscriber's access)
    (date(2008, 2, 29), 18, date(2026, 3, 1)),   # 2026 has no February 29: March 1
    (date(2008, 2, 29), 16, date(2024, 2, 29)),  # 2024 does: the real day
])
def test_nth_birthday_and_age_on_put_the_birthday_on_the_same_day(born, n, expected):
    assert nth_birthday(born, n) == expected
    # SDET: access uses age_on, eligibility uses nth_birthday. If they disagreed about
    # February 29, the same birthday would change claim access and coverage on
    # DIFFERENT days. So check they agree on the days around it: age_on says "n or
    # older" exactly from nth_birthday on.
    for offset in range(-2, 3):
        day = expected + timedelta(days=offset)
        assert (age_on(born, day) >= n) == (day >= expected), day
