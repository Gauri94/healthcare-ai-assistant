"""Who may see whose claims (M12 step 3): relationship, age on a given date, permission.

Every test passes an explicit date. The rule changes on birthdays, so a test that
read the real clock would be a time bomb (see access.today).
"""

from datetime import date

import pytest

from app.access import age_on, can_view_claims

TODAY = date(2026, 12, 8)
ASHA, RAVI, ARJUN, MEERA, BEN = "M123", "M124", "M125", "M126", "M456"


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


# Written out by hand from the FAQ rule: an independent oracle.
@pytest.mark.parametrize("viewer, patient, expected, why", [
    (ARJUN, ARJUN, True, "your own claims"),
    (ASHA, MEERA, True, "subscriber, dependent under 18 (12)"),
    (ASHA, ARJUN, False, "subscriber, adult dependent (20), no permission"),
    (ASHA, RAVI, True, "subscriber, adult dependent (47), permission on file"),
    (RAVI, MEERA, False, "a spouse is not the subscriber"),
    (RAVI, ASHA, False, "a dependent can't see the subscriber's claims"),
    (MEERA, ARJUN, False, "siblings"),
    (BEN, MEERA, False, "another family"),
    (ASHA, BEN, False, "another family, subscriber or not"),
    ("M999", ASHA, False, "unknown viewer"),
    (ASHA, "M999", False, "unknown patient"),
])
def test_who_may_see_whose_claims_on_2026_12_08(viewer, patient, expected, why):
    assert can_view_claims(viewer, patient, on=TODAY) is expected, why


def test_the_subscriber_loses_access_on_the_dependents_18th_birthday():
    assert can_view_claims(ASHA, MEERA, on=date(2032, 5, 9)) is True
    assert can_view_claims(ASHA, MEERA, on=date(2032, 5, 10)) is False  # Meera is 18
