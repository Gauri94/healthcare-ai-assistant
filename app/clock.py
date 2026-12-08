"""The clock, and date arithmetic on birthdays (M12 steps 3 and 4).

Moved here from app/access.py in step 4, because eligibility (app/eligibility.py)
needs the same clock and the same birthday rules as access does.

CONCEPT (INJECT THE CLOCK): time is an INPUT to our rules. Meera turns 18 on
2032-05-10 (Asha loses access to Meera's claims); Ben's plan changes on 2027-01-01;
Arjun's coverage ends at 26. A test that read the real clock would pass today and
fail on one of those dates, a "time bomb". So every rule asks THIS module for the
date, and the tests replace today() with a fixed day (tests/conftest.py pins
2026-12-08), the same idea as replacing the LLM with FakeLLM.
NOTE: date.today() is the SERVER's local date. Around midnight, a member in another
time zone may already be on the next day. A real system decides whose time zone
counts (usually the plan's, for eligibility).
"""

from datetime import date


def today() -> date:
    """The date every age and eligibility check uses."""
    return date.today()


def age_on(date_of_birth: date, on: date) -> int:
    """Age in whole years on a given date.

    Years between the two dates, minus 1 if the birthday hasn't come yet that year.
    Meera (born 2014-05-10):
        on 2032-05-09:  2032 - 2014 = 18, birthday not yet reached -> 17
        on 2032-05-10:  18, birthday reached                       -> 18
    PYTHON: tuples compare item by item, so (5, 9) < (5, 10) is True ("May 9 comes
    before May 10"), and True counts as 1 when subtracted.
    Born on February 29: in a non-leap year, (2, 28) < (2, 29), so the birthday
    counts as March 1. (Legal rules on this vary; we keep the simple one.)
    """
    birthday_not_reached = (on.month, on.day) < (date_of_birth.month, date_of_birth.day)
    return on.year - date_of_birth.year - birthday_not_reached


def nth_birthday(date_of_birth: date, n: int) -> date:
    """The date someone turns n. Arjun (born 2006-02-20) turns 26 on 2032-02-20.

    Same February 29 rule as age_on: born 2008-02-29, they turn 18 on 2026-03-01
    (2026 has no February 29). So age_on(dob, d) >= n exactly when d >= nth_birthday(dob, n).
    """
    try:
        # PYTHON: date.replace returns a COPY with some parts changed (dates are immutable).
        return date_of_birth.replace(year=date_of_birth.year + n)
    except ValueError:  # February 29 in a year that doesn't have one
        return date(date_of_birth.year + n, 3, 1)
