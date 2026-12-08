"""Eligibility: which plan covers a member on a given date (M12 step 4, app/eligibility.py).

SDET (BOUNDARY VALUES): every date change is tested on the day before and the day
of. Off-by-one bugs live there: "end" inclusive or exclusive? The 26th birthday
covered or not? The middle of a range almost never catches them.
"""

from datetime import date
from typing import Literal

import pytest

from app import data
from app.data import Coverage, Member
from app.eligibility import active_plan, active_plans, last_covered_day

ASHA, RAVI, ARJUN, BEN = "M123", "M124", "M125", "M456"


@pytest.mark.parametrize("member_id, kind, on, expected", [
    (BEN, "medical", date(2025, 12, 31), None),          # the day before coverage starts
    (BEN, "medical", date(2026, 1, 1), "SILVER-HMO"),    # the start day is covered
    (BEN, "medical", date(2026, 12, 31), "SILVER-HMO"),  # the end day is covered (inclusive)
    (BEN, "medical", date(2027, 1, 1), "GOLD-PPO"),      # the switch, no gap and no overlap
    (BEN, "dental", date(2027, 1, 1), "DENTAL-PPO"),     # dental doesn't switch
    (RAVI, "vision", date(2026, 8, 31), "VISION-PLUS"),  # last day before dropping vision
    (RAVI, "vision", date(2026, 9, 1), None),
    (ARJUN, "medical", date(2032, 2, 19), "GOLD-PPO"),   # the day before turning 26
    (ARJUN, "medical", date(2032, 2, 20), None),         # the 26th birthday
    (ARJUN, "dental", date(2032, 2, 20), None),          # the age rule ends every kind
    (ARJUN, "vision", date(2026, 12, 8), None),          # never enrolled in vision
])
def test_the_plan_active_on_each_side_of_every_change(member_id, kind, on, expected):
    assert active_plan(data.MEMBERS[member_id], kind, on) == expected


def test_active_plans_lists_every_kind_on_one_date():
    ben = data.MEMBERS[BEN]
    assert active_plans(ben, date(2026, 12, 8)) == {"medical": "SILVER-HMO", "dental": "DENTAL-PPO", "vision": None}
    assert active_plans(ben, date(2027, 1, 1)) == {"medical": "GOLD-PPO", "dental": "DENTAL-PPO", "vision": None}


@pytest.mark.parametrize("member_id, index, expected", [
    (ASHA, 0, None),               # medical, no end date: no end in sight
    (RAVI, 2, date(2026, 8, 31)),  # vision: the end date in the file
    (ARJUN, 0, date(2032, 2, 19)), # medical, no end date in the file: the age rule
    (BEN, 0, date(2026, 12, 31)),  # SILVER-HMO: the end date in the file
])
def test_last_covered_day_on_the_real_data(member_id, index, expected):
    member = data.MEMBERS[member_id]
    assert last_covered_day(member, member.coverages[index]) == expected


def _person(relationship: Literal["self", "spouse", "child"], end: date | None) -> Member:
    """A made-up member born on Arjun's birth date (turns 26 on 2032-02-20), one medical coverage."""
    return Member(member_id="M900", subscriber_id="S900", relationship=relationship, name="Test Person",
                  date_of_birth=date(2006, 2, 20),
                  coverages=[Coverage(kind="medical", plan_id="GOLD-PPO", start=date(2026, 1, 1), end=end)],
                  deductible_total=0.0, deductible_met=0.0)


@pytest.mark.parametrize("relationship, end, expected", [
    ("child", None, date(2032, 2, 19)),               # no end date: the age rule ends it
    ("child", date(2030, 6, 30), date(2030, 6, 30)),  # dropped before 26: the earlier date wins
    ("child", date(2035, 1, 1), date(2032, 2, 19)),   # an end date after 26: the age rule still wins
    ("spouse", None, None),                           # the same age, but the rule is for children only
    ("self", date(2035, 1, 1), date(2035, 1, 1)),
])
def test_the_earlier_of_the_end_date_and_the_age_limit_wins(relationship, end, expected):
    person = _person(relationship, end)
    assert last_covered_day(person, person.coverages[0]) == expected
