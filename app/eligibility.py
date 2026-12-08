"""Which plan covers a member ON A GIVEN DATE (M12 step 4).

CONCEPT (ELIGIBILITY = enrollment dates + rules): a coverage is active on a day if
  1. the day is within its enrollment dates (start .. end, both inclusive), and
  2. no rule has ended it early. Our rule: a CHILD dependent is covered until the
     day before they turn 26 (the FAQ: "children up to age 26").
Every question about "my plan" goes through here, for the same date:
  - check_coverage   which MEDICAL plan's rules apply to this procedure
  - document search  which plan documents this member may search
  - get_my_coverage  which plans the member (and family) have today
So on 2027-01-01 all three switch Ben from SILVER-HMO to GOLD-PPO together.

Real numbers (tests/test_eligibility.py checks each one):
    Ben     medical  on 2026-12-31: SILVER-HMO   on 2027-01-01: GOLD-PPO
    Ravi    vision   on 2026-08-31: VISION-PLUS  on 2026-09-01: none (dropped)
    Arjun   medical  on 2032-02-19: GOLD-PPO     on 2032-02-20: none (turns 26)

WHY THE AGE RULE IS CODE, NOT AN END DATE IN THE FILE: the age limit is a plan RULE
that applies to every child, now and in the future. Typing an end date for each
child is one more thing to forget. (Real plans vary: many keep the child covered
to the end of that month or year. Ours ends at the birthday.)

For interviews: "Eligibility is dated: every enrollment has an effective and a
termination date, plus rules like the age-26 limit, and every lookup passes the
date it's asking about. That makes a plan switch on January 1st automatic and
testable by moving an injected clock."
"""

from datetime import date, timedelta

from app.clock import nth_birthday
from app.data import Coverage, CoverageKind, Member

CHILD_AGE_LIMIT = 26
KINDS: tuple[CoverageKind, ...] = ("medical", "dental", "vision")


def last_covered_day(member: Member, coverage: Coverage) -> date | None:
    """The coverage's real last day: its end date, or earlier if a rule ends it.

    Arjun (born 2006-02-20, a child, enrollment with no end date):
        nth_birthday -> 2032-02-20, the day before -> 2032-02-19.
    None = no end in sight.
    """
    end = coverage.end
    if member.relationship == "child":
        # PYTHON: timedelta(days=1) is "one day"; date - timedelta gives the day before.
        ages_out = nth_birthday(member.date_of_birth, CHILD_AGE_LIMIT) - timedelta(days=1)
        end = ages_out if end is None else min(end, ages_out)
    return end


def is_active(member: Member, coverage: Coverage, on: date) -> bool:
    end = last_covered_day(member, coverage)
    return coverage.start <= on and (end is None or on <= end)


def active_plan(member: Member, kind: CoverageKind, on: date) -> str | None:
    """The plan_id of this kind covering the member on `on`, or None.

    At most one can match: data.py refuses overlapping coverages of the same kind.
    """
    for coverage in member.coverages:
        if coverage.kind == kind and is_active(member, coverage, on):
            return coverage.plan_id
    return None


def active_plans(member: Member, on: date) -> dict[str, str | None]:
    """{"medical": ..., "dental": ..., "vision": ...} on that date (None = not covered).

    Ben on 2026-12-08: {"medical": "SILVER-HMO", "dental": "DENTAL-PPO", "vision": None}
    """
    return {kind: active_plan(member, kind, on) for kind in KINDS}
