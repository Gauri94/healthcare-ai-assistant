"""How much of the deductible and out-of-pocket maximum is left (M12 step 5).

CONCEPT (EMBEDDED DEDUCTIBLE, family coverage): two counters run at the same time,
the person's and the family's. A person's deductible is met when EITHER reaches its
limit, so what's left is the SMALLER of the two remainders. Same for the OOP max.
Real numbers, GOLD-PPO 2026 ($2,000 individual / $4,000 family deductible):

    family paid: Asha 1150 + Ravi 300 + Arjun 1200 + Meera 250 = 2900  ->  1100 left
    Asha:  own 2000 - 1150 =  850 left   min(850, 1100)  =  850   (own limit is closer)
    Ravi:  own 2000 -  300 = 1700 left   min(1700, 1100) = 1100   (FAMILY limit is closer)

So Ravi has $1,100 left, not $1,700: once the family pays $1,100 more (by anyone),
nobody in the family pays deductible again this year.
Individual coverage (Ben alone): only the individual limit exists, "family": None.

THE YEAR: the plan year is the calendar year of the date asked about. Ben on
2027-01-01: GOLD-PPO (step 4's eligibility), year 2027, no accumulator yet -> $0
paid, the full $2,000 left. A new plan year resets everything.

For interviews: "Accumulators are per person, per plan, per plan year. On family
coverage there are two counters and the member's remaining amount is the smaller
of the two. That logic lives in code, so the LLM only puts exact numbers into words."
"""

from datetime import date

from app import data, eligibility


def _progress(limit: float, met: float) -> dict:
    # max(..., 0): never a negative "left", even if a bad number slipped in.
    # PYTHON: floats are fine for these round dollar amounts. Real money code uses
    # Decimal or integer cents, because 0.1 + 0.2 != 0.3 in floating point.
    return {"limit": limit, "met": met, "remaining": max(limit - met, 0.0)}


def combine(individual_limit: float, family_limit: float | None,
            own_met: float, family_met: float) -> dict:
    """One limit (deductible or OOP max), for the person and, on family coverage, the family.

    Ravi's deductible: combine(2000, 4000, 300, 2900) ->
      {"individual": {"limit": 2000, "met": 300, "remaining": 1700},
       "family":     {"limit": 4000, "met": 2900, "remaining": 1100},
       "remaining": 1100}
    """
    individual = _progress(individual_limit, own_met)
    if family_limit is None:
        return {"individual": individual, "family": None, "remaining": individual["remaining"]}
    family = _progress(family_limit, family_met)
    return {"individual": individual, "family": family,
            "remaining": min(individual["remaining"], family["remaining"])}


def totals(member: data.Member, on: date) -> dict | None:
    """The member's deductible and OOP max on `on`, or None without medical coverage that day."""
    plan_id = eligibility.active_plan(member, "medical", on)
    if plan_id is None:
        return None
    limits = data.PLAN_LIMITS[plan_id]  # the loader checked every medical plan has limits
    year = on.year

    def paid(m: data.Member) -> tuple[float, float]:
        """(deductible, oop) paid by m on this plan this year. No record = nothing yet."""
        acc = data.ACCUMULATORS.get((m.member_id, plan_id, year))
        return (acc.deductible_met, acc.oop_met) if acc else (0.0, 0.0)

    family = data.family_of(member.member_id)
    # FAMILY COVERAGE = more than one person on this plan that day. The family limits
    # don't apply to Ben, who is alone ("employee only" coverage).
    on_this_plan = [m for m in family if eligibility.active_plan(m, "medical", on) == plan_id]
    family_coverage = len(on_this_plan) > 1
    # The family total adds up EVERYONE's amounts on this plan this year, including
    # someone who left the plan during the year: what they paid still counted.
    own_deductible, own_oop = paid(member)
    family_deductible = sum(paid(m)[0] for m in family)
    family_oop = sum(paid(m)[1] for m in family)

    return {
        "plan_id": plan_id,
        "plan_year": year,
        "deductible": combine(limits.deductible_individual,
                              limits.deductible_family if family_coverage else None,
                              own_deductible, family_deductible),
        "out_of_pocket": combine(limits.oop_max_individual,
                                 limits.oop_max_family if family_coverage else None,
                                 own_oop, family_oop),
    }
