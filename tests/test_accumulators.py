"""Accumulators: deductible and out-of-pocket maximum, individual and family (M12 step 5)."""

from datetime import date

import pytest

from app import data
from app.accumulators import combine, totals
from app.data import Coverage
from app.policy_search import POLICY_DIR, load_chunks

TODAY = date(2026, 12, 8)


# ---- The rule, on hand-picked numbers ----

@pytest.mark.parametrize("individual_limit, family_limit, own_met, family_met, remaining, why", [
    (3500, None, 400, 400, 3100, "individual coverage: only the person's limit"),
    (2000, 4000, 1150, 2900, 850, "the person's limit is closer (Asha)"),
    (2000, 4000, 300, 2900, 1100, "the FAMILY limit is closer (Ravi)"),
    (2000, 4000, 100, 4000, 0, "family limit reached: met for everyone, even at $100 paid"),
    (2000, None, 2500, 2500, 0, "never below zero, even with a bad number"),
])
def test_what_is_left_is_the_smaller_remainder(individual_limit, family_limit, own_met, family_met,
                                               remaining, why):
    assert combine(individual_limit, family_limit, own_met, family_met)["remaining"] == remaining, why


def test_combine_shows_both_counters():
    assert combine(2000, 4000, 300, 2900) == {
        "individual": {"limit": 2000, "met": 300, "remaining": 1700},
        "family": {"limit": 4000, "met": 2900, "remaining": 1100},
        "remaining": 1100,
    }


# ---- The real data on 2026-12-08 ----
# Written out by hand from accumulators.json and plan_limits.json (an independent
# oracle). Family, GOLD-PPO 2026: deductible 1150 + 300 + 1200 + 250 = 2900 of 4000
# (1100 left); OOP 1390 + 420 + 1275 + 250 = 3335 of 12000 (8665 left).
@pytest.mark.parametrize("member_id, deductible_left, oop_left", [
    ("M123", 850, 4610),    # Asha:  own 850 < family 1100;  own OOP 4610 < 8665
    ("M124", 1100, 5580),   # Ravi:  family 1100 < own 1700
    ("M125", 800, 4725),    # Arjun: own 800 < family 1100
    ("M126", 1100, 5750),   # Meera: family 1100 < own 1750
    ("M456", 3100, 7450),   # Ben:   SILVER-HMO, individual coverage
])
def test_amounts_left_for_every_member(member_id, deductible_left, oop_left):
    result = totals(data.MEMBERS[member_id], TODAY)
    assert result is not None
    assert (result["deductible"]["remaining"], result["out_of_pocket"]["remaining"]) == (deductible_left, oop_left)


@pytest.mark.parametrize("on, plan_id, year, deductible_left", [
    (date(2026, 12, 31), "SILVER-HMO", 2026, 3100),  # the last day of 2026: 2026 amounts
    (date(2027, 1, 1), "GOLD-PPO", 2027, 2000),      # new plan, new year: nothing paid yet
])
def test_ben_starts_again_on_the_new_plan_in_the_new_year(on, plan_id, year, deductible_left):
    result = totals(data.MEMBERS["M456"], on)
    assert result is not None
    assert (result["plan_id"], result["plan_year"], result["deductible"]["remaining"]) == (plan_id, year, deductible_left)
    assert result["deductible"]["family"] is None  # still individual coverage


def test_a_new_plan_year_resets_the_family_too():
    result = totals(data.MEMBERS["M123"], date(2027, 1, 1))  # Asha: same plan, new year
    assert result is not None
    assert result["deductible"] == {
        "individual": {"limit": 2000.0, "met": 0.0, "remaining": 2000.0},
        "family": {"limit": 4000.0, "met": 0.0, "remaining": 4000.0},
        "remaining": 2000.0,
    }


def test_no_medical_coverage_that_day_gives_none():
    assert totals(data.MEMBERS["M125"], date(2032, 2, 20)) is None  # Arjun turns 26


def test_what_someone_paid_before_leaving_the_plan_still_counts_for_the_family(monkeypatch):
    # Pretend Arjun's medical coverage ended on 2026-06-30. Arjun's $1,200 was paid
    # while on the plan, so the family's 2026 total stays $2,900.
    arjun = data.MEMBERS["M125"]
    left = arjun.model_copy(update={"coverages": [
        Coverage(kind="medical", plan_id="GOLD-PPO", start=date(2026, 1, 1), end=date(2026, 6, 30))]})
    monkeypatch.setitem(data.MEMBERS, "M125", left)
    result = totals(data.MEMBERS["M123"], TODAY)
    assert result is not None
    assert result["deductible"]["family"] == {"limit": 4000.0, "met": 2900.0, "remaining": 1100.0}


# ---- The data and the documents must agree ----

@pytest.mark.parametrize("plan_id", sorted(data.PLAN_LIMITS))
def test_the_plan_document_states_the_same_limits(plan_id):
    # SDET (TWO SOURCES OF TRUTH): get_deductible uses plan_limits.json; the search
    # quotes the plan document. If someone changes one and not the other, the
    # assistant gives two different deductibles in one chat. This test ties them.
    about = next(c for c in load_chunks(POLICY_DIR / f"{plan_id}.md") if c.chunk_id == f"{plan_id}#about-this-plan")
    limits = data.PLAN_LIMITS[plan_id]
    for amount in (limits.deductible_individual, limits.deductible_family,
                   limits.oop_max_individual, limits.oop_max_family):
        assert f"${amount:,.0f}" in about.text  # 2000.0 -> "$2,000"
