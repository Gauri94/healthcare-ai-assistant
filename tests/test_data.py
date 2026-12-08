"""Payer data files (M12 step 1): validated when loaded, failing fast with the file,
record and field named.

SDET: each broken-file test copies the REAL files to a temporary folder and breaks
ONE thing, the way a person editing the file by hand might. The test checks that the
loader refuses it AND that the message points at the problem.
"""

import json
import shutil
from collections.abc import Callable

import pytest
from pydantic import ValidationError

from app import data
from app.data import DATA_DIR, DataFileError, load_payer_data

FILES = ("members.json", "claims.json", "coverage.json", "plan_limits.json", "accumulators.json")


def test_real_files_load_into_typed_records():
    loaded = load_payer_data()
    assert (len(loaded.members), len(loaded.claims), len(loaded.coverage)) == (5, 6, 3)
    assert (len(loaded.plan_limits), len(loaded.accumulators)) == (2, 5)  # step 5
    # M12 step 4: dated coverages. Ben has two medical plans over time, no vision.
    assert [(c.kind, c.plan_id, str(c.start), str(c.end)) for c in loaded.members["M456"].coverages] == [
        ("medical", "SILVER-HMO", "2026-01-01", "2026-12-31"),
        ("medical", "GOLD-PPO", "2027-01-01", "None"),
        ("dental", "DENTAL-PPO", "2026-01-01", "None"),
    ]
    assert loaded.claims["C-1002"].member_owes is None        # pending: not decided yet
    assert loaded.coverage[("GOLD-PPO", "97110")].copay == 30.0


def test_records_are_read_only():
    # frozen=True: a tool can't change member data by accident.
    with pytest.raises(ValidationError, match="frozen"):
        data.ACCUMULATORS[("M123", "GOLD-PPO", 2026)].deductible_met = 0.0  # type: ignore[misc]


def test_family_of_lists_the_subscriber_first_from_any_family_member():
    # M12 step 2. Asked from Ravi (a dependent), the subscriber still comes first.
    assert [m.name for m in data.family_of("M124")] == ["Asha Rao", "Ravi Rao", "Arjun Rao", "Meera Rao"]
    assert [m.name for m in data.family_of("M456")] == ["Ben Ortiz"]


# Record positions in members.json, used by the broken-file cases below.
ASHA, RAVI, ARJUN, MEERA, BEN = range(5)


def _copy_and_break(tmp_path, file: str, change: Callable[[list[dict]], object]):
    """Copy the real data files to tmp_path, then apply `change` to one file's records."""
    for name in FILES:
        shutil.copy(DATA_DIR / name, tmp_path / name)
    records = json.loads((tmp_path / file).read_text())
    change(records)
    (tmp_path / file).write_text(json.dumps(records))
    return tmp_path


# PYTHON: each change is a lambda that EDITS the list of records in place.
# dict.update / dict.pop / list.append all work inside a lambda (assignment doesn't).
@pytest.mark.parametrize("file, change, expected", [
    # A typo in an OPTIONAL field: without extra="forbid", Ravi's permission would
    # silently disappear (shares_claims_with_subscriber would default to False).
    ("members.json", lambda r: r[RAVI].update(share_claims_with_subscriber=r[RAVI].pop("shares_claims_with_subscriber")),
     [f"{RAVI}.share_claims_with_subscriber", "Extra inputs are not permitted"]),
    # A quoted number: rejected by strict=True.
    ("plan_limits.json", lambda r: r[1].update(deductible_individual="3500"),
     ["1.deductible_individual", "Input should be a valid number"]),
    ("members.json", lambda r: r[0].update(member_id="123"),
     ["0.member_id", "String should match pattern"]),
    # ---- M12 step 3: birth date and permission ----
    # An ambiguous date (10 May or 5 October?) is refused: only YYYY-MM-DD.
    ("members.json", lambda r: r[MEERA].update(date_of_birth="10/05/2014"),
     [f"{MEERA}.date_of_birth", "Input should be a valid date in the format YYYY-MM-DD"]),
    ("members.json", lambda r: r[MEERA].pop("date_of_birth"),
     [f"{MEERA}.date_of_birth", "Field required"]),
    ("members.json", lambda r: r[ARJUN].update(shares_claims_with_subscriber="yes"),
     [f"{ARJUN}.shares_claims_with_subscriber", "Input should be a valid boolean"]),
    # Two records with one ID. (In a JSON object keyed by ID, the second would
    # silently replace the first; see _index in app/data.py.)
    ("members.json", lambda r: r.append({**r[0], "name": "Someone Else"}),
     ["duplicate key 'M123'"]),
    # ---- M12 step 2: family rules (across records) ----
    ("members.json", lambda r: r[RAVI].update(relationship="self"),
     ["family S100 has 2 members with relationship 'self'"]),
    ("members.json", lambda r: r[BEN].update(relationship="child"),
     ["family S200 has 0 members with relationship 'self'"]),
    ("members.json", lambda r: r[ARJUN].update(relationship="spouse"),
     ["family S100 has more than one spouse"]),
    ("members.json", lambda r: r[RAVI].update(relationship="husband"),
     [f"{RAVI}.relationship", "Input should be 'self', 'spouse' or 'child'"]),
    ("members.json", lambda r: r[RAVI].update(subscriber_id="100"),
     [f"{RAVI}.subscriber_id", "String should match pattern"]),
    # A dependent is covered UNDER the subscriber's enrollment (step 4: plan AND dates).
    # A different plan:
    ("members.json", lambda r: r[RAVI]["coverages"][0].update(plan_id="SILVER-HMO"),
     ["M124's medical coverage on SILVER-HMO (2026-01-01 to no end) isn't inside a "
      "medical coverage of subscriber M123 on the same plan"]),
    ("members.json", lambda r: r[ARJUN]["coverages"][1].update(plan_id="DENTAL-HMO"),
     ["M125's dental coverage on DENTAL-HMO"]),
    # A kind of plan the subscriber doesn't have: Meera moved into Ben's family with
    # only vision. Ben has no vision coverage.
    ("members.json", lambda r: r[MEERA].update(
        subscriber_id="S200",
        coverages=[{"kind": "vision", "plan_id": "VISION-PLUS", "start": "2026-01-01", "end": None}]),
     ["M126's vision coverage on VISION-PLUS (2026-01-01 to no end) isn't inside a "
      "vision coverage of subscriber M456"]),
    # Starting BEFORE the subscriber's coverage...
    ("members.json", lambda r: r[RAVI]["coverages"][0].update(start="2025-06-01"),
     ["M124's medical coverage on GOLD-PPO (2025-06-01 to no end) isn't inside"]),
    # ...or lasting AFTER it: Asha's dental ends 2026-06-30, Ravi's has no end.
    ("members.json", lambda r: r[ASHA]["coverages"][1].update(end="2026-06-30"),
     ["M124's dental coverage on DENTAL-PPO (2026-01-01 to no end) isn't inside"]),
    # ---- M12 step 4: the dates themselves ----
    ("members.json", lambda r: r[ASHA]["coverages"][0].update(end="2025-12-31"),
     ["medical coverage ends (2025-12-31) before it starts (2026-01-01)"]),
    # Ben's SILVER-HMO running into GOLD-PPO's first day: two medical plans on 2027-01-01.
    ("members.json", lambda r: r[BEN]["coverages"][0].update(end="2027-01-01"),
     ["two medical coverages overlap: SILVER-HMO (from 2026-01-01) and GOLD-PPO (from 2027-01-01)"]),
    ("members.json", lambda r: r[BEN]["coverages"][0].update(end=None),  # SILVER-HMO never ends
     ["two medical coverages overlap"]),
    ("members.json", lambda r: r[BEN]["coverages"][2].update(kind="hearing"),
     [f"{BEN}.coverages.2.kind", "Input should be 'medical', 'dental' or 'vision'"]),
    ("members.json", lambda r: r[ARJUN].update(coverages=[]),
     [f"{ARJUN}.coverages", "List should have at least 1 item"]),
    ("claims.json", lambda r: r[0].update(status="approved"),
     ["0.status", "Input should be 'paid', 'pending' or 'denied'"]),
    ("claims.json", lambda r: r[1].update(member_owes=100.0),  # C-1002 is pending
     ["member_owes must be null exactly when status is 'pending'"]),
    ("claims.json", lambda r: r[0].pop("member_owes"),
     ["0.member_owes", "Field required"]),
    ("claims.json", lambda r: r[0].update(member_owes=999.0),  # C-1001 billed 240
     ["member_owes (999.0) is more than billed (240.0)"]),
    # The /me/claims/{id} route only accepts "C-" + 4 digits, so a claim stored as
    # "c-1001" could never be looked up there.
    ("claims.json", lambda r: r[0].update(claim_id="c-1001"),
     ["0.claim_id", "String should match pattern"]),
    # An orphan claim: its owner doesn't exist (referential integrity, across files).
    ("claims.json", lambda r: r[0].update(member_id="M999"),
     ["claim C-1001 belongs to unknown member 'M999'"]),
    # The classic slip: 20 meant as 20%. Coinsurance is a fraction (0.20).
    ("coverage.json", lambda r: r[0].update(coinsurance=20),
     ["0.coinsurance", "Input should be less than or equal to 1"]),
    ("coverage.json", lambda r: r[2].update(cpt_code="7372"),  # a digit lost
     ["2.cpt_code", "String should match pattern"]),
    ("coverage.json", lambda r: r.append(dict(r[0])),
     ["duplicate key ('GOLD-PPO', '73721')"]),
    # ---- M12 step 5: plan limits ----
    ("plan_limits.json", lambda r: r[0].update(deductible_family=1500.0),
     ["deductible_individual (2000.0) is more than deductible_family (1500.0)"]),
    # A deductible the OOP max would stop before you could ever reach it.
    ("plan_limits.json", lambda r: r[1].update(deductible_individual=9000.0, deductible_family=18000.0),
     ["deductible_individual (9000.0) is more than oop_max_individual (8000.0)"]),
    ("plan_limits.json", lambda r: r.pop(0),  # GOLD-PPO's limits missing
     ["no limits for GOLD-PPO, the medical plan of M123"]),
    ("plan_limits.json", lambda r: r.append(dict(r[0])),
     ["duplicate key 'GOLD-PPO'"]),
    # ---- M12 step 5: accumulators ----
    ("accumulators.json", lambda r: r[0].update(oop_met=1000.0),  # Asha's deductible_met is 1150
     ["oop_met (1000.0) is less than deductible_met (1150.0)"]),
    ("accumulators.json", lambda r: r[0].update(year=226),  # a digit lost
     ["0.year", "Input should be greater than or equal to 2000"]),
    ("accumulators.json", lambda r: r[0].update(member_id="M999"),
     ["accumulator for unknown member 'M999'"]),
    ("accumulators.json", lambda r: r[0].update(plan_id="DENTAL-PPO"),
     ["accumulator for M123 on DENTAL-PPO, which has no limits"]),
    # Ben's GOLD-PPO starts in 2027, so 2026 amounts on it are a data error.
    ("accumulators.json", lambda r: r[4].update(plan_id="GOLD-PPO"),
     ["M456 has amounts on GOLD-PPO for 2026 but wasn't on that plan that year"]),
    ("accumulators.json", lambda r: r[0].update(deductible_met=2500.0, oop_met=2600.0),
     ["M123's 2026 amounts on GOLD-PPO are over the individual limits"]),
    # Every person within $2,000, but the family over $4,000: 1150 + 1999 + 1200 + 250.
    ("accumulators.json", lambda r: r[1].update(deductible_met=1999.0, oop_met=1999.0),
     ["family S100's 2026 amounts on GOLD-PPO (deductible 4599.0", "over the family limits"]),
    ("accumulators.json", lambda r: r.append(dict(r[0])),
     ["duplicate key ('M123', 'GOLD-PPO', 2026)"]),
])
def test_a_broken_file_is_refused_with_the_file_and_problem_named(tmp_path, file, change, expected):
    folder = _copy_and_break(tmp_path, file, change)
    with pytest.raises(DataFileError) as err:
        load_payer_data(folder)
    message = str(err.value)
    assert file in message
    for fragment in expected:
        assert fragment in message


# SDET (THE OPPOSITE MISTAKE): a rule that is too strict refuses GOOD data, and the
# broken-file cases above can't notice that. Mutation testing found two such gaps
# ("<" turned into "<=" survived), so these valid edge cases must load.
@pytest.mark.parametrize("file, change", [
    # A one-day coverage: start and end on the same day (both days are inclusive).
    ("members.json", lambda r: r[BEN]["coverages"][2].update(end="2026-01-01")),
    # Asha's vision ends 2026-08-31, the same last day as Ravi's: a dependent's
    # coverage may end WITH the subscriber's. (Meera's must end by then too.)
    ("members.json", lambda r: [r[m]["coverages"][2].update(end="2026-08-31") for m in (ASHA, MEERA)]),
    # M12 step 5: amounts exactly AT a limit are fine (the limit is reached, not passed).
    ("accumulators.json", lambda r: r[0].update(deductible_met=2000.0, oop_met=2000.0)),  # Asha
    ("accumulators.json", lambda r: r[1].update(deductible_met=1400.0, oop_met=1400.0)),  # family = 4000
    # Ben's first GOLD-PPO year: amounts in 2027, the year that coverage starts.
    ("accumulators.json", lambda r: r.append({"member_id": "M456", "plan_id": "GOLD-PPO", "year": 2027,
                                              "deductible_met": 0.0, "oop_met": 30.0})),
], ids=["one-day coverage", "dependent ends with the subscriber", "individual at the limit",
        "family at the limit", "Ben's 2027 plan"])
def test_valid_edge_cases_load(tmp_path, file, change):
    folder = _copy_and_break(tmp_path, file, change)
    assert len(load_payer_data(folder).members) == 5


def test_invalid_json_and_a_missing_file_are_refused_too(tmp_path):
    for name in FILES:
        shutil.copy(DATA_DIR / name, tmp_path / name)
    (tmp_path / "coverage.json").write_text('[{"plan_id": "GOLD-PPO",]')  # stray comma
    # PYTHON (regex): (?s) lets "." match line breaks too; Pydantic's message spans lines.
    with pytest.raises(DataFileError, match=r"(?s)coverage\.json.*Invalid JSON"):
        load_payer_data(tmp_path)

    (tmp_path / "claims.json").unlink()
    with pytest.raises(DataFileError, match=r"claims\.json"):
        load_payer_data(tmp_path)
