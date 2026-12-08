"""Fake payer data: a stand-in for the real member, claims and coverage systems.

M12 step 1: the data now lives in JSON files (data/payer/), one per "system", and
is VALIDATED with Pydantic models when the app starts. All names are synthetic, so
no real PHI (protected health information) is ever used.

CONCEPT (data out of code): in production these are separate services: a member
database, a claims API, a benefits/coverage engine. Our JSON files play those
roles. The code no longer changes when the data does, and the next M12 steps
(families, coverage dates, accumulators) mostly add fields to these files.

CONCEPT (validate at the BOUNDARY, fail fast): data from outside the code (a file,
an API, a database) is UNTRUSTED until checked, like the LLM's tool arguments.
We check it ONCE, where it enters (here, at startup), against a schema (the
Pydantic models below). Every later line of code can then trust it. A bad file
stops the server from starting, with the file, record and field named. Real
message for a typo in Ravi's record (record 1), "share_" for "shares_":
    DataFileError: data/payer/members.json: 1 validation error for
                   list[function-after[_check_fields(), Member]]
    1.share_claims_with_subscriber
      Extra inputs are not permitted [type=extra_forbidden, input_value=True, input_type=bool]
(The "function-after[...]" part is Pydantic naming the model together with its
custom validator. "1.share_claims_with_subscriber" = record 1, that field.)
Better than finding out from a member's wrong answer weeks later.
"Parse, don't validate": the result is TYPED objects (member.date_of_birth), not
dicts (member["date_of_birth"]), so the editor flags a typo before the code even runs.

For interviews: "Data from outside the code is validated once at the boundary
with a schema, failing fast at startup with the file and field named. After that,
the code works with typed, trusted objects."

NOTE: JSON has no comments, so the explanations of each field (deductible, CPT
code, coinsurance...) live in the models below, which document the files' format.
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "payer"


# =============================================================================
# The schema: one model per kind of record
# =============================================================================
# CONCEPT (the three settings below, each closing a real hole):
#   extra="forbid"  an unknown field is an ERROR, not silently ignored. Without it, a
#                   typo like "share_claims_with_subscriber": true would be dropped,
#                   and the real field would default to False: Ravi's permission
#                   would silently disappear (no error, just a wrong refusal).
#   strict=True     no type guessing: the string "2000" is rejected for a number
#                   (a JSON number 2000 is still fine for a float). In a data file, a
#                   quoted number is a bug at the source, not something to fix up.
#   frozen=True     records can't be changed after loading: a tool can't overwrite
#                   member data by accident (member.deductible_met = 0 raises).
#                   The request models in schemas.py are NOT strict: JSON from a
#                   client is coerced as usual. Strictness is a choice per boundary.
_STRICT = ConfigDict(extra="forbid", strict=True, frozen=True)

CoverageKind = Literal["medical", "dental", "vision"]


class Coverage(BaseModel):
    """One ENROLLMENT: a person on one plan, from one date to another (M12 step 4).

    CONCEPT (healthcare domain, ELIGIBILITY): coverage isn't a yes/no fact about a
    person, it's a DATE RANGE per kind of plan. It starts on an EFFECTIVE date and
    may end on a TERMINATION date (leaving the job, dropping a plan, switching plans
    at open enrollment). "Is Ben covered by GOLD-PPO?" has no answer without "ON
    WHICH DATE?": no on 2026-12-08, yes from 2027-01-01. Plans check eligibility on
    the date of service before paying any claim.
    Real enrollment files (X12 834) carry exactly this: a coverage type, a plan, and
    start/end dates per person.
    """
    model_config = _STRICT

    kind: CoverageKind
    plan_id: str
    start: date               # first covered day
    end: date | None = None   # LAST covered day (inclusive); null = no end planned

    @model_validator(mode="after")
    def _ends_after_it_starts(self) -> "Coverage":
        if self.end is not None and self.end < self.start:
            raise ValueError(f"{self.kind} coverage ends ({self.end}) before it starts ({self.start})")
        return self


class Member(BaseModel):
    model_config = _STRICT

    member_id: str = Field(pattern=r"^M\d{3}$")  # e.g. "M123"
    # CONCEPT (healthcare domain, M12 step 2): the SUBSCRIBER holds the coverage,
    # usually the employee. DEPENDENTS (a spouse, children up to 26) are covered
    # under the subscriber's plan. Everyone has their OWN member_id; the shared
    # subscriber_id links a family. (Same as the FAQ section "What is the difference
    # between a subscriber and a dependent?") Our families:
    #   S100: Asha (self), Ravi (spouse), Arjun (child), Meera (child)
    #   S200: Ben (self), alone ("employee only" coverage)
    # Real enrollment files (the X12 834 standard) use numeric relationship codes;
    # plain words are clearer here.
    subscriber_id: str = Field(pattern=r"^S\d{3}$")  # e.g. "S100"
    relationship: Literal["self", "spouse", "child"]  # to the subscriber; "self" = IS the subscriber
    name: str = Field(min_length=1)
    # M12 step 3: the AGE decides who may see this member's claims (app/access.py).
    # In the JSON as "YYYY-MM-DD" (ISO 8601). Strict mode refuses "10/05/2014":
    # 10 May or 5 October? An ambiguous date is a classic data bug.
    # We store the birth date, never an age: an age is out of date on the next birthday.
    date_of_birth: date
    # M12 step 3: the "written permission" from the FAQ ("Can I see my dependents'
    # claims?"): an ADULT dependent lets the subscriber see their claims. Ravi has
    # given it; Arjun hasn't. Default False: private unless the member opts in.
    shares_claims_with_subscriber: bool = False
    # CONCEPT (healthcare domain): medical, dental and vision are usually SEPARATE
    # plans, each with its own rules, deductible and ID card. Ben has no vision plan,
    # so Ben must never get vision answers.
    # ENROLLMENT IS PER PERSON: Arjun is on the family's medical and dental plans,
    # but not vision. A dependent can be on FEWER of the subscriber's plans, never on
    # a plan (or on dates) the subscriber doesn't have (see _check_families below).
    # M12 step 4: a LIST of dated enrollments replaces the three plan fields
    # (plan_id, dental_plan_id, vision_plan_id), because one person can have two
    # medical plans over time. Ben's list:
    #   medical SILVER-HMO  2026-01-01 .. 2026-12-31
    #   medical GOLD-PPO    2027-01-01 .. (no end)     <- switched at open enrollment
    #   dental  DENTAL-PPO  2026-01-01 .. (no end)
    # Which plan applies TODAY is a question for app/eligibility.py, not a field.
    coverages: list[Coverage] = Field(min_length=1)
    # CONCEPT (healthcare domain): the DEDUCTIBLE is what the member pays each year
    # before the plan starts sharing costs. "met" = already paid this year.
    # Per PERSON on our plans ("The annual deductible is $2,000 per person", GOLD-PPO),
    # so each of Asha's family has their own $2,000. Family totals come in step 5.
    deductible_total: float = Field(ge=0)
    deductible_met: float = Field(ge=0)

    # PYDANTIC: a model_validator(mode="after") runs once all fields are valid, for
    # rules that involve SEVERAL fields. Raising ValueError makes it a validation error.
    @model_validator(mode="after")
    def _check_fields(self) -> "Member":
        if self.deductible_met > self.deductible_total:
            raise ValueError(f"deductible_met ({self.deductible_met}) is more than "
                             f"deductible_total ({self.deductible_total})")
        # M12 step 4: never two plans of the same kind on the same day. Two medical
        # plans overlapping = which one pays? (Real life has "coordination of
        # benefits" for two plans from DIFFERENT employers; one employer, one plan.)
        # PYTHON: sorted by start date, each coverage must END before the next STARTS.
        for kind in ("medical", "dental", "vision"):
            spans = sorted((c for c in self.coverages if c.kind == kind), key=lambda c: c.start)
            # PYTHON: zip(spans, spans[1:]) pairs each item with the next one.
            for earlier, later in zip(spans, spans[1:]):
                if earlier.end is None or earlier.end >= later.start:
                    raise ValueError(f"two {kind} coverages overlap: {earlier.plan_id} "
                                     f"(from {earlier.start}) and {later.plan_id} (from {later.start})")
        return self


class Claim(BaseModel):
    model_config = _STRICT

    claim_id: str = Field(pattern=r"^C-\d{4}$")  # e.g. "C-1001"
    # CONCEPT: every claim stores its OWNER. get_claim_status compares it with the
    # logged-in member to decide whether the caller may see it (authorization).
    member_id: str
    service: str = Field(min_length=1)
    status: Literal["paid", "pending", "denied"]  # TYPING: only these exact strings
    billed: float = Field(ge=0)
    # Required, but may be null: null = not decided yet (pending). Required on
    # purpose, so a forgotten field is an error rather than a silent "pending".
    member_owes: float | None = Field(ge=0)

    @model_validator(mode="after")
    def _owes_matches_status(self) -> "Claim":
        # A pending claim has no amount yet; a decided one must have one.
        if (self.status == "pending") != (self.member_owes is None):
            raise ValueError(f"member_owes must be null exactly when status is 'pending' "
                             f"(status={self.status!r}, member_owes={self.member_owes})")
        if self.member_owes is not None and self.member_owes > self.billed:
            raise ValueError(f"member_owes ({self.member_owes}) is more than billed ({self.billed})")
        return self


class CoverageRule(BaseModel):
    """One (plan, procedure) coverage rule.

    CONCEPT (healthcare domain):
      - CPT codes identify procedures: 73721 = MRI of a lower-limb joint, 97110 =
        physical therapy. (Real ones can also end in a letter; ignored for the MVP.)
      - prior_auth = the plan must approve the procedure BEFORE it happens.
      - coinsurance = the member pays a PERCENTAGE after the deductible, written as a
        fraction: 0.20 = 20%. The le=1 check catches the classic slip of writing 20.
      - copay = the member pays a FIXED amount per visit.
    """
    model_config = _STRICT

    plan_id: str
    cpt_code: str = Field(pattern=r"^\d{5}$")
    covered: bool
    prior_auth: bool | None = None
    coinsurance: float | None = Field(default=None, ge=0, le=1)
    copay: float | None = Field(default=None, ge=0)


# =============================================================================
# Loading: read each file, validate it, index it, check links between files
# =============================================================================
class DataFileError(Exception):
    """A data file is missing, isn't valid JSON, or breaks the schema."""


# PYTHON: dataclass(frozen=True) = a small read-only bundle of values (see llm_agent.py).
@dataclass(frozen=True)
class PayerData:
    members: dict[str, Member]                      # member_id -> Member
    claims: dict[str, Claim]                        # claim_id -> Claim
    coverage: dict[tuple[str, str], CoverageRule]   # (plan_id, cpt_code) -> rule


# PYDANTIC: a TypeAdapter validates types that aren't a BaseModel, like list[Member].
# Built ONCE here, with each type written out, because:
#   - building one has a cost (Pydantic prepares its validator), so reuse it;
#   - the type checker can see the real type. TypeAdapter(list[model]) with `model`
#     a variable works at runtime, but Pylance can't tell what type that is and
#     reports "Variable not allowed in type expression" (it did, before this fix).
_MEMBERS_ADAPTER = TypeAdapter(list[Member])
_CLAIMS_ADAPTER = TypeAdapter(list[Claim])
_COVERAGE_ADAPTER = TypeAdapter(list[CoverageRule])


# PYTHON: `def f[T](...)` is Python 3.12 generic syntax (as in tools.run_tool): T is
# "whatever the adapter holds", so _read(path, _MEMBERS_ADAPTER) returns list[Member].
def _read[T](path: Path, adapter: TypeAdapter[list[T]]) -> list[T]:
    """Validate one file: a JSON list of records, each checked against its model."""
    try:
        # validate_json parses AND validates in one go; an error says which record
        # (by position, from 0) and which field: "0.vison_plan_id".
        return adapter.validate_json(path.read_bytes())
    except (OSError, ValidationError) as e:
        # Add the FILE to the message: Pydantic only knows the type, not the file.
        # `from e` keeps the original error attached, for the full traceback.
        raise DataFileError(f"{path}: {e}") from e


def _index[T, K](records: list[T], key: Callable[[T], K], path: Path) -> dict[K, T]:
    """Build {key: record}, refusing duplicate keys.

    CONCEPT: the files are LISTS of records with the ID inside, not JSON objects
    keyed by ID, because a JSON object with a repeated key silently keeps the LAST
    one: {"M123": {..GOLD..}, "M123": {..SILVER..}} loads as just the SILVER record.
    With a list, we see both and can refuse.
    """
    indexed: dict[K, T] = {}
    for record in records:
        k = key(record)
        if k in indexed:
            raise DataFileError(f"{path}: duplicate key {k!r}")
        indexed[k] = record
    return indexed


def load_payer_data(directory: Path = DATA_DIR) -> PayerData:
    """Load and validate members.json, claims.json and coverage.json from `directory`."""
    members_file, claims_file, coverage_file = (
        directory / "members.json", directory / "claims.json", directory / "coverage.json")

    members = _index(_read(members_file, _MEMBERS_ADAPTER), lambda m: m.member_id, members_file)
    claims = _index(_read(claims_file, _CLAIMS_ADAPTER), lambda c: c.claim_id, claims_file)
    coverage = _index(_read(coverage_file, _COVERAGE_ADAPTER),
                      lambda r: (r.plan_id, r.cpt_code), coverage_file)

    # CONCEPT (REFERENTIAL INTEGRITY): a check ACROSS files, which no single model can
    # do. A claim whose owner doesn't exist would be invisible to everyone (an orphan),
    # and usually means a typo in member_id. A database enforces this with a FOREIGN
    # KEY; with files, we check it ourselves.
    for claim in claims.values():
        if claim.member_id not in members:
            raise DataFileError(f"{claims_file}: claim {claim.claim_id} belongs to "
                                f"unknown member {claim.member_id!r}")
    _check_families(members, members_file)

    return PayerData(members=members, claims=claims, coverage=coverage)


def _check_families(members: dict[str, Member], path: Path) -> None:
    """M12 step 2: rules about a FAMILY, which no single record can check.

    For each subscriber_id:
      - exactly one "self" (the subscriber). None = nobody holds the coverage;
        two = whose plan is it?
      - at most one "spouse".
      - every coverage of a dependent sits INSIDE a coverage of the subscriber: same
        kind, same plan, within its dates (step 4). Dependents are covered UNDER the
        subscriber's enrollment, so these are data errors:
          Ravi on SILVER-HMO while Asha is on GOLD-PPO      (different plan)
          Ravi's medical starting 2025-06-01, Asha's 2026-01-01   (before the subscriber's)
          Meera on VISION-PLUS in Ben's family              (Ben has no vision coverage)
    """
    # PYTHON: group the members by subscriber_id: {"S100": [Asha, Ravi, ...], "S200": [Ben]}.
    # setdefault(key, []) returns the list for that key, creating it the first time.
    families: dict[str, list[Member]] = {}
    for member in members.values():
        families.setdefault(member.subscriber_id, []).append(member)

    for subscriber_id, family in families.items():
        selves = [m for m in family if m.relationship == "self"]
        if len(selves) != 1:
            raise DataFileError(f"{path}: family {subscriber_id} has {len(selves)} members with "
                                f"relationship 'self' (it needs exactly 1, the subscriber)")
        if sum(m.relationship == "spouse" for m in family) > 1:
            raise DataFileError(f"{path}: family {subscriber_id} has more than one spouse")

        subscriber = selves[0]
        for dependent in family:
            if dependent is subscriber:
                continue
            for cov in dependent.coverages:
                # PYTHON: any(...) is True if at least one item is True (stops at the first).
                if not any(_inside(cov, sub) for sub in subscriber.coverages):
                    raise DataFileError(
                        f"{path}: {dependent.member_id}'s {cov.kind} coverage on {cov.plan_id} "
                        f"({cov.start} to {cov.end or 'no end'}) isn't inside a {cov.kind} "
                        f"coverage of subscriber {subscriber.member_id} on the same plan")


def _inside(inner: Coverage, outer: Coverage) -> bool:
    """Same kind and plan, and inner's dates fall within outer's (None = no end)."""
    if (inner.kind, inner.plan_id) != (outer.kind, outer.plan_id) or inner.start < outer.start:
        return False
    if outer.end is None:
        return True  # the subscriber's coverage has no end: anything later fits
    return inner.end is not None and inner.end <= outer.end


# Loaded ONCE, when this module is first imported (the server's startup, since
# main.py imports tools.py, which imports this). A bad file stops the start right
# here. It's 3 small files (well under a millisecond), so unlike the classifier and
# the embedding model, there's no reason to defer it to the lifespan function.
_DATA = load_payer_data()

# The same three names as before step 1, so the rest of the app reads data the same
# way: data.MEMBERS["M123"].name (typed attributes now, instead of ["name"]).
MEMBERS = _DATA.members
CLAIMS = _DATA.claims
COVERAGE = _DATA.coverage


def family_of(member_id: str) -> list[Member]:
    """Everyone covered under the same subscriber as this member, subscriber first.

    family_of("M124") (Ravi) -> [Asha, Ravi, Arjun, Meera];  family_of("M456") -> [Ben].
    """
    subscriber_id = MEMBERS[member_id].subscriber_id
    family = [m for m in MEMBERS.values() if m.subscriber_id == subscriber_id]
    # PYTHON: sort with a key; False sorts before True, so "self" comes first, and
    # sorted() keeps the file order for the rest (it's a STABLE sort).
    return sorted(family, key=lambda m: m.relationship != "self")
