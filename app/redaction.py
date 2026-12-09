"""Redact identifiers the member TYPES, before the LLM sees them (M9 step 2).

CONCEPT (REDACTION of free text): step 1 (app/privacy.py) replaces the names we
KNOW, the member's family. But a member can type anything:

    the member types:     "Can John Smith pick up Meera's card? Call me at 512-555-0142"
    1. redact (here):     "Can [NAME] pick up Meera's card? Call me at [PHONE]"
    2. pseudonymize:      "Can [NAME] pick up PERSON_4's card? Call me at [PHONE]"

Redaction can't be undone: no key, nobody gets "512-555-0142" back. That's the
point: the answer never needs it (the tools know who the member is from the login).
Meera stays for step 1 because the agent needs to tell family members apart.

DETECTORS. Presidio is a framework that runs RECOGNIZERS over a text and returns
spans (start, end, kind, score). We run only these:
    [NAME]           spaCy's named-entity model (en_core_web_sm, 12 MB): a statistical
                     guess from the words around it, not a list of names
    [PHONE] [EMAIL] [SSN] [PAYMENT_CARD]
                     Presidio's patterns plus checks (SSN number rules, Luhn checksum)
    [MEMBER_ID]      ours: M123, S100. HIPAA lists health plan beneficiary numbers
                     among the identifiers
    [DATE_OF_BIRTH]  ours: a date right after "born", "DOB" or "date of birth"

MINIMUM NECESSARY CUTS BOTH WAYS: remove what the answer doesn't need, keep what it
does. Measured on our kind of messages (scratchpad probe, 24 sentences):
    "C-1005"   -> PERSON      a claim ID, and get_claim_status needs it
    "73721"    -> DATE_TIME   a CPT code, and check_coverage needs it
    "Hodgkin"  -> PERSON      in "Hodgkin lymphoma", a condition
So those are ALLOWED (below). And two kinds of detection are left out on purpose:
    dates in general  "Was my visit on December 1, 2026 covered?" needs the date
    places            "Am I covered in Mexico?" needs the country

SECURITY (the allow-list is checked against the WHOLE detection): a detection is
dropped only if it lies entirely inside allowed text. Presidio's own regex
allow-list uses search(): a detection merely CONTAINING an allowed word is let
through, so allowing "Meera" would let "Meera Smith" out whole.

KNOWN LIMITS: the name detector is statistical. It misses some names and flags some
words that aren't names; how often is what step 3 measures. Spelling a phone
number out in words ("five one two...") isn't caught.

For interviews: "Pseudonymization covers the identities we know; free text needs a
detector. I used Presidio with a small spaCy model, added recognizers for our own
identifiers, and allow-listed the domain terms it got wrong: claim IDs and CPT
codes. The allow-list is matched on the whole span, because Presidio's regex
allow-list would let 'Meera Smith' through if 'Meera' were allowed."
"""

import re
from collections.abc import Iterable
from functools import cache

import tldextract
from presidio_analyzer import (
    AnalyzerEngine,
    EntityRecognizer,
    Pattern,
    PatternRecognizer,
    RecognizerRegistry,
    RecognizerResult,
)
from presidio_analyzer.nlp_engine import NlpArtifacts, NlpEngineProvider
from presidio_analyzer.predefined_recognizers import (
    CreditCardRecognizer,
    EmailRecognizer,
    PhoneRecognizer,
    SpacyRecognizer,
    UsSsnRecognizer,
)

from app import data

SPACY_MODEL = "en_core_web_sm"  # a dependency in pyproject.toml, so no download at runtime

# Presidio's name for each kind -> what the LLM sees instead.
LABELS = {
    "PERSON": "[NAME]",
    "PHONE_NUMBER": "[PHONE]",
    "EMAIL_ADDRESS": "[EMAIL]",
    "US_SSN": "[SSN]",
    "CREDIT_CARD": "[PAYMENT_CARD]",
    "MEMBER_ID": "[MEMBER_ID]",
    "DATE_OF_BIRTH": "[DATE_OF_BIRTH]",
}

# ---- What may stay, even when a detector flags it ----

# Our plan IDs, EXACTLY, from the data. SECURITY: not a loose pattern like
# "WORD-WORD", which would also allow a hyphenated surname ("Smith-Jones").
PLAN_IDS = sorted({c.plan_id for m in data.MEMBERS.values() for c in m.coverages}
                  | {rule.plan_id for rule in data.COVERAGE.values()})

# Conditions named after people. The name counts only when a condition word
# follows: "Hodgkin lymphoma" stays, but "Dr. Bell's office" is still a name.
# A starting list; step 3's eval shows what's missing.
_CONDITIONS = (r"(?:Hodgkin|Crohn|Parkinson|Alzheimer|Huntington|Tourette|Asperger|Graves"
               r"|Hashimoto|Addison|Cushing|Raynaud|Kawasaki|Down|Bell)(?:'s|')?"
               r"\s+(?:disease|syndrome|lymphoma|palsy|disorder|thyroiditis|phenomenon)")

ALLOWED = re.compile("|".join([
    r"\bPERSON_\d+\b",    # step 1's placeholders, if the member types one
    r"\bC-\d{4}\b",       # claim IDs: get_claim_status needs them
    r"\b\d{5}\b",         # CPT codes: check_coverage needs them
    *(r"\b" + re.escape(plan_id) + r"\b" for plan_id in PLAN_IDS),
    r"\b" + _CONDITIONS + r"\b",
]), re.IGNORECASE)


# ---- Our own recognizers ----

# Presidio applies IGNORECASE to patterns, so "m123" matches too.
MEMBER_ID_RECOGNIZER = PatternRecognizer(
    supported_entity="MEMBER_ID", name="MemberIdRecognizer",
    patterns=[Pattern("member or subscriber ID", r"\b[MS]\d{3}\b", 0.9)])


class DateOfBirthRecognizer(EntityRecognizer):
    """A date right after "born", "DOB", "date of birth" or "birthday".

    WHY A CLASS: Presidio's PatternRecognizer redacts the WHOLE match, which would
    swallow "date of birth is" too. Here the context words must be there, but only
    the date (the named group) is redacted:
        "my son's date of birth is 05/10/2014" -> "my son's date of birth is [DATE_OF_BIRTH]"
    Any other date stays: "Was my visit on December 1, 2026 covered?" needs it.
    """

    PATTERN = re.compile(
        r"\b(?:dob|date\s+of\s+birth|birth\s*date|birthday|born(?:\s+on)?)\b"
        r"[\s:,-]*(?:(?:is|was)\s+)?"
        r"(?P<date>\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}"                     # 05/10/2014
        r"|\d{4}-\d{2}-\d{2}"                                            # 2014-05-10
        r"|[A-Za-z]{3,9}\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}"        # May 10, 2014
        r"|\d{1,2}(?:st|nd|rd|th)?\s+[A-Za-z]{3,9}\.?,?\s+\d{4})",      # 10 May 2014
        re.IGNORECASE)

    def __init__(self) -> None:
        super().__init__(supported_entities=["DATE_OF_BIRTH"], name="DateOfBirthRecognizer")

    def load(self) -> None:
        pass  # nothing to load: it's one regex

    def analyze(self, text: str, entities: list[str],
                nlp_artifacts: NlpArtifacts | None = None) -> list[RecognizerResult]:
        return [RecognizerResult("DATE_OF_BIRTH", m.start("date"), m.end("date"), 0.9)
                for m in self.PATTERN.finditer(text)]


# Presidio's email check asks tldextract whether the domain is real, and tldextract
# DOWNLOADS the public suffix list (publicsuffix.org) the first time, unless told not
# to. CONCEPT: no hidden network calls in a privacy step. It would make startup
# depend on a website, and the result depend on a list that changes. suffix_list_urls=()
# uses the copy that ships inside tldextract; cache_dir=None writes nothing to disk.
_OFFLINE_DOMAINS = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)


class OfflineEmailRecognizer(EmailRecognizer):
    def validate_result(self, pattern_text: str) -> bool:
        return _OFFLINE_DOMAINS(pattern_text).fqdn != ""


# PYTHON: @cache runs the function once and returns the same engine afterwards.
# Loading spaCy takes a moment; analyzing a message takes milliseconds.
@cache
def _analyzer() -> AnalyzerEngine:
    nlp_engine = NlpEngineProvider(nlp_configuration={
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "en", "model_name": SPACY_MODEL}],
    }).create_engine()
    # Only the recognizers we chose. Presidio's defaults also include driver's
    # licence and bank-number patterns that flag plain numbers like CPT codes.
    registry = RecognizerRegistry(supported_languages=["en"], recognizers=[
        SpacyRecognizer(supported_entities=["PERSON"]),
        PhoneRecognizer(),
        OfflineEmailRecognizer(),
        UsSsnRecognizer(),
        CreditCardRecognizer(),
        MEMBER_ID_RECOGNIZER,
        DateOfBirthRecognizer(),
    ])
    return AnalyzerEngine(nlp_engine=nlp_engine, registry=registry, supported_languages=["en"])


def warm_up() -> None:
    """Load the model before the first request (called at startup, like policy_search.warm_up).

    FAIL FAST: if the spaCy model isn't installed, the server refuses to start.
    """
    _analyzer().analyze(text="warm up", language="en", entities=["PERSON"])


def _inside(span: tuple[int, int], areas: Iterable[tuple[int, int]]) -> bool:
    start, end = span
    return any(a <= start and end <= b for a, b in areas)


def _merge(results: list[RecognizerResult]) -> list[tuple[int, int, str]]:
    """Overlapping detections become ONE redaction (labelled by the first)."""
    spans: list[tuple[int, int, str]] = []
    for r in sorted(results, key=lambda r: (r.start, -r.end)):
        if spans and r.start < spans[-1][1]:
            start, end, label = spans[-1]
            spans[-1] = (start, max(end, r.end), label)
        else:
            spans.append((r.start, r.end, LABELS[r.entity_type]))
    return spans


def find(text: str, keep: Iterable[tuple[int, int]] = ()) -> list[tuple[int, int, str]]:
    """WHERE redact() would replace: (start, end, label), in order, overlaps merged.

    keep: spans that must survive, given by step 1: the member's known family names
    (they become PERSON_n next). A detection is dropped only if it lies entirely
    inside a kept span or allowed text.
        Asha:  "Meera Smith called"  "Meera" is kept, but the detection is
               "Meera Smith", which isn't inside it -> [(0, 11, "[NAME]")]
    Step 3's eval scores these spans against labeled identifiers.
    """
    if not text.strip():
        return []
    safe = [m.span() for m in ALLOWED.finditer(text)] + list(keep)
    found = [r for r in _analyzer().analyze(text=text, language="en", entities=list(LABELS))
             if not _inside((r.start, r.end), safe)]
    return _merge(found)


def redact(text: str, keep: Iterable[tuple[int, int]] = ()) -> str:
    """Identifiers in `text` -> [NAME], [PHONE], ...   "Meera Smith called" -> "[NAME] called"."""
    parts, last = [], 0
    for start, end, label in find(text, keep):
        parts += [text[last:start], label]
        last = end
    parts.append(text[last:])
    return "".join(parts)
