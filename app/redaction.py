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
    [NAME]           spaCy's named-entity model (en_core_web_lg, 435 MB): a statistical
                     guess from the words around it, not a list of names
    [PHONE] [EMAIL] [SSN] [PAYMENT_CARD]
                     Presidio's patterns plus checks (SSN number rules, Luhn checksum)
    [MEMBER_ID]      ours: M123, S100. HIPAA lists health plan beneficiary numbers
                     among the identifiers
    [ADDRESS]        ours: the street line, "1420 Oak Street" (step 3b)
    [DATE_OF_BIRTH]  ours: a date right after "born", "DOB" or "date of birth"
    [SSN] also       ours: the last four digits, after "last four" + "SSN" (step 3b)

WHICH spaCy MODEL (step 3b, measured on the eval's tuning set: 14 names, 48 needed terms):
    model   size     names caught   needed terms kept   ms per message
    sm       15 MB   12/14          48/48               1.5
    md       56 MB   14/14          47/48 ("Wegovy" called a person)   1.6
    lg      435 MB   14/14          48/48               1.6
The rule, set before measuring: a bigger model only if it catches more names without
removing needed terms. lg passed; md didn't. The cost is size (the Docker image in
M11), not speed. lg is also Presidio's default. Likely why it's better: md and lg
add word vectors learned from far more text, so a rare name like "Siobhan" is
familiar even though the labeled training data never had it.

MINIMUM NECESSARY CUTS BOTH WAYS: remove what the answer doesn't need, keep what it
does. Measured with the small model on our kind of messages (step 2's probe):
    "C-1005"   -> PERSON      a claim ID, and get_claim_status needs it
    "73721"    -> DATE_TIME   a CPT code, and check_coverage needs it
    "Hodgkin"  -> PERSON      in "Hodgkin lymphoma", a condition
    "max"      -> PERSON      in "out-of-pocket max" (step 3's eval)
So those are ALLOWED (below). The large model gets these sentences right, but the
list stays: a statistical model's mistakes depend on the sentence, and the tools
need these terms. Two kinds of detection are left out on purpose:
    dates in general  "Was my visit on December 1, 2026 covered?" needs the date
    places            "Am I covered in Mexico?" needs the country

SECURITY (only ALLOWED CHARACTERS survive): a name detection has the allowed text
cut out and the rest redacted ("Claim C-2001" -> "[NAME] C-2001"); any other
detection is redacted whole unless it's entirely allowed (see find). Presidio's own
regex allow-list uses search(): a detection merely CONTAINING an allowed word is
let through whole, so allowing "Meera" would let "Meera Smith" out.

KNOWN LIMITS: the name detector is statistical. Step 3's eval found no misses after
step 3b (59 identifiers), but zero misses in 59 only bounds the miss rate below
about 5% (the rule of three: 3/n), and the messages are synthetic. Not caught: a
phone number spelled out ("five one two..."), apartment numbers, a street line
without a suffix ("1420 Oak").

For interviews: "Pseudonymization covers the identities we know; free text needs a
detector. I used Presidio with spaCy, added recognizers for our own identifiers,
and allow-listed the domain terms it got wrong, like claim IDs. Only allowed
characters survive a detection, because Presidio's regex allow-list would let
'Meera Smith' through if 'Meera' were allowed. I picked the spaCy model by
measuring sm, md and lg on a labeled set."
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

SPACY_MODEL = "en_core_web_lg"  # a dependency in pyproject.toml, so no download at runtime

# Presidio's name for each kind -> what the LLM sees instead.
LABELS = {
    "PERSON": "[NAME]",
    "PHONE_NUMBER": "[PHONE]",
    "EMAIL_ADDRESS": "[EMAIL]",
    "US_SSN": "[SSN]",
    "CREDIT_CARD": "[PAYMENT_CARD]",
    "MEMBER_ID": "[MEMBER_ID]",
    "DATE_OF_BIRTH": "[DATE_OF_BIRTH]",
    "STREET_ADDRESS": "[ADDRESS]",
}

# ---- What may stay, even when a detector flags it ----

# Our plan IDs, EXACTLY, from the data. SECURITY: not a loose pattern like
# "WORD-WORD", which would also allow a hyphenated surname ("Smith-Jones").
PLAN_IDS = sorted({c.plan_id for m in data.MEMBERS.values() for c in m.coverages}
                  | {rule.plan_id for rule in data.COVERAGE.values()})

# Conditions named after people. The name counts only when a condition word
# follows: "Hodgkin lymphoma" stays, but "Dr. Bell's office" is still a name.
# A starting list, from medical vocabulary rather than from the eval's misses.
_CONDITIONS = (r"(?:Hodgkin|Crohn|Parkinson|Alzheimer|Huntington|Tourette|Asperger|Graves"
               r"|Hashimoto|Addison|Cushing|Raynaud|Kawasaki|Down|Bell)(?:'s|')?"
               r"\s+(?:disease|syndrome|lymphoma|palsy|disorder|thyroiditis|phenomenon)")

ALLOWED = re.compile("|".join([
    r"\bPERSON_\d+\b",    # step 1's placeholders, if the member types one
    r"\bC-\d{4}\b",       # claim IDs: get_claim_status needs them
    r"\b\d{5}\b",         # CPT codes: check_coverage needs them
    *(r"\b" + re.escape(plan_id) + r"\b" for plan_id in PLAN_IDS),
    r"\b" + _CONDITIONS + r"\b",
    # Plan vocabulary the small model mistook for a name: in "my out-of-pocket max",
    # "max" was a PERSON (step 3's eval). The whole phrase, so a person called Max
    # is still a name.
    r"\bout[-\s]of[-\s]pocket\s+max(?:imum)?\b",
]), re.IGNORECASE)


# ---- Our own recognizers ----

# Presidio applies IGNORECASE to patterns, so "m123" matches too.
MEMBER_ID_RECOGNIZER = PatternRecognizer(
    supported_entity="MEMBER_ID", name="MemberIdRecognizer",
    patterns=[Pattern("member or subscriber ID", r"\b[MS]\d{3}\b", 0.9)])


# The street line of an address (step 3b: the eval's "1420 Oak Street"; Presidio
# has no US address recognizer). A number, one to three words, a street suffix.
# Small words can't be part of the name, so "3 nights at St. Luke's" isn't an
# address. City, state and ZIP aren't redacted: places stay (see the top).
_STREET_WORD = r"(?!(?:at|in|on|to|for|from|of|by|with|and|or|the)\b)[A-Za-z][A-Za-z.'-]*"
_SUFFIX = (r"(?:street|st|avenue|ave|road|rd|drive|dr|lane|ln|boulevard|blvd|court|ct"
           r"|way|place|pl|terrace|ter|circle|cir|parkway|pkwy|highway|hwy)")
STREET_ADDRESS_RECOGNIZER = PatternRecognizer(
    supported_entity="STREET_ADDRESS", name="StreetAddressRecognizer",
    patterns=[Pattern("street line", rf"\b\d{{1,6}}\s+(?:{_STREET_WORD}\s+){{1,3}}{_SUFFIX}\b\.?", 0.6)])


class ContextRecognizer(EntityRecognizer):
    """A value that counts only next to its context words; only the value is redacted.

    WHY A CLASS: Presidio's PatternRecognizer redacts the WHOLE match, which would
    swallow "date of birth is" too. Here the pattern needs the context words, but
    only its named group `value` is redacted:
        "my son's date of birth is 05/10/2014" -> "my son's date of birth is [DATE_OF_BIRTH]"
    """

    def __init__(self, entity: str, pattern: re.Pattern[str], name: str) -> None:
        super().__init__(supported_entities=[entity], name=name)
        self.entity, self.pattern = entity, pattern

    def load(self) -> None:
        pass  # nothing to load: it's one regex

    def analyze(self, text: str, entities: list[str],
                nlp_artifacts: NlpArtifacts | None = None) -> list[RecognizerResult]:
        return [RecognizerResult(self.entity, m.start("value"), m.end("value"), 0.9)
                for m in self.pattern.finditer(text)]


# A date right after "born", "DOB", "date of birth" or "birthday". Any other date
# stays: "Was my visit on December 1, 2026 covered?" needs it.
DATE_OF_BIRTH = re.compile(
    r"\b(?:dob|date\s+of\s+birth|birth\s*date|birthday|born(?:\s+on)?)\b"
    r"[\s:,-]*(?:(?:is|was)\s+)?"
    r"(?P<value>\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}"                     # 05/10/2014
    r"|\d{4}-\d{2}-\d{2}"                                            # 2014-05-10
    r"|[A-Za-z]{3,9}\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}"        # May 10, 2014
    r"|\d{1,2}(?:st|nd|rd|th)?\s+[A-Za-z]{3,9}\.?,?\s+\d{4})",      # 10 May 2014
    re.IGNORECASE)

# The last four digits of an SSN (step 3b: the eval's "the last four of my SSN are
# 1956"). Four digits alone are just a number, a year or a card ending, so BOTH an
# SSN word and "last four" / "ends in" must come before them, in the same sentence,
# in either order, with no other digits between.
_SSN = r"\b(?:ssn|social(?:\s+security)?)\b"
_LAST = r"\b(?:last\s+(?:four|4)|ends?\s+(?:in|with)|ending(?:\s+(?:in|with))?)\b"
_GAP = r"[^.?!\n\d]{0,40}?"
SSN_LAST_FOUR = re.compile(
    rf"(?:{_SSN}{_GAP}{_LAST}|{_LAST}{_GAP}{_SSN}){_GAP}\b(?P<value>\d{{4}})\b",
    re.IGNORECASE)


# Presidio's email check asks tldextract whether the domain is real, and tldextract
# DOWNLOADS the public suffix list (publicsuffix.org) the first time, unless told not
# to. CONCEPT: no hidden network calls in a privacy step. It would make startup
# depend on a website, and the result depend on a list that changes. suffix_list_urls=()
# uses the copy that ships inside tldextract; cache_dir=None writes nothing to disk.
_OFFLINE_DOMAINS = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)


class OfflineEmailRecognizer(EmailRecognizer):
    def validate_result(self, pattern_text: str) -> bool:
        return _OFFLINE_DOMAINS(pattern_text).fqdn != ""


_OTHER_SPACY_LABELS = ["CARDINAL", "DATE", "EVENT", "FAC", "GPE", "LANGUAGE", "LAW", "LOC", "MONEY",
                       "NORP", "ORDINAL", "ORG", "PERCENT", "PRODUCT", "QUANTITY", "TIME", "WORK_OF_ART"]


# PYTHON: @cache runs the function once and returns the same engine afterwards.
# Loading spaCy takes a moment; analyzing a message takes milliseconds.
@cache
def _analyzer() -> AnalyzerEngine:
    nlp_engine = NlpEngineProvider(nlp_configuration={
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "en", "model_name": SPACY_MODEL}],
        # spaCy's English models find 18 kinds of entity (the OntoNotes labels); we
        # use PERSON only. Saying so also stops Presidio from logging a warning on
        # every message ("Entity PRODUCT is not mapped...", seen in step 4a's logs).
        "ner_model_configuration": {
            "model_to_presidio_entity_mapping": {"PERSON": "PERSON"},
            "labels_to_ignore": _OTHER_SPACY_LABELS,
        },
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
        STREET_ADDRESS_RECOGNIZER,
        ContextRecognizer("DATE_OF_BIRTH", DATE_OF_BIRTH, "DateOfBirthRecognizer"),
        ContextRecognizer("US_SSN", SSN_LAST_FOUR, "SsnLastFourRecognizer"),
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


def _outside(span: tuple[int, int], areas: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """The parts of `span` that no area covers.   (0, 12) minus (6, 12) -> [(0, 6)]"""
    pieces = [span]
    for a, b in areas:
        pieces = [part for s, e in pieces
                  for part in ([(s, e)] if b <= s or e <= a        # no overlap: unchanged
                               else [(s, a)] * (s < a) + [(b, e)] * (b < e))]  # cut the area out
    return pieces


def _merge(spans: list[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    """Overlapping detections become ONE redaction (labelled by the first)."""
    merged: list[tuple[int, int, str]] = []
    for start, end, kind in sorted(spans, key=lambda x: (x[0], -x[1])):
        if merged and start < merged[-1][1]:
            first_start, first_end, label = merged[-1]
            merged[-1] = (first_start, max(first_end, end), label)
        else:
            merged.append((start, end, LABELS[kind]))
    return merged


def find(text: str, keep: Iterable[tuple[int, int]] = ()) -> list[tuple[int, int, str]]:
    """WHERE redact() would replace: (start, end, label), in order, overlaps merged.

    keep: spans that must survive, given by step 1: the member's known family names
    (they become PERSON_n next). A detection entirely inside allowed text or a kept
    span is dropped. Otherwise (step 3b):
      - a NAME, which spaCy guesses with fuzzy edges, has the allowed text CUT OUT
        and the rest redacted:
            "Claim C-2001 says denied"  spaCy: "Claim C-2001" is a PERSON
                                        -> "[NAME] C-2001 says denied"  (the claim ID stays)
            Asha: "Meera Smith called"  -> "Meera [NAME] called"  (then "PERSON_4 [NAME]")
      - anything else (email, phone, ...) is an exact pattern match, ONE identifier,
        so it's redacted WHOLE. Measured: cutting it too sent "asha.r@example.com"
        as "PERSON_1[EMAIL]", because step 1 found "asha" inside the email.
    SECURITY: a character survives only if it's inside allowed text or a kept span.
    Step 3's eval scores these spans against labeled identifiers.
    """
    if not text.strip():
        return []
    safe = [m.span() for m in ALLOWED.finditer(text)] + list(keep)
    pieces = []
    for r in _analyzer().analyze(text=text, language="en", entities=list(LABELS)):
        if r.entity_type != "PERSON":
            if not _inside((r.start, r.end), safe):
                pieces.append((r.start, r.end, r.entity_type))
            continue
        for start, end in _outside((r.start, r.end), safe):
            piece = text[start:end]
            if any(ch.isalnum() for ch in piece):  # skip a leftover space or "-"
                lead = len(piece) - len(piece.lstrip())
                pieces.append((start + lead, start + len(piece.rstrip()), r.entity_type))
    return _merge(pieces)


def redact(text: str, keep: Iterable[tuple[int, int]] = ()) -> str:
    """Identifiers in `text` -> [NAME], [PHONE], ...   "Call John at 512-555-0142" -> "Call [NAME] at [PHONE]"."""
    parts, last = [], 0
    for start, end, label in find(text, keep):
        parts += [text[last:start], label]
        last = end
    parts.append(text[last:])
    return "".join(parts)
