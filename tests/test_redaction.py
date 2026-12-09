"""Redaction of what the member types (M9 step 2).

SDET: two kinds of tests here.
  - The REAL detector (spaCy + Presidio) on sentences we measured: does it catch
    names, phone numbers, SSNs...? These pin the model's behaviour on known cases;
    step 3 measures it on many more.
  - A STUB detector that flags every word: tests OUR logic (allow-list, kept names,
    whole-span rule, overlaps) whatever the model happens to flag.
"""

import json
import re
import threading

import pytest
from fastapi.testclient import TestClient
from presidio_analyzer import RecognizerResult

from app import graph_agent, llm_agent, privacy, redaction
from app.main import app
from app.privacy import outgoing, pseudonyms_for
from tests.conftest import ask, text_reply, tool_reply

ASHA, RAVI = "M123", "M124"


def _for(member_id: str, text: str) -> str:
    """What the LLM gets for a message `member_id` typed: redacted, then pseudonymized."""
    [sent] = outgoing([{"role": "user", "content": text}], pseudonyms_for(member_id))
    return sent["content"]


# ---- The real detector ----

@pytest.mark.parametrize("text, expected", [
    ("Can my neighbour John Smith pick up my card?", "Can my neighbour [NAME] pick up my card?"),
    ("Dr. Patel billed me", "Dr. [NAME] billed me"),
    ("Call me at 512-555-0142", "Call me at [PHONE]"),
    ("email asha.rao@example.com", "email [EMAIL]"),
    ("ssn 372-84-1956", "ssn [SSN]"),
    ("card 4111 1111 1111 1111", "card [PAYMENT_CARD]"),
    ("my member id is M123, subscriber s100", "my member id is [MEMBER_ID], subscriber [MEMBER_ID]"),
    ("my son's date of birth is 05/10/2014", "my son's date of birth is [DATE_OF_BIRTH]"),
    ("he was born on November 2, 1979", "he was born on [DATE_OF_BIRTH]"),
    ("DOB: 2006-02-20", "DOB: [DATE_OF_BIRTH]"),
    ("born 10 May 2014", "born [DATE_OF_BIRTH]"),
    # step 3b, from the eval's misses:
    ("the last four of my SSN are 1956", "the last four of my SSN are [SSN]"),
    ("my social ends in 1956", "my social ends in [SSN]"),
    ("I live at 1420 Oak Street, Austin, TX", "I live at [ADDRESS], Austin, TX"),
    ("we moved to 3305 riverside dr.", "we moved to [ADDRESS]"),
    ("Can Siobhan O'Connor at the front desk get my claim info?", "Can [NAME] at the front desk get my claim info?"),
    ("my sister maria lopez wants to join my plan", "my sister [NAME] wants to join my plan"),
])
def test_identifiers_are_redacted(text, expected):
    assert redaction.redact(text) == expected


@pytest.mark.parametrize("text", [
    "Is claim C-1005 paid?",                                  # the small model called "C-1005" a PERSON
    "I saw the doctor on December 1, 2026, was it covered?",  # a date the answer needs
    "Am I covered in Mexico?",                                # a place the answer needs
    "Is Alzheimer's care covered? What about Hodgkin lymphoma?",  # the small model: "Hodgkin" a PERSON
    "Is IVF covered?",
    "Is Wegovy covered for weight loss on SILVER-HMO?",       # the medium model: "Wegovy" a PERSON
    # look like an SSN ending or an address, but aren't:
    "my card ends in 1111",
    "the last 4 visits cost 1956 dollars",
    "I spent 3 nights at St. Luke's Hospital",
    "",
    "   ",
])
def test_what_the_answer_needs_stays(text):
    assert redaction.redact(text) == text


def test_known_family_names_survive_for_step_1():
    assert _for(ASHA, "Is Meera's claim C-1005 paid?") == "Is PERSON_4's claim C-1005 paid?"
    # Without the key, Meera is just a name: redacted.
    assert redaction.redact("Is Meera's claim C-1005 paid?") == "Is [NAME]'s claim C-1005 paid?"


@pytest.mark.parametrize("member_id, text, expected", [
    (ASHA, "Mrs. Rao called about the bill", "Mrs. [NAME] called about the bill"),  # a surname alone
    (ASHA, "Meera Smith called", "PERSON_4 [NAME] called"),  # the known part is cut out (step 3b)
    (RAVI, "Asha and Meera", "PERSON_1 and [NAME]"),     # Ravi may not know who Meera is
])
def test_names_outside_the_key_are_redacted(member_id, text, expected):
    assert _for(member_id, text) == expected


def test_an_identifier_found_by_a_pattern_is_redacted_whole():
    # "asha" inside the email is a known name; cutting it out sent "PERSON_1[EMAIL]"
    # (measured in step 3b). A pattern match is ONE identifier: all or nothing.
    assert _for(ASHA, "My email is asha.r@example.com") == "My email is [EMAIL]"


def test_a_disease_named_after_a_person_needs_the_disease_word():
    assert redaction.redact("Dr. Bell's office sent a bill") == "Dr. [NAME]'s office sent a bill"


def test_the_email_check_never_downloads():
    # SECURITY: tldextract's default downloads the public suffix list; ours uses the
    # bundled copy. The registry must hold OUR email recognizer, not Presidio's.
    assert redaction._OFFLINE_DOMAINS.suffix_list_urls == ()
    emails = [r for r in redaction._analyzer().registry.recognizers if "EMAIL_ADDRESS" in r.supported_entities]
    assert [type(r) for r in emails] == [redaction.OfflineEmailRecognizer]


# ---- Our logic, with a stub detector that flags every word ----

class FlagEveryWord:
    def analyze(self, text: str, language: str, entities: list[str]) -> list[RecognizerResult]:
        return [RecognizerResult("PERSON", m.start(), m.end(), 0.85) for m in re.finditer(r"[\w'-]+", text)]


@pytest.fixture
def flag_every_word(monkeypatch):
    # "Patch where it's looked up": redact() calls the module-level _analyzer().
    monkeypatch.setattr(redaction, "_analyzer", FlagEveryWord)


def test_allowed_terms_survive_any_detection(flag_every_word):
    text = "73721 C-1005 GOLD-PPO dental-ppo PERSON_4 Hodgkin lymphoma out-of-pocket max"
    assert redaction.redact(text) == text


@pytest.mark.parametrize("text, expected", [
    ("GOLD-PPO-Smith", "GOLD-PPO[NAME]"),  # the plan ID is cut out, the rest redacted
    ("Smith-Jones", "[NAME]"),             # shaped like a plan ID, isn't one
    ("C-1005x", "[NAME]"),                 # not a claim ID: the pattern must match whole
    ("Bell", "[NAME]"),                    # a condition name only counts with the condition word
    ("Max", "[NAME]"),                     # only "out-of-pocket max" is plan vocabulary
    ("other words", "[NAME] [NAME]"),
])
def test_only_allowed_characters_survive(flag_every_word, text, expected):
    assert redaction.redact(text) == expected


def test_kept_spans_survive_and_the_rest_is_redacted(flag_every_word):
    assert redaction.redact("Meera Smith", keep=[(0, 5)]) == "Meera [NAME]"


class FlagAllAsOneName:
    def analyze(self, text: str, language: str, entities: list[str]) -> list[RecognizerResult]:
        return [RecognizerResult("PERSON", 0, len(text), 0.85)]


@pytest.mark.parametrize("text, keep, expected", [
    ("Claim C-2001", [], "[NAME] C-2001"),   # the small model's "Claim C-2001" (step 3's eval)
    ("Meera Smith", [(0, 5)], "Meera [NAME]"),
    ("Meera ", [(0, 5)], "Meera "),          # only a space would be left: nothing to redact
    ("C-2001 - ", [], "C-2001 - "),          # only punctuation would be left
])
def test_allowed_text_is_cut_out_of_a_name_detection(monkeypatch, text, keep, expected):
    monkeypatch.setattr(redaction, "_analyzer", FlagAllAsOneName)
    assert redaction.redact(text, keep=keep) == expected


def test_a_pattern_detection_isnt_cut(monkeypatch):
    class Email:
        def analyze(self, text, language, entities):
            return [RecognizerResult("EMAIL_ADDRESS", 0, len(text), 1.0)]
    monkeypatch.setattr(redaction, "_analyzer", Email)
    assert redaction.redact("asha.r@example.com", keep=[(0, 4)]) == "[EMAIL]"
    assert redaction.redact("C-2001", keep=[]) == "C-2001"  # entirely allowed: dropped


def test_overlapping_detections_become_one_redaction(monkeypatch):
    class Overlapping:
        def analyze(self, text, language, entities):
            return [RecognizerResult("PHONE_NUMBER", 8, 20, 0.4),   # "512-555-0142"
                    RecognizerResult("PERSON", 4, 12, 0.85)]       # " at 512-" (overlaps it)
    monkeypatch.setattr(redaction, "_analyzer", Overlapping)
    # The name's leading space is trimmed, so the space before it stays.
    assert redaction.redact("Call at 512-555-0142 now") == "Call [NAME] now"


# ---- In the gateway ----

def test_only_user_messages_are_redacted():
    # Our own text keeps its numbers and dates: the nurse line in a reply, the last
    # day of coverage in a tool result. Only the family names change (step 1).
    messages = [
        {"role": "assistant", "content": "Call the nurse line at 800-555-0199, Meera Rao."},
        {"role": "tool", "tool_call_id": "call_0",
         "content": '{"patient": "Meera Rao", "last_day": "2032-02-19", "claim_id": "C-1005"}'},
        {"role": "user", "content": "Thanks, call me at 512-555-0142"},
    ]
    sent = outgoing(messages, pseudonyms_for(ASHA))
    assert [m["content"] for m in sent] == [
        "Call the nurse line at 800-555-0199, PERSON_4.",
        '{"patient": "PERSON_4", "last_day": "2032-02-19", "claim_id": "C-1005"}',
        "Thanks, call me at [PHONE]",
    ]


async def test_what_the_member_typed_reaches_the_model_redacted(engine, fake_llm):
    fake_llm.script = [text_reply("Only you or PERSON_4 can pick it up.")]
    message = "Can my neighbour John Smith pick up Meera's card? Call me at 512-555-0142"
    result = await ask(engine, ASHA, message)

    assert fake_llm.requests[0][-1] == {
        "role": "user", "content": "Can my neighbour [NAME] pick up PERSON_4's card? Call me at [PHONE]"}
    sent = json.dumps(fake_llm.requests)
    assert not any(s in sent for s in ("John", "Smith", "512-555-0142", "Meera"))
    assert result.reply == "Only you or Meera Rao can pick it up."


async def test_every_call_sends_the_history_redacted(engine, fake_llm):
    # Call 2 resends the member's message: it must be redacted again.
    fake_llm.script = [tool_reply(("get_claim_status", {"claim_id": "C-1005"})), text_reply("Paid.")]
    await ask(engine, ASHA, "Is Meera's claim C-1005 paid? My DOB is 03/14/1980")
    for request in fake_llm.requests:
        assert {"role": "user", "content": "Is PERSON_4's claim C-1005 paid? My DOB is [DATE_OF_BIRTH]"} in request


async def test_the_history_on_our_server_keeps_what_the_member_typed(fake_llm):
    fake_llm.script = [text_reply("Noted.")]
    await graph_agent.answer(ASHA, "Call me at 512-555-0142", "c1")
    config = graph_agent._config(ASHA, "c1")
    stored = (await graph_agent.build_graph().aget_state(config)).values["messages"]  # type: ignore[arg-type]
    assert stored[0]["content"] == "Call me at 512-555-0142"


def test_the_model_is_told_about_every_label():
    # A new recognizer adds a label; the prompt must name it too (step 3b added [ADDRESS]).
    for label in redaction.LABELS.values():
        assert label in llm_agent.SYSTEM_PROMPT
    assert "Don't ask for them again" in llm_agent.SYSTEM_PROMPT


# ---- Speed and startup: the replies are the same either way, so test them directly ----

async def test_redaction_runs_off_the_event_loop(fake_llm, monkeypatch):
    # CONCEPT: the event loop runs every member's request on ONE thread. CPU work
    # there (spaCy) makes all of them wait; the gateway hands it to a worker thread.
    loop_thread = threading.current_thread()
    ran_on = []
    real_outgoing = privacy.outgoing

    def spy(messages, key):
        ran_on.append(threading.current_thread())
        return real_outgoing(messages, key)

    monkeypatch.setattr(privacy, "outgoing", spy)  # llm_agent looks it up as privacy.outgoing
    fake_llm.script = [text_reply("Hi.")]
    await graph_agent.answer(ASHA, "hello", "c1")
    assert ran_on and all(t is not loop_thread for t in ran_on)


def test_startup_loads_the_name_detector(monkeypatch):
    # FAIL FAST: a missing spaCy model should stop the server at startup, not on a
    # member's first chat. TestClient as a context manager runs the startup code.
    calls = []
    monkeypatch.setattr(redaction, "warm_up", lambda: calls.append("warm_up"))
    with TestClient(app):
        pass
    assert calls == ["warm_up"]
