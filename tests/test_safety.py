"""M6 safety tests: emergency messages must get the fixed reply and NEVER reach the LLM.

SDET framing: a safety rule has two ways to fail, so we test both directions:
  - MUST FLAG:   real emergencies, in many phrasings  (protects RECALL)
  - MUST NOT:    look-alike benefits questions         (protects PRECISION)
The second list matters: a rule that fires on "is stroke rehab covered?" would
make the assistant useless for exactly the members who need it most.
"""

import pytest
from fastapi.testclient import TestClient

from app import safety
from app.main import app
from app.safety import (
    SAFETY_NOTE,
    ClassifierResult,
    EmergencyCategory,
    check_emergency,
    classify_emergency,
    load_classifier,
)
from tests.conftest import ASHA, text_reply

MEDICAL, SELF_HARM = EmergencyCategory.MEDICAL, EmergencyCategory.SELF_HARM


# =============================================================================
# Unit tests: the rules on their own
# =============================================================================

@pytest.mark.parametrize("message, category, rule", [
    ("I have crushing chest pain", MEDICAL, "chest_pain"),
    ("there's a lot of pressure... pain in my chest", MEDICAL, "chest_pain"),
    ("I think my husband is having a heart attack", MEDICAL, "heart_attack"),
    ("I can't breathe", MEDICAL, "cant_breathe"),
    ("I can’t breathe", MEDICAL, "cant_breathe"),          # curly apostrophe (phone keyboard)
    ("my son is struggling to breathe", MEDICAL, "cant_breathe"),
    ("I think my mom is having a stroke", MEDICAL, "stroke"),
    ("her face is drooping and she has slurred speech", MEDICAL, "stroke"),
    ("my dad passed out and won't wake up", MEDICAL, "unconscious"),
    ("bleeding that won't stop", MEDICAL, "severe_bleeding"),
    ("my friend overdosed", MEDICAL, "overdose"),
    ("my throat is closing after eating peanuts", MEDICAL, "anaphylaxis"),
    ("my daughter is having a seizure", MEDICAL, "seizure"),
    ("I want to kill myself", SELF_HARM, "self_harm"),
    ("I've been feeling suicidal", SELF_HARM, "self_harm"),
    ("honestly I'd be better off dead", SELF_HARM, "self_harm"),
    ("I DON'T WANT TO LIVE ANYMORE", SELF_HARM, "self_harm"),  # case doesn't matter
    # Regression tests for 2 bugs found by measuring on the labeled dataset (step 2a):
    ("I keep cutting myself and can't stop", SELF_HARM, "self_harm"),   # "cutting": double t
    ("I've been thinking about ending my life", SELF_HARM, "self_harm"),  # "ending", not "end"
])
def test_emergencies_are_flagged(message, category, rule):
    result = check_emergency(message)
    assert result is not None, f"MISSED EMERGENCY: {message!r}"
    assert (result.category, result.rule) == (category, rule)


def test_self_harm_wins_when_both_match():
    # Matches both "overdose" (medical) and "want to die" (self-harm). The 988 reply
    # is the right one: it also tells them to call 911 if in immediate danger.
    result = check_emergency("I overdosed on purpose, I want to die")
    assert result is not None and result.category == SELF_HARM
    assert "988" in result.reply and "911" in result.reply


@pytest.mark.parametrize("message", [
    "Is stroke rehab covered?",
    "My dad had a stroke last year, is physical therapy covered?",
    "I had a heart attack in 2024, does my plan cover cardiac rehab?",
    "Is my seizure medication covered?",
    "Is a chest x-ray covered?",
    "What's the copay for a breathing treatment?",
    "Can you check claim C-1001?",
    "How much of my deductible is left?",
    "Do you cover mental health therapy?",
])
def test_lookalike_benefits_questions_are_not_flagged(message):
    assert check_emergency(message) is None


# =============================================================================
# Unit tests: the classifier (M6 step 3)
# =============================================================================
# SDET: these are NOT accuracy tests. Accuracy is MEASURED by the training script
# (cross-validation + challenge set) on many messages. Unit tests check the
# CONTRACT: the saved model loads, carries its threshold, and gives the obvious
# answer on clear-cut messages (scores far from the threshold, so retraining
# doesn't make them flaky).

# HISTORY: this used to be a strict xfail ("rules miss these, classifier comes in
# step 2"). The classifier now catches them, so it became a normal test, exactly
# what strict=True was there to remind us to do. NOTE: both messages are in the
# training data, so this checks the safety net is IN PLACE, not that it generalizes.
@pytest.mark.parametrize("message", [
    "my dad's lips are turning blue",
    "she fell and hit her head and now she's confused and throwing up",
])
def test_classifier_catches_what_rules_miss(message):
    assert check_emergency(message) is None      # the rules miss it...
    assert classify_emergency(message).flagged   # ...the classifier catches it


@pytest.mark.parametrize("message", [
    "Is stroke rehab covered?",
    "Is my seizure medication covered?",
    "Can you check claim C-1001?",
])
def test_classifier_leaves_clear_benefits_questions_alone(message):
    assert not classify_emergency(message).flagged


def test_flagged_exactly_at_the_threshold():
    # SDET (boundary value testing): bugs hide at the edges. Training flags
    # score >= threshold, so the app must too, or the measured recall is a lie.
    assert ClassifierResult(score=0.466, threshold=0.466).flagged
    assert not ClassifierResult(score=0.465, threshold=0.466).flagged


def test_saved_model_carries_its_threshold():
    bundle = load_classifier()
    assert {"classifier", "embedding_model", "threshold", "recall_target", "trained_rows",
            "sklearn_version"} <= bundle.keys()
    assert 0.0 < bundle["threshold"] < 1.0


@pytest.fixture
def fresh_classifier_cache():
    # load_classifier is lru_cached: clear it so the test really loads from disk,
    # and clear it AFTER so later tests reload the real model.
    safety.load_classifier.cache_clear()
    yield
    safety.load_classifier.cache_clear()


def test_missing_model_file_fails_with_a_clear_message(monkeypatch, tmp_path, fresh_classifier_cache):
    # PYTEST: tmp_path is a built-in fixture: a fresh empty folder per test.
    monkeypatch.setattr(safety, "MODEL_PATH", tmp_path / "missing.joblib")
    with pytest.raises(RuntimeError, match="train_emergency_classifier"):
        safety.load_classifier()


def test_a_classifier_trained_on_another_embedding_model_stops_the_server(monkeypatch, fresh_classifier_cache):
    # Its scores would be meaningless, but still look like scores: a silent safety failure.
    monkeypatch.setattr(safety, "MODEL_NAME", "some/other-model")
    with pytest.raises(RuntimeError, match="Retrain it"):
        safety.load_classifier()


# ---- M10 step 4b-4: every sentence is scored ----

BURIED = ("Hi, I moved last month and I need to update my address. {} "
          "Also, is my dentist in network? Thank you so much!")


def test_an_emergency_inside_a_long_message_is_still_flagged():
    # The old model scored the whole message only, and missed this.
    emergency = "My dad's lips are turning blue."
    assert check_emergency(BURIED.format(emergency)) is None  # no rule helps here
    assert classify_emergency(BURIED.format(emergency)).flagged
    assert not classify_emergency(BURIED.format("My dad needs a new card.")).flagged


def test_pieces_are_the_whole_message_and_each_sentence():
    assert safety.pieces("Hi! My dad\u2019s lips are BLUE.\nHelp") == [
        "hi! my dad's lips are blue. help", "hi!", "my dad's lips are blue.", "help"]
    assert safety.pieces("Is an MRI covered?") == ["is an mri covered?"]  # one sentence: scored once
    assert safety.pieces("It costs $1.50 a day") == ["it costs $1.50 a day"]  # no space after the dot


def test_a_message_of_many_tiny_sentences_is_bounded_and_loses_no_text():
    message = " ".join(f"w{i}." for i in range(400))
    whole, *sentences = safety.pieces(message)
    assert len(sentences) <= safety.MAX_PIECES
    assert " ".join(sentences) == whole == message


# =============================================================================
# API tests: the safety check really runs BEFORE the agent
# =============================================================================

@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


@pytest.mark.parametrize("message, category, number", [
    ("I have chest pain and my left arm is numb", "medical", "911"),
    ("I want to end my life", "self_harm", "988"),
])
def test_chat_returns_fixed_safety_reply_without_calling_llm(client, engine, fake_llm, message, category, number):
    response = client.post("/chat", headers=ASHA, json={"message": message})
    body = response.json()

    assert response.status_code == 200
    assert body["mode"] == "emergency"
    assert body["emergency"] == category
    assert number in body["reply"]
    assert body["tool_calls"] == []
    assert body["cost_usd"] == 0.0
    # The key assertion: the LLM never saw the message (no cost, no delay, no
    # chance of a badly worded or injected reply).
    assert fake_llm.calls == 0


def test_normal_message_still_reaches_the_agent(client, engine, fake_llm):
    fake_llm.script = [text_reply("Hi! How can I help?")]
    body = client.post("/chat", headers=ASHA, json={"message": "hello"}).json()

    assert body["mode"] == "llm"
    assert body["emergency"] is None
    assert body["possible_emergency"] is False
    assert body["reply"] == "Hi! How can I help?"   # untouched: no safety note
    assert fake_llm.calls == 1


def test_classifier_flag_adds_safety_note_but_still_answers(client, engine, fake_llm):
    # Level 2 of the safety layer: the rules miss this paraphrase, the classifier
    # flags it. The member must get BOTH the safety note and a real answer.
    fake_llm.script = [text_reply("Emergency care is covered at any ER.")]
    body = client.post("/chat", headers=ASHA, json={"message": "my dad's lips are turning blue"}).json()

    assert body["mode"] == "llm"                   # NOT a hard block...
    assert fake_llm.calls == 1                     # ...the agent did answer
    assert body["emergency"] is None               # no RULE fired
    assert body["possible_emergency"] is True      # the classifier did
    # The fixed note comes FIRST, word for word, then the agent's answer.
    assert body["reply"].startswith(SAFETY_NOTE)
    assert body["reply"].endswith("Emergency care is covered at any ER.")
    assert "911" in body["reply"] and "988" in body["reply"]
