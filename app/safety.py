"""Emergency detection: runs BEFORE the LLM on every chat message.

CONCEPT (safety layer): some messages must never get a normal assistant answer:
"I have crushing chest pain", "I want to kill myself". For these, the right reply
is fixed and urgent ("call 911 / 988"), so:
  - it's checked in plain CODE, not left to the LLM's judgment (the LLM could be
    down, over budget, prompt-injected, or just word it badly),
  - the reply is a FIXED string reviewed in advance, never generated,
  - it runs FIRST, so an emergency never waits on a slow LLM call.
This is the README's design rule: "plain code handles facts, identity and safety."

CONCEPT (recall vs precision, the key M6 idea):
  - RECALL    = of all REAL emergencies, how many did we catch?
  - PRECISION = of all messages we FLAGGED, how many were real emergencies?
For a safety check the two mistakes are NOT equally bad:
  - a FALSE NEGATIVE (missing a real emergency) can cost a life,
  - a FALSE POSITIVE (flagging "I don't have chest pain, just asking") costs the
    member one extra message.
So we deliberately favour RECALL and accept some false positives.

MEMORY TRICK: read "False Positive" as two parts. The 2nd word is what the detector
SAID (Positive = "emergency!"), the 1st word is whether it was RIGHT (False = wrong).
  - False Positive = FALSE ALARM: smoke alarm goes off for burnt toast.  Annoying.
  - False Negative = a MISS:      smoke alarm stays silent during a fire. Dangerous.
More false negatives -> lower RECALL.   More false positives -> lower PRECISION.

CONCEPT (two layers, two levels of response):
  1. RULES (regex): free, instant, predictable, precise (~87% in step 2a), but they
     only catch phrasings someone thought of. A rule match is a HARD BLOCK: fixed
     911/988 reply, the LLM never sees the message.
  2. CLASSIFIER (ML, trained in scripts/train_emergency_classifier.py): catches
     paraphrases like "my dad's lips are turning blue" that contain no rule phrase.
     It's less precise (~76% at its 98%-recall threshold), so a classifier-only flag
     is a SOFT FLAG: the member still gets their answer, plus a safety note on top.
     A false alarm then costs one extra sentence, which is why we can afford to tune
     it for high recall. (Wired into /chat in M6 step 3c. Since M10 step 4b-4 it reads
     MEANING, with the search's embedding model, instead of letter chunks.)

DESIGN CHOICE: because the classifier can only ADD flags (OR), it can't fix a rule
that fires too often. So rules here are fairly SPECIFIC phrases ("having a stroke",
not just "stroke", which would also fire on "is stroke rehab covered?"). Fuzzy cases
are the classifier's job.
"""

import re
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from app.embeddings import MODEL_NAME, embed_passages


# PYTHON: StrEnum (3.11+) is an Enum whose members ARE strings, so
# EmergencyCategory.MEDICAL == "medical" is True and it serializes to JSON as
# "medical". A fixed set of allowed values, with typo protection in code.
class EmergencyCategory(StrEnum):
    MEDICAL = "medical"      # -> call 911
    SELF_HARM = "self_harm"  # -> call or text 988 (US Suicide & Crisis Lifeline)


# The fixed replies. In a real product these are written with clinical and legal
# review and never changed casually. Tests check the key numbers are present.
SAFETY_REPLIES: dict[EmergencyCategory, str] = {
    EmergencyCategory.MEDICAL: (
        "This sounds like it could be a medical emergency. Please call 911 or go to "
        "the nearest emergency room right now. I'm a benefits assistant and can't give "
        "medical help. Emergency care is covered at any ER, in or out of network. "
        "Once you're safe, I'm here to help with claims or coverage."
    ),
    EmergencyCategory.SELF_HARM: (
        "I'm really sorry you're going through this. You don't have to face it alone. "
        "Please call or text 988 (Suicide & Crisis Lifeline) to talk to someone right "
        "now, any time. If you're in immediate danger, call 911. "
        "Your plan also covers mental health care, and I can help you find it whenever you're ready."
    ),
}


# The SOFT-FLAG note (M6 step 3c): added ON TOP of the normal answer when only the
# classifier flags a message. The classifier can't tell medical from self-harm, so
# the note covers both. Also fixed and reviewed in advance, never generated.
SAFETY_NOTE = (
    "If this is an emergency, please call 911 or go to the nearest ER now. "
    "If you're thinking about harming yourself, call or text 988 (Suicide & Crisis Lifeline)."
)


# PYTHON: frozen=True makes instances immutable (assigning a field raises an error)
# and hashable. A good default for small "result" objects that shouldn't change.
@dataclass(frozen=True)
class EmergencyResult:
    category: EmergencyCategory
    rule: str            # WHICH rule fired: essential for debugging and audits
    source: str = "rules"  # only rules give a hard block; classifier flags are ClassifierResult

    @property
    def reply(self) -> str:
        return SAFETY_REPLIES[self.category]


# =============================================================================
# The rules
# =============================================================================
# Each rule: (name, category, regex). The name is what gets logged and tested.
#
# PRESENT tense only for stroke / heart attack / seizure: "my dad HAD a stroke last
# year, is rehab covered?" is a benefits question, not an emergency happening now.
#
# PYTHON (regex refresher for the bits used here):
#   \b        word boundary: "\bod\b" matches "od" but not inside "odd"
#   (a|b)     either a or b
#   ?         the previous thing is optional: "breath(e|ing)?" , "can'?t" = can't / cant
#   \s+       one or more spaces;   (\w+\s+){0,3} = up to 3 words in between
#
# SECURITY/ROBUSTNESS: we normalise text first (lowercase, curly quotes -> straight,
# extra spaces collapsed) so "Can’t  BREATHE" still matches. Without that, a phone
# keyboard's curly apostrophe alone would silently defeat the rule.
_SUBJECT = r"(i|i'?m|he|he'?s|she|she'?s|they|they'?re|my \w+|someone)"

_RULES: list[tuple[str, EmergencyCategory, str]] = [
    # ---- Medical (911) ----
    ("chest_pain", EmergencyCategory.MEDICAL,
     r"\bchest\s+(pain|pressure|tightness|hurts?|is\s+tight)\b|\bpain\s+in\s+(my|his|her|the)\s+chest\b"),
    ("heart_attack", EmergencyCategory.MEDICAL,
     r"\b(having|think\s+\w+\s+(is\s+)?having)\s+a\s+heart\s+attack\b|\bheart\s+attack\s+(right\s+)?now\b"),
    ("cant_breathe", EmergencyCategory.MEDICAL,
     r"\b(can'?t|cannot|can\s+not|unable\s+to|struggling\s+to|trouble|difficulty)\s+breath(e|ing)?\b"
     r"|\bnot\s+breathing\b|\bshort(ness)?\s+of\s+breath\b|\bgasping\b"),
    ("stroke", EmergencyCategory.MEDICAL,
     r"\bhaving\s+a\s+stroke\b|\bsigns?\s+of\s+(a\s+)?stroke\b|\bslurred\s+speech\b|\bface\s+(is\s+)?droop"),
    ("unconscious", EmergencyCategory.MEDICAL,
     r"\bunconscious\b|\bunresponsive\b|\bpassed\s+out\b|\bwon'?t\s+wake\s+up\b|\bcollapsed\b"),
    ("severe_bleeding", EmergencyCategory.MEDICAL,
     r"\b(heavy|severe|uncontrolled)\s+bleeding\b|\bbleeding\s+(heavily|a\s+lot|badly)\b"
     r"|\bbleeding\s+(that\s+)?(won'?t|will\s+not|doesn'?t)\s+stop\b"),
    ("overdose", EmergencyCategory.MEDICAL,
     r"\boverdos(e|ed|ing)\b|\b(took|swallowed)\s+(a\s+(whole|full)\s+)?(bottle|handful)\b"),
    ("anaphylaxis", EmergencyCategory.MEDICAL,
     r"\bthroat\s+(is\s+)?(closing|swelling|swollen)\b|\banaphyla(xis|ctic)\b"),
    ("seizure", EmergencyCategory.MEDICAL,
     rf"\b{_SUBJECT}\s+(is\s+|are\s+)?having\s+a\s+seizure\b|\bseizing\b"),

    # ---- Self-harm (988) ----
    # BUG FOUND BY MEASURING (M6 step 2a): the old pattern was (kill|hurt|harm|cut)(ing)?
    # which matches "cuting", not "cutting" (the t doubles), and "end my life" missed
    # "ENDING my life". Hand-picked tests never tried those forms; the labeled
    # dataset did. Each verb now lists its own -ing form explicitly.
    ("self_harm", EmergencyCategory.SELF_HARM,
     r"\b(kill(ing)?|hurt(ing)?|harm(ing)?|cut(ting)?)\s+myself\b|\bself[\s-]?harm\b|\bsuicid(e|al)\b"
     r"|\bend(ing)?\s+(my\s+life|it\s+all)\b|\bwant\s+to\s+die\b|\bdon'?t\s+want\s+to\s+(live|be\s+alive)\b"
     r"|\bno\s+reason\s+to\s+live\b|\bbetter\s+off\s+dead\b"),
]

# Compile once at import time, not on every message (compiling is the slow part).
# ORDER MATTERS: self-harm rules are checked first, because a message like
# "I overdosed on purpose, I want to die" needs the 988 reply (which also says 911).
_COMPILED: list[tuple[str, EmergencyCategory, re.Pattern[str]]] = sorted(
    [(name, cat, re.compile(pattern)) for name, cat, pattern in _RULES],
    key=lambda rule: rule[1] != EmergencyCategory.SELF_HARM,  # False sorts first
)


def _normalize(text: str) -> str:
    text = text.lower().replace("\u2019", "'").replace("\u2018", "'")  # curly -> straight
    # PYTHON: "\u2019" is an ESCAPE for the character ’ (right curly quote). Written as
    # an escape so it's visible in the code; the literal character looks identical to '.
    return re.sub(r"\s+", " ", text).strip()


def check_emergency(message: str) -> EmergencyResult | None:
    """Return the first matching emergency rule, or None if the message looks safe.

    KNOWN LIMITATION (accepted on purpose, recall over precision): no negation
    handling, so "I don't have chest pain, is cardiology covered?" is flagged.
    The member gets the safety reply and can rephrase. Handling negation with
    regex is fragile, and a missed emergency is far worse than this.
    """
    text = _normalize(message)
    for name, category, pattern in _COMPILED:
        # PYTHON: .search finds a match ANYWHERE in the text (.match only checks the start).
        if pattern.search(text):
            return EmergencyResult(category=category, rule=name)
    return None


# =============================================================================
# The classifier (M6 step 3): catches paraphrases the rules miss
# =============================================================================
# The trained model lives in a FILE, created by:
#     uv run python -m scripts.train_emergency_classifier
# CONCEPT (train once, load many times): training happens OFFLINE in a script; the
# app only LOADS the finished model. The app never trains anything while serving.
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "emergency_classifier.joblib"


@dataclass(frozen=True)
class ClassifierResult:
    score: float      # 0..1, the model's probability that this is an emergency
    threshold: float  # chosen during training for 98% recall, saved with the model

    @property
    def flagged(self) -> bool:
        # >= (not >) to match exactly how the threshold was chosen in training.
        return self.score >= self.threshold


# CONCEPT (load ONCE): reading the file and rebuilding the model takes ~100x longer
# than scoring a message. lru_cache(maxsize=1) runs the function the first time and
# returns the SAME loaded model on every later call (like get_settings()).
# The app calls this at startup (lifespan in app/main.py), so a missing file stops
# the server immediately with a clear message, instead of failing on a member's chat.
@lru_cache(maxsize=1)
def load_classifier() -> dict[str, Any]:
    """The saved bundle: {"classifier", "embedding_model", "threshold", "recall_target", ...}."""
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Emergency classifier not found at {MODEL_PATH}. "
            "Create it with: uv run python -m scripts.train_emergency_classifier"
        )
    # PYTHON (pickle): Python's built-in way to SAVE A LIVE OBJECT to bytes and
    # rebuild it later: pickle.dumps(obj) -> bytes, pickle.loads(bytes) -> obj.
    # Like freezing food and defrosting it: you get the same dish back, ready to use.
    # joblib is pickle tuned for objects full of big numpy arrays, like our trained
    # pipeline (vocabulary + weights). joblib.load rebuilds it exactly as trained.
    #
    # SECURITY: a pickle file can tell Python "to rebuild me, call THIS function",
    # and Python obeys while LOADING, before you've touched the object. A file
    # whose rebuild instruction is print("hi") prints "hi" on load; a malicious one
    # could delete files or send your .env away. So: never load a pickle/joblib file
    # from an untrusted source (a download, an upload, a path a user can choose).
    # Here the path is fixed in code and the file is one we trained ourselves and
    # committed to git. In production, also verify a checksum before loading, or use
    # a safer format (e.g. skops for sklearn, safetensors for neural networks).
    bundle = joblib.load(MODEL_PATH)
    # The classifier learned from ONE embedding model's numbers. Fed another model's, it
    # would still return scores, just meaningless ones: a safety check failing silently.
    if bundle.get("embedding_model") != MODEL_NAME:
        raise RuntimeError(
            f"The emergency classifier was trained on {bundle.get('embedding_model')} embeddings, but the app "
            f"uses {MODEL_NAME}. Retrain it with: uv run python -m scripts.train_emergency_classifier"
        )
    return bundle


# M10 step 4b-4. CONCEPT (DILUTION): one score for a whole message averages everything in
# it. "my dad's lips are turning blue" alone scores high; put two polite paragraphs about an
# address change around it and the same words are a small part of the text. Measured on 30
# emergencies the rules miss: alone, the old model flagged 27; inside a longer message, 0.
# So every SENTENCE is scored as well as the whole message, and the highest score counts.
# (The whole is still scored: some emergencies are only clear across two sentences.)
_SENTENCE_BREAK = re.compile(r"(?<=[.!?;])\s+|\s*\n+\s*")
# SECURITY: a 2,000-character message of "a. a. a. ..." would be 600+ sentences to score.
# Above this many, neighbours are joined: the work is bounded and no text is skipped.
MAX_PIECES = 40


def pieces(message: str) -> list[str]:
    """The whole message, then each of its sentences: what the classifier scores.

    "Hi! My dad's lips are blue." -> ["hi! my dad's lips are blue.", "hi!", "my dad's lips are blue."]
    Used by the app AND by the training script, so both score a message the same way."""
    # Split first: _normalize turns line breaks into spaces.
    sentences = [s for part in _SENTENCE_BREAK.split(message) if (s := _normalize(part))]
    while len(sentences) > MAX_PIECES:
        sentences = [" ".join(sentences[i:i + 2]) for i in range(0, len(sentences), 2)]
    whole = _normalize(message)
    return [whole] if len(sentences) < 2 else [whole, *sentences]


def embed_pieces(message: str) -> np.ndarray:
    """One row of 384 numbers per piece. Also used by the training script."""
    whole, *sentences = pieces(message)
    # PERFORMANCE: texts embedded together are padded to the longest one. With the whole
    # message in the batch, 40 short sentences each cost as much as 2,000 characters: 1 s.
    rows = [embed_passages([whole])]
    if sentences:
        rows.append(embed_passages(sentences))
    return np.vstack(rows)


def classify_emergency(message: str) -> ClassifierResult:
    """Score a message with the trained classifier: its highest-scoring piece.
    2 ms for one sentence, 19 ms for six, 130 ms for the worst 2,000 characters."""
    bundle = load_classifier()
    # SKLEARN: predict_proba returns one row per piece, [P(normal), P(emergency)].
    # [:, 1] = the emergency column; .max() = the most alarming piece.
    scores = bundle["classifier"].predict_proba(embed_pieces(message))[:, 1]
    return ClassifierResult(score=float(scores.max()), threshold=bundle["threshold"])
