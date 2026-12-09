"""The privacy gateway: real names never reach the LLM (M9 step 1).

CONCEPT (PSEUDONYMIZATION at the LLM boundary): every LLM call, in both engines,
goes through llm_agent.chat_completion(), and that function uses this module:

    our server (real names)                         the LLM (placeholders)
    "Meera lost her card"         --outgoing-->      "PERSON_4 lost her card"
    tool result "patient": "Meera Rao"  ------>      "patient": "PERSON_4"
    reply "PERSON_4's card is..."  <--reidentify--   "PERSON_4's card is..."
    -> member reads "Meera Rao's card is..."
    tool call {"person": "PERSON_4"} <-----------    the model's tool arguments
    -> the tool gets "Meera Rao"

Pseudonymization is REVERSIBLE (we keep the key: placeholder -> name), unlike
REDACTION, which deletes (step 2, app/redaction.py: phone numbers, names we don't
know; nobody needs them back).
The LLM still gets the health details it needs to answer ("MRI, knee", $1,800),
but without who they belong to. HIPAA calls this the MINIMUM NECESSARY rule: send
only what the task needs. And the key never leaves our server.

WHY ONE GATEWAY: the names enter from many places: the member's message, tool
results (get_my_coverage, the claim's "patient", ID card summaries), replies our
code wrote and stored in the history. Pseudonymizing at each source would miss
the next new source. One choke point on the way OUT catches them all, and the
conversation history on our server stays real (it's our system of record).

THE KEY is rebuilt on every call from our data, so it's the same across turns
without being stored: PERSON_1 is always the subscriber, then the family in file
order. Asha's: PERSON_1 Asha Rao, PERSON_2 Ravi Rao, PERSON_3 Arjun Rao,
PERSON_4 Meera Rao. Ben's: PERSON_1 Ben Ortiz.

SECURITY: the key holds only the names the member may KNOW (access.
identities_visible_to). If Ravi (a dependent) typed "who is PERSON_3?", nothing
maps PERSON_3 to Arjun for Ravi, so the reply can't reveal who else is on the plan.

WHAT THE MEMBER TYPES (step 2): user messages are REDACTED first (app/redaction.py),
then pseudonymized. A doctor's name, a phone number, a surname alone ("Mrs. Rao"),
or a family name the member may not know (Ravi typing "Meera") becomes [NAME],
[PHONE], ... Only user messages: tool results are our own data, and their names
are the family's (handled here); their dates are needed.

KNOWN LIMIT: a model that writes "Person 4" instead of "PERSON_4" won't be turned
back: the prompt asks it to keep placeholders exact; only a real run shows how well
it does.

For interviews: "PHI stays on our side: one gateway around every LLM call swaps
known identities for placeholders and restores them in the reply and in tool
arguments. The key is limited to what the user may see, so a placeholder can't
be used to unmask anyone."
"""

import json
import re
from collections import Counter
from dataclasses import dataclass

from openai.types.chat import ChatCompletionMessage, ChatCompletionMessageFunctionToolCall

from app import access, redaction

# PERSON_ + a number, as a whole word. "PERSON_4's" matches (the ' ends the word);
# "PERSON_41" isn't read as PERSON_4. IGNORECASE: a model may write "Person_4".
PLACEHOLDER = re.compile(r"\bPERSON_(\d+)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Pseudonyms:
    """The key for one member: names[0] is PERSON_1, names[1] is PERSON_2, ..."""

    names: tuple[str, ...]
    _pattern: re.Pattern[str] | None   # matches any known name, longest first
    _token_of: dict[str, str]          # "meera rao" / "meera" -> "PERSON_4"

    @classmethod
    def from_names(cls, names: list[str]) -> "Pseudonyms":
        token_of: dict[str, str] = {}
        for i, name in enumerate(names, start=1):
            token_of[_normalize(name)] = f"PERSON_{i}"
        # First names too ("Meera lost her card"), but only if no one else in the key
        # shares it: two Sams would make "Sam" ambiguous, so it's left alone.
        firsts = Counter(name.split()[0].lower() for name in names)
        for i, name in enumerate(names, start=1):
            first = name.split()[0].lower()
            if firsts[first] == 1:
                token_of.setdefault(first, f"PERSON_{i}")
        if not token_of:
            return cls(names=(), _pattern=None, _token_of={})
        # LONGEST FIRST, so "Meera Rao" becomes PERSON_4, not "PERSON_4 Rao".
        # \s+ between the parts: "Meera  Rao" or a line break between them still match.
        # \b on both ends: Ben's name doesn't match inside "Benefits".
        alternatives = sorted(token_of, key=len, reverse=True)
        pattern = re.compile(
            r"\b(" + "|".join(r"\s+".join(map(re.escape, a.split())) for a in alternatives) + r")\b",
            re.IGNORECASE)
        return cls(names=tuple(names), _pattern=pattern, _token_of=token_of)

    def pseudonymize(self, text: str) -> str:
        """Real names -> placeholders."""
        if self._pattern is None:
            return text
        return self._pattern.sub(lambda m: self._token_of[_normalize(m.group(0))], text)

    def spans(self, text: str) -> list[tuple[int, int]]:
        """Where the known names are in `text`: redaction must leave these for pseudonymize."""
        if self._pattern is None:
            return []
        return [m.span() for m in self._pattern.finditer(text)]

    def reidentify(self, text: str, json_string: bool = False) -> str:
        """Placeholders -> real names. A placeholder outside the key is left as it is.

        json_string=True for tool arguments (a JSON text): the name is inserted
        JSON-escaped, so a name with a quote in it can't break the JSON.
        """
        def name_for(m: re.Match[str]) -> str:
            n = int(m.group(1))
            if not 1 <= n <= len(self.names):
                return m.group(0)  # PERSON_9 for a key of 4 (or typed by the member): unchanged
            name = self.names[n - 1]
            return json.dumps(name)[1:-1] if json_string else name  # [1:-1] drops the quotes
        return PLACEHOLDER.sub(name_for, text)


def _normalize(name: str) -> str:
    return " ".join(name.split()).lower()  # "Meera  RAO" -> "meera rao"


def pseudonyms_for(member_id: str) -> Pseudonyms:
    """The key for this member, rebuilt from our data on every call."""
    return Pseudonyms.from_names([m.name for m in access.identities_visible_to(member_id)])


def redaction_counts(member_id: str, text: str) -> dict[str, int]:
    """How many of each kind outgoing() removes from a message `member_id` typed.

        Asha: "Can John Smith call me at 512-555-0142?" -> {"NAME": 1, "PHONE": 1}
    For the audit log (M9 step 4a): the counts, never the text. Known family names
    aren't counted: they're pseudonymized, not removed.
    """
    key = pseudonyms_for(member_id)
    kinds = Counter(label.strip("[]") for _, _, label in redaction.find(text, keep=key.spans(text)))
    return dict(sorted(kinds.items()))


def outgoing(messages: list[dict], key: Pseudonyms) -> list[dict]:
    """A pseudonymized COPY of the messages for the LLM. The history isn't changed.

    Covers the text of every message (system, user, assistant, tool) and the
    arguments of earlier tool calls, which hold real names after reidentify_message.
    User messages are redacted first (step 2), keeping the known names for step 1:
        Asha: "Can John Smith pick up Meera's card?"
          redact       -> "Can [NAME] pick up Meera's card?"
          pseudonymize -> "Can [NAME] pick up PERSON_4's card?"

    SDET: plain CPU work (spaCy), no awaits, so it's an ordinary function that tests
    call directly; chat_completion runs it in a thread so the event loop isn't blocked.
    """
    sent = []
    for message in messages:
        # PYTHON: dict(message) is a SHALLOW copy: a new dict, so changing its keys
        # doesn't touch the stored history (nested dicts are rebuilt below).
        copy = dict(message)
        content = copy.get("content")
        if isinstance(content, str):
            if copy.get("role") == "user":
                content = redaction.redact(content, keep=key.spans(content))
            copy["content"] = key.pseudonymize(content)
        if copy.get("tool_calls"):
            copy["tool_calls"] = [
                {**call, "function": {**call["function"],
                                      "arguments": key.pseudonymize(call["function"]["arguments"])}}
                for call in copy["tool_calls"]]
        sent.append(copy)
    return sent


def reidentify_message(message: ChatCompletionMessage, key: Pseudonyms) -> None:
    """Placeholders -> names in the model's reply text AND its tool arguments (in place).

    The tool arguments matter: request_id_card(person="PERSON_4") must reach the tool
    as "Meera Rao", or it would look for someone called PERSON_4.
    """
    if message.content:
        message.content = key.reidentify(message.content)
    for call in message.tool_calls or []:
        if isinstance(call, ChatCompletionMessageFunctionToolCall):
            call.function.arguments = key.reidentify(call.function.arguments, json_string=True)
