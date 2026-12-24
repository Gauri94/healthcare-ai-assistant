"""The UI's member picker (web/src/members.ts) must match the server's demo logins.

SDET: two lists in two languages describe the same thing, so they drift apart
quietly: a new login added to app/auth.py but not to the picker, or a picker
button whose token the server refuses (every request from it would get 401).
This test reads the TypeScript file as text and compares. It needs no Node, so
it runs with the other Python tests.
"""

import re
from pathlib import Path

from app import data
from app.auth import FAKE_TOKENS

MEMBERS_TS = Path(__file__).resolve().parents[1] / "web" / "src" / "members.ts"

# One entry per line in members.ts: { token: "token-asha", name: "Asha", ... }
ENTRY = re.compile(r'\{\s*token:\s*"(?P<token>[^"]+)",\s*name:\s*"(?P<name>[^"]+)"')


def picker_entries() -> dict[str, str]:
    """token -> name, as the UI shows them."""
    entries = {m["token"]: m["name"] for m in ENTRY.finditer(MEMBERS_TS.read_text())}
    assert entries, "no entries found: did the format of members.ts change?"
    return entries


def test_picker_offers_exactly_the_servers_demo_logins():
    assert set(picker_entries()) == set(FAKE_TOKENS)


def test_each_button_is_named_after_the_member_it_signs_in():
    # A button labeled "Ravi" that sends Asha's token would show Asha's claims
    # under Ravi's name: the kind of mix-up a reviewer of the demo would notice first.
    for token, name in picker_entries().items():
        member = data.MEMBERS[FAKE_TOKENS[token]]
        assert member.name.split()[0] == name, token
