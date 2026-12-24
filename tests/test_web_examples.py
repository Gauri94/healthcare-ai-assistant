"""The web UI's example chips (web/src/Chat.tsx EXAMPLES) must never trip the safety layer.

They're the first thing a visitor clicks. "I lost my ID card. Can I get a new one?" showed
the 911 safety note: the classifier scored the sentence "I lost my ID card." 0.344, above
its 0.237 threshold. A retrained model would move every score, so this checks each chip
against whichever model and rules are shipped, and a chip that trips them fails CI.
"""

import re
from pathlib import Path

import pytest

from app.safety import check_emergency, classify_emergency

CHAT = Path(__file__).resolve().parents[1] / "web" / "src" / "Chat.tsx"


def examples() -> list[str]:
    block = re.search(r"const EXAMPLES = \[(?P<body>.*?)\];", CHAT.read_text(), re.DOTALL)
    assert block, "EXAMPLES not found in Chat.tsx: did its format change?"
    # Only the strings, not the comments between them.
    chips = re.findall(r'^\s*"([^"]+)",', block["body"], re.MULTILINE)
    assert len(chips) == 4, chips
    return chips


@pytest.mark.parametrize("chip", examples())
def test_an_example_chip_is_not_treated_as_an_emergency(chip):
    assert check_emergency(chip) is None, "a safety RULE fires on this chip"
    result = classify_emergency(chip)
    assert not result.flagged, f"the classifier flags this chip: {result.score:.3f} >= {result.threshold:.3f}"
