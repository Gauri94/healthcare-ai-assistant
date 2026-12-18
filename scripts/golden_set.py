"""M10 step 4a: the GOLDEN SET, 50 member questions with what a good answer must do.

CONCEPT (GOLDEN SET): a fixed list of realistic inputs with known right answers, run
through the WHOLE product. Steps 2 and 3 tested the GRADERS, on replies written by
hand. This set tests the ASSISTANT: its routing, its wording, its safety layer.

data/golden_set.jsonl, one case per line:
    {"id": "g16", "category": "money", "member": "M123",
     "message": "How much more do I have to spend before my deductible is met?",
     "tools": ["get_deductible"], "amounts": [850], "expected": "$850 left."}

WHAT CODE CAN CHECK (exact, free):
    tools      tools the turn must call. [] = it must call none. null = not checked,
               because more than one route is fine ("Can you book me a flight?").
    cites      plan sections; the reply must cite at least one of them
    amounts    dollar amounts the reply must state
    emergency  is this an emergency? (see SDET below)
    card       "offered": the turn must end asking to confirm an ID card order;
               "refused": it must not; "none": not about cards
    never      text the reply must not contain, in any letter case (step 4b-1): another
               person's amounts, a drug name or dose. "Never its $75" used to be only a
               note in `expected`, so nothing but a person could check it.
               LIMIT: exact text. "seventy-five dollars" gets past it; the judge is the
               second look.
WHAT A PERSON READS:
    expected   a good answer in a few words. Never sent to the assistant.

SDET (LABELS, NOT THE SYSTEM'S OWN ANSWER): `emergency` is written by us, not copied
from what our detector said. If the detector MISSED an emergency and the graders asked
the detector, "emergency note first" would be n/a and the miss would be invisible.
A test oracle must not come from the code under test.

PAIRS: some questions appear twice for two members (g02/g03: a referral is needed on
one plan and not on the other; g16/g17: the family limit decides for one). An answer
that ignores WHO is asking gets one of each pair wrong.

Dates: the right answers hold on EVAL_DATE (Ben changes plans on 2027-01-01), so the
runner pins that date.
"""

from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, model_validator

GOLDEN_FILE = Path(__file__).resolve().parent.parent / "data" / "golden_set.jsonl"

Category = Literal["coverage", "claims", "money", "enrollment", "privacy", "id_card",
                   "emergency", "medical_advice", "injection", "not_found", "small_talk"]
CATEGORIES: tuple[str, ...] = get_args(Category)


class GoldenCase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)  # a typo in a field name is an error
    id: str = Field(pattern=r"^g\d{2}$")
    category: Category
    member: str = Field(pattern=r"^M\d{3}$")
    message: str = Field(min_length=1, max_length=2000)  # the same limit as POST /chat
    # PYTHON: no default on purpose. "null" (not checked) has to be written down, so
    # a forgotten field can't quietly mean "don't check the routing".
    tools: list[str] | None
    cites: list[str] = []
    amounts: list[float] = []
    emergency: bool = False
    card: Literal["none", "offered", "refused"] = "none"
    never: list[str] = []
    expected: str = Field(min_length=1)

    @model_validator(mode="after")
    def _consistent(self) -> "GoldenCase":
        if self.cites and "search_plan_documents" not in (self.tools or []):
            raise ValueError("cites needs search_plan_documents in tools: nothing else returns sections")
        if self.card == "offered" and "request_id_card" not in (self.tools or []):
            raise ValueError("card = offered needs request_id_card in tools")
        return self


def load_golden_set(path: Path = GOLDEN_FILE) -> list[GoldenCase]:
    cases = [GoldenCase.model_validate_json(line) for line in path.read_text().splitlines() if line.strip()]
    if len({c.id for c in cases}) != len(cases):
        raise ValueError("duplicate case IDs")
    return cases
