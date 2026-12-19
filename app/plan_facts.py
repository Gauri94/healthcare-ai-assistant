"""Plan facts the assistant may state WITHOUT a lookup (M10 step 4b-3).

WHY: in the last full golden set run, 9 of the 16 failing replies came from two gaps. Members
need to know what a claim ID looks like and where to find the nurse line's number. No
document says it and no tool returns it, so the model filled the gap with something
plausible, different each time: "on the back of your ID card", "on your claim letter".

CONCEPT (GIVE THE FACT, NOT A "DON'T"): step 4b-1 showed it on claim IDs. "Don't make up
an example" left 15 made-up IDs in 40 replies; a format to copy left 1. A gap that members
ask about needs an answer, and the product owner decides what it is, not the model.

CONCEPT (ONE SOURCE OF TRUTH): this list is used twice:
    app/llm_agent.py       writes it into the system prompt (what the assistant may say)
    scripts/llm_judge.py   shows it to the judge (what counts as approved)
Before this the judge had its own copy with other wording, and every difference between
the two showed up as a false fail or a false pass. Change a fact here and both follow.

`limit` is for the judge only: where the fact ENDS, so an added detail still fails.

The facts are about our made-up plan. On a real product they'd come from the plan, with
an owner and a review date, because a wrong one is repeated to every member.
"""

from typing import NamedTuple


class Fact(NamedTuple):
    text: str        # stated as written, to the assistant and to the judge
    limit: str = ""  # what it does NOT say, when that isn't obvious (judge only)


PLAN_FACTS = (
    # What they're FOR is part of the fact: the first version gave only the number, and the
    # judge then failed "for your plan or a claim, call member services" (k17, 2 of 3 runs).
    Fact("Member services can help with questions about a plan, its coverage or a claim. Their "
         "number is on the member ID card.",
         limit="where on the card it is (front, back), opening hours, or that they do more than "
               "answer questions"),
    Fact("There is a 24/7 nurse line for questions about symptoms and treatment. Its number is "
         "on the member ID card too.",
         limit="where on the card it is, or other ways to reach it"),
    # The format is the one in get_claim_status's description (a test compares them):
    # safe to copy, because it can never be anyone's claim.
    Fact("A claim ID has the format C-#### (C, a dash, four digits). It's printed on the "
         "claim's Explanation of Benefits (EOB).",
         limit="any other place it's printed"),
    Fact("The subscriber can see claims of dependent children under 18. Adult dependents' claims "
         "are private unless they give written permission."),
)


def as_prompt_lines() -> str:
    """The facts as the system prompt lists them, one per line: "  - Member services' ..."."""
    return "\n".join(f"  - {fact.text}" for fact in PLAN_FACTS)
