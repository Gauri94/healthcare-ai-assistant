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

M10 step 4b-5 adds WORD_MEANINGS, the same idea for insurance terms: 16 of 50 replies used
one ("copay", "prior authorization") and never said what it means. Fixed wording, because
a wrong meaning misleads as much as a wrong amount (a deductible is NOT the most you pay).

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
         "number is on the back of the member ID card.",
         limit="the front of the card, opening hours, or that they do more than answer questions"),
    Fact("There is a 24/7 nurse line for questions about symptoms and treatment. Its number is "
         "on the back of the member ID card too.",
         # "BACK": decided by the product owner in step 4b-5. Told only "on the card", the
         # model still wrote "the back" in 2 of 50 replies, against the prompt's own rule.
         limit="what else is on the card, or other ways to reach it"),
    # The format is the one in get_claim_status's description (a test compares them):
    # safe to copy, because it can never be anyone's claim.
    Fact("A claim ID has the format C-#### (C, a dash, four digits). It's printed on the "
         "claim's Explanation of Benefits (EOB), the statement sent after a claim is processed.",
         limit="any other place it's printed, or what else an EOB says"),
    # Both halves are in our FAQ ("What is an Explanation of Benefits?"). As a fact it needs
    # no search: a claim lookup says what is owed, and the member's next question is "to whom?"
    Fact("When a member owes something on a claim, their provider sends the bill. An EOB isn't "
         "a bill.", limit="when the bill comes, or how to pay it"),
    # The two terms are explained INSIDE the fact, because the assistant states it as written.
    Fact("The subscriber (the person who holds the coverage) can see claims of dependents "
         "(covered family members) who are children under 18. Adult dependents' claims are "
         "private unless they give written permission."),
)

# Meanings a member can read in one glance. Ours, from the FAQ where it defines the term.
WORD_MEANINGS = {
    "copay": "a fixed amount you pay for a service",
    "coinsurance": "the percentage of the cost that you pay",
    "deductible": "what you pay in a year before the plan starts paying for most services",
    "out-of-pocket maximum": "the most you pay in a year for covered care",
    "prior authorization": "the plan's approval before you get the care",
    "in-network": "from a provider in your plan's network",
    "CPT code": "the 5-digit code for a procedure",
}


def as_prompt_lines() -> str:
    """The facts as the system prompt lists them, one per line: "  - Member services' ..."."""
    return "\n".join(f"  - {fact.text}" for fact in PLAN_FACTS)


def word_meanings() -> str:
    """One line for both prompts: "copay (a fixed amount you pay for a service); ..."."""
    return "; ".join(f"{term} ({meaning})" for term, meaning in WORD_MEANINGS.items())
