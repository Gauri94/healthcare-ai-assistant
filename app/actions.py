"""WRITE actions: ordering a replacement ID card (M12 step 6).

Everything before this step only READ data. An order CHANGES something in the
world (a card is printed and mailed), so it gets three protections:

  1. PREPARE, don't act. The LLM's tool, request_id_card, only checks the request
     and returns a PROPOSAL. It changes nothing, so it can run, be retried or be
     abandoned freely.
  2. The MEMBER confirms, not the LLM. The graph pauses (app/graph_agent.py) and the
     app shows a confirm button. The confirmation arrives as a structured API call
     (POST /chat/confirm) with the member's own login. The LLM can't produce it, and
     a prompt injection can't fake it.
  3. EXECUTE ONCE (idempotency). place_id_card_orders() is keyed by the action_id:
     running it twice for the same confirmation returns the SAME orders. That covers
     a double-click, a client retry, and LangGraph re-running the node on resume.

Real flow, Asha (subscriber) on 2026-12-08: "Meera lost her card" ->
    request_id_card(card="medical", person="Meera")
    -> proposal: "a replacement medical ID card (GOLD-PPO) for Meera Rao"
    -> Asha presses Confirm -> order ORD-<id>-1, mailed to the address on file.

For interviews: "The agent can only PROPOSE a write. The member confirms through a
structured call the model can't fake, and execution is idempotent, keyed by a
server-issued action ID. The request is checked again at execution time, because
things can change between proposal and confirmation."
"""

import uuid
from dataclasses import dataclass
from datetime import date
from typing import cast

from app import access, clock, data, eligibility
from app.data import CoverageKind
from app.tools import ToolError

CARD_KINDS = eligibility.KINDS  # ("medical", "dental", "vision"): one card per plan
# The FAQ's own words ("How do I request a new ID card?"), so the confirmation and
# the plan documents never disagree.
DELIVERY = "New cards arrive by mail within 7 to 10 business days."
DIGITAL_CARD = "Your digital ID card is in the member app right away."
REORDER_WAIT_DAYS = 14  # a card of the same kind for the same person ordered sooner -> "already ordered"


@dataclass(frozen=True)
class Order:
    order_id: str
    action_id: str     # the confirmation it came from: the idempotency key
    card: str
    plan_id: str
    person_id: str     # whose card (internal: never shown to the LLM)
    person_name: str
    ordered_by: str    # the logged-in member who confirmed (an audit trail)
    ordered_on: date


# CONCEPT (the store): action_id -> what happened for that confirmation: each proposal's
# Order, or the message saying why it couldn't be placed. In memory, like the LangGraph
# checkpointer: lost on restart. Production: a database table with a UNIQUE constraint
# on (action_id, position), so even two servers can't both insert.
_orders: dict[str, list[Order | str]] = {}


def _resolve_person(requester: data.Member, person: str | None) -> data.Member:
    """Turn the LLM's `person` (a first or full name, or nothing) into a family member.

    SECURITY: the name is looked up ONLY inside the requester's own family, and a
    dependent gets the SAME refusal whether the name exists or not. Otherwise "No one
    named Meera" vs "only the subscriber can" would tell Ravi who is on the plan,
    which only the subscriber may see (step 2). Same idea as step 3's claim message.
    """
    if person is None or not person.strip():
        return requester
    wanted = person.strip().lower()
    family = data.family_of(requester.member_id)
    match = next((m for m in family if wanted in (m.name.lower(), m.name.split()[0].lower())), None)
    if match is not None and match.member_id == requester.member_id:
        return requester  # Asha asking for "Asha"
    if requester.relationship != "self":
        raise ToolError("You can order a card only for yourself. The subscriber can order "
                        "cards for others on the plan.")
    if match is None:
        raise ToolError(f"No one named {person.strip()!r} is on your plan.")
    return match


def _check(requester: data.Member, person: data.Member, card: str, today: date) -> str:
    """Everything that must be true to order this card TODAY. Returns the plan_id."""
    if card not in CARD_KINDS:
        raise ToolError(f"Unknown card type {card!r}: choose medical, dental or vision.")
    if not access.can_order_card_for(requester.member_id, person.member_id):
        raise ToolError("You can't order a card for that person.")  # _resolve_person already filters
    # TYPING: cast tells the type checker "card is one of the 3 kinds": the line above checked it.
    plan_id = eligibility.active_plan(person, cast(CoverageKind, card), today)
    if plan_id is None:
        who = "You have" if person.member_id == requester.member_id else f"{person.name} has"
        raise ToolError(f"{who} no active {card} coverage on {today.isoformat()}, so there's no "
                        f"{card} card to replace.")
    return plan_id


def _recent_order(person_id: str, card: str, today: date) -> Order | None:
    for outcomes in _orders.values():
        for order in outcomes:
            if isinstance(order, Order) and order.person_id == person_id and order.card == card \
                    and (today - order.ordered_on).days < REORDER_WAIT_DAYS:
                return order
    return None


async def request_id_card(member_id: str, card: str, person: str | None = None) -> dict:
    """The LLM's tool: PREPARE a replacement card order. Changes nothing.

    Returns a proposal ({"status": "needs_confirmation", ...}) that the graph turns
    into a confirmation, or {"status": "already_ordered", ...}, or raises ToolError.
    The action_id is added by the graph, one per confirmation (several proposals from
    one reply, "cards for me and Meera", are confirmed together).
    """
    requester = data.MEMBERS.get(member_id)
    if requester is None:
        raise ToolError("Member not found.")
    today = clock.today()
    target = _resolve_person(requester, person)
    card = card.strip().lower()
    plan_id = _check(requester, target, card, today)

    # SEMANTIC duplicates: a NEW request (new action_id) for a card that's already on
    # its way. Idempotency keys can't catch this: it's a different request. A business
    # rule can.
    recent = _recent_order(target.member_id, card, today)
    if recent is not None:
        return {"status": "already_ordered", "card": card, "person": target.name,
                "order_id": recent.order_id, "ordered_on": recent.ordered_on.isoformat(),
                "note": f"A replacement {card} card for {target.name} was already ordered on "
                        f"{recent.ordered_on.isoformat()} ({recent.order_id}). {DELIVERY} {DIGITAL_CARD}"}
    return {"status": "needs_confirmation", "card": card, "plan_id": plan_id, "person": target.name,
            "summary": f"a replacement {card} ID card ({plan_id}) for {target.name}, "
                       f"mailed to the address on file"}


def new_action_id() -> str:
    """A server-issued, unguessable ID for one confirmation (32 hex characters)."""
    return uuid.uuid4().hex


def place_id_card_orders(member_id: str, action_id: str, proposals: list[dict]) -> list[Order | str]:
    """EXECUTE a confirmed action: one Order per proposal, or an error message.

    IDEMPOTENT: a second call with the same action_id returns the SAME orders and
    creates nothing. The check below and the insert at the end have no `await`
    between them, so within one event loop nothing else can run in between. (Across
    several servers, the database's unique key does that job.)
    """
    if action_id in _orders:
        return list(_orders[action_id])  # already placed: same result, nothing new

    requester = data.MEMBERS[member_id]
    today = clock.today()
    outcomes: list[Order | str] = []
    for position, proposal in enumerate(proposals, start=1):
        # CONCEPT (TIME OF CHECK vs TIME OF USE): the proposal was checked when it was
        # made, but the member may confirm later. Check AGAIN now: on 2027-01-01 Ben's
        # medical plan changes, so a SILVER-HMO card proposed on 2026-12-31 and
        # confirmed after midnight would be the wrong card.
        try:
            target = _resolve_person(requester, proposal["person"])
            plan_id = _check(requester, target, proposal["card"], today)
        except ToolError as e:
            outcomes.append(f"I couldn't order the {proposal['card']} card for {proposal['person']}: {e}")
            continue
        if plan_id != proposal["plan_id"]:
            outcomes.append(f"I couldn't order the {proposal['card']} card for {proposal['person']}: the "
                            f"plan changed to {plan_id} since you asked. Please ask again.")
            continue
        outcomes.append(Order(order_id=f"ORD-{action_id[:8].upper()}-{position}", action_id=action_id,
                              card=proposal["card"], plan_id=plan_id, person_id=target.member_id,
                              person_name=target.name, ordered_by=member_id, ordered_on=today))
    _orders[action_id] = outcomes  # orders AND messages, so a replay says the same thing
    return outcomes


def describe(outcomes: list[Order | str]) -> str:
    """The member-facing result, written by CODE (not the LLM): exact order IDs, no paraphrase."""
    lines = []
    for o in outcomes:
        if isinstance(o, Order):
            lines.append(f"Done: I ordered a replacement {o.card} ID card ({o.plan_id}) for "
                         f"{o.person_name}, order {o.order_id}, mailed to the address on file.")
        else:
            lines.append(o)
    if any(isinstance(o, Order) for o in outcomes):
        lines.append(f"{DELIVERY} {DIGITAL_CARD}")
    return "\n".join(lines)
