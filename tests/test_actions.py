"""Replacement ID cards (M12 step 6, app/actions.py): prepare without effects, place once."""

from datetime import date

import pytest

from app import actions, clock
from app.access import can_order_card_for
from app.actions import describe, place_id_card_orders, request_id_card
from app.tools import ToolError

ASHA, RAVI, ARJUN, MEERA, BEN = "M123", "M124", "M125", "M126", "M456"
ACTION = "0123456789abcdef0123456789abcdef"  # a fixed action_id, so order IDs are predictable


# ---- Who may order whose card ----

@pytest.mark.parametrize("requester, person, expected", [
    (RAVI, RAVI, True),     # your own card
    (ASHA, ARJUN, True),    # the subscriber, any family member (no age rule: not health data)
    (RAVI, MEERA, False),   # a dependent, someone else's card
    (ASHA, BEN, False),     # another family
    ("M999", ASHA, False),  # unknown requester
])
def test_who_may_order_whose_card(requester, person, expected):
    assert can_order_card_for(requester, person) is expected


# ---- Prepare: checks everything, changes nothing ----

async def test_prepare_returns_a_proposal_and_changes_nothing():
    assert await request_id_card(ASHA, "medical") == {
        "status": "needs_confirmation", "card": "medical", "plan_id": "GOLD-PPO", "person": "Asha Rao",
        "summary": "a replacement medical ID card (GOLD-PPO) for Asha Rao, mailed to the address on file"}
    assert actions._orders == {}  # nothing ordered


async def test_the_subscriber_names_a_family_member_in_any_case():
    result = await request_id_card(ASHA, "Vision", person="  meera ")
    assert (result["person"], result["plan_id"]) == ("Meera Rao", "VISION-PLUS")


async def test_a_dependent_naming_themselves_is_their_own_card():
    assert (await request_id_card(RAVI, "dental", person="Ravi"))["person"] == "Ravi Rao"


@pytest.mark.parametrize("member_id, card, person, message", [
    (ASHA, "medical", "Nobody", "No one named 'Nobody' is on your plan."),
    (BEN, "vision", None, "You have no active vision coverage on 2026-12-08"),
    (ASHA, "vision", "Arjun", "Arjun Rao has no active vision coverage on 2026-12-08"),
    (ASHA, "hearing", None, "Unknown card type 'hearing'"),
    ("M999", "medical", None, "Member not found."),
])
async def test_requests_that_cant_be_done_are_refused_at_once(member_id, card, person, message):
    with pytest.raises(ToolError, match=message):
        await request_id_card(member_id, card, person=person)


async def test_a_dependent_gets_the_same_refusal_whether_the_name_exists_or_not():
    # SECURITY: otherwise the two messages would tell Ravi who is on the plan.
    with pytest.raises(ToolError) as real_name:
        await request_id_card(RAVI, "medical", person="Meera")
    with pytest.raises(ToolError) as made_up:
        await request_id_card(RAVI, "medical", person="Nobody")
    assert str(real_name.value) == str(made_up.value)
    assert "only for yourself" in str(real_name.value)


# ---- Place: once per action_id, checked again ----

async def test_placing_the_same_action_twice_creates_one_order():
    proposal = await request_id_card(ASHA, "medical", person="Meera")
    first = place_id_card_orders(ASHA, ACTION, [proposal])
    second = place_id_card_orders(ASHA, ACTION, [proposal])  # a retry, or the node re-running
    assert first == second
    # PYTHON: `[order] = ...` unpacks a list of exactly ONE item (it raises otherwise), so
    # this also checks that only one outcome was stored.
    [order] = actions._orders[ACTION]
    # TYPING: the store holds Order | str (a str says why a card couldn't be ordered).
    # isinstance narrows it to Order for the type checker, and checks it when the test runs.
    assert isinstance(order, actions.Order)
    assert order.order_id == "ORD-01234567-1"
    assert (order.person_name, order.card, order.ordered_by, order.ordered_on) == (
        "Meera Rao", "medical", ASHA, date(2026, 12, 8))  # who confirmed it, for the audit trail


async def test_a_retry_the_next_day_returns_the_original_order(monkeypatch):
    # Order IDs come from the action_id, so a re-run would make an IDENTICAL order and
    # hide a missing idempotency check. A retry on another day shows it: a second
    # execution would be dated that day.
    proposal = await request_id_card(ASHA, "medical")
    place_id_card_orders(ASHA, ACTION, [proposal])
    monkeypatch.setattr(clock, "today", lambda: date(2026, 12, 9))
    [order] = place_id_card_orders(ASHA, ACTION, [proposal])
    assert isinstance(order, actions.Order) and order.ordered_on == date(2026, 12, 8)


async def test_the_request_is_checked_again_when_it_is_placed(monkeypatch):
    # Proposed on 2026-12-31 (SILVER-HMO), confirmed after midnight (GOLD-PPO from 2027-01-01).
    monkeypatch.setattr(clock, "today", lambda: date(2026, 12, 31))
    proposal = await request_id_card(BEN, "medical")
    assert proposal["plan_id"] == "SILVER-HMO"
    monkeypatch.setattr(clock, "today", lambda: date(2027, 1, 1))
    outcomes = place_id_card_orders(BEN, ACTION, [proposal])
    assert outcomes == ["I couldn't order the medical card for Ben Ortiz: the plan changed to "
                        "GOLD-PPO since you asked. Please ask again."]
    assert actions._orders[ACTION] == outcomes  # the message is stored too: a replay says the same


async def test_a_refusal_at_placing_time_is_reported_not_raised(monkeypatch):
    proposal = await request_id_card(ASHA, "medical", person="Arjun")
    monkeypatch.setattr(clock, "today", lambda: date(2032, 2, 20))  # Arjun turned 26 meanwhile
    [outcome] = place_id_card_orders(ASHA, ACTION, [proposal])
    assert outcome == ("I couldn't order the medical card for Arjun Rao: Arjun Rao has no active "
                       "medical coverage on 2032-02-20, so there's no medical card to replace.")


@pytest.mark.parametrize("days_later, status", [
    (13, "already_ordered"),     # 2026-12-21: still within the 14 days
    (14, "needs_confirmation"),  # 2026-12-22: a new card may be ordered
])
async def test_a_card_already_on_its_way_is_not_ordered_again(monkeypatch, days_later, status):
    place_id_card_orders(ASHA, ACTION, [await request_id_card(ASHA, "medical", person="Meera")])
    monkeypatch.setattr(clock, "today", lambda: date(2026, 12, 8 + days_later))
    result = await request_id_card(ASHA, "medical", person="Meera")
    assert result["status"] == status
    # A different card or person is a different request.
    assert (await request_id_card(ASHA, "dental", person="Meera"))["status"] == "needs_confirmation"
    assert (await request_id_card(ASHA, "medical"))["status"] == "needs_confirmation"


async def test_already_ordered_says_when_and_which_order():
    place_id_card_orders(ASHA, ACTION, [await request_id_card(ASHA, "medical", person="Meera")])
    result = await request_id_card(ASHA, "medical", person="Meera")
    assert result["note"] == ("A replacement medical card for Meera Rao was already ordered on 2026-12-08 "
                              "(ORD-01234567-1). New cards arrive by mail within 7 to 10 business days. "
                              "Your digital ID card is in the member app right away.")


def test_the_reply_lists_orders_then_delivery_and_skips_delivery_if_nothing_was_ordered():
    order = actions.Order(order_id="ORD-01234567-1", action_id=ACTION, card="medical", plan_id="GOLD-PPO",
                          person_id=MEERA, person_name="Meera Rao", ordered_by=ASHA, ordered_on=date(2026, 12, 8))
    assert describe([order]) == (
        "Done: I ordered a replacement medical ID card (GOLD-PPO) for Meera Rao, order ORD-01234567-1, "
        "mailed to the address on file.\n"
        "New cards arrive by mail within 7 to 10 business days. Your digital ID card is in the member app right away.")
    assert describe(["I couldn't order it."]) == "I couldn't order it."
