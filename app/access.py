"""Who may see whose claims (M12 step 3): access by RELATIONSHIP and AGE.

CONCEPT (ownership -> ABAC): until now the rule was OWNERSHIP: "a claim is visible
only to its member" (claim.member_id == logged-in member). Families need more:
the answer depends on ATTRIBUTES of the people involved (who the viewer is to the
patient, the patient's age today, a permission on file). Rules over attributes
like these are called ATTRIBUTE-BASED ACCESS CONTROL (ABAC). Role-based access
(RBAC: "subscribers can see claims") isn't enough here: Asha is a subscriber
either way, yet may see Meera's claims and not Arjun's.

THE RULE (from our FAQ, "Can I see my dependents' claims?"): may the viewer see
the patient's claims?
  1. the viewer IS the patient                                  -> yes
  2. the viewer is the patient's SUBSCRIBER, and the patient is
       a dependent under 18 on that date                        -> yes
       18 or older, with written permission on file             -> yes
       18 or older, without                                     -> no
  3. anyone else (a spouse, a sibling, another family)          -> no
On 2026-12-08, for Asha (subscriber of S100):
    Meera  (born 2014-05-10, age 12)                 yes  (minor)
    Arjun  (born 2006-02-20, age 20)                 no   (adult, no permission)
    Ravi   (born 1979-11-02, age 47, permission)     yes  (permission on file)
Ravi asking for Meera's claims: no. Our FAQ gives this right to the SUBSCRIBER
only. (Some real plans let either parent of a minor see them; ours doesn't.)

WHY AN ADULT CHILD'S CLAIMS ARE PRIVATE, even from the parent who pays: at 18 a
person controls their own health information. A claim can reveal a lot (a
specialist, a test, a prescription), so the default is private unless they agree.

OUT OF SCOPE (a real plan also needs these): even for MINORS, some services are
confidential from parents (state minor-consent laws; substance-use treatment
records have extra federal protection), and a member can ask for "confidential
communications" so mail about them isn't sent to the subscriber's address.

For interviews: "Ownership checks weren't enough once families came in, so access
became attribute-based: relationship to the patient, the patient's age on today's
date, and permissions on file. The rule lives in one function, every data path
calls it, and the clock is injected so tests pin the date."
"""

from datetime import date

from app import data
from app.clock import age_on  # today() and age_on() moved to app/clock.py in step 4

ADULT_AGE = 18  # the FAQ's line: "dependent children under 18" vs "18 and older"


def can_view_claims(viewer_id: str, patient_id: str, on: date) -> bool:
    """May `viewer_id` see `patient_id`'s claims on date `on`? (THE RULE above.)

    SECURITY: viewer_id is the LOGGED-IN member (from the login token, never from
    the chat or the LLM), and patient_id comes from OUR data (the claim's owner),
    never from the request. Unknown IDs mean no.
    """
    if viewer_id == patient_id:
        return True  # rule 1
    viewer = data.MEMBERS.get(viewer_id)
    patient = data.MEMBERS.get(patient_id)
    if viewer is None or patient is None:
        return False
    # Rule 3: only the subscriber of the patient's OWN family has rule 2's rights.
    if viewer.relationship != "self" or viewer.subscriber_id != patient.subscriber_id:
        return False
    # Rule 2: the viewer is the patient's subscriber.
    if age_on(patient.date_of_birth, on) < ADULT_AGE:
        return True
    return patient.shares_claims_with_subscriber


def identities_visible_to(member_id: str) -> list[data.Member]:
    """Whose NAMES may this member know? (M9 step 1, the same rule as get_my_coverage.)

    The subscriber: the whole family. A dependent: the subscriber (whose name is on
    their ID card) and themselves, nobody else. Unknown member: nobody.
    Asha -> [Asha, Ravi, Arjun, Meera]   Ravi -> [Asha, Ravi]   Ben -> [Ben]
    """
    if member_id not in data.MEMBERS:
        return []
    family = data.family_of(member_id)  # subscriber first
    if family[0].member_id == member_id:
        return family
    return [family[0], data.MEMBERS[member_id]]


def can_order_card_for(requester_id: str, person_id: str) -> bool:
    """May `requester_id` order a replacement ID card for `person_id`? (M12 step 6)

    Yourself, always. Anyone in your family, if you're the SUBSCRIBER. A card shows
    ENROLLMENT (name, member ID, plan), the subscriber's business since step 2, and
    it's mailed to the subscriber's address anyway. No age rule: a card is not
    health data, unlike a claim. A dependent (Ravi) may order only their own.
    """
    if requester_id == person_id:
        return True
    requester = data.MEMBERS.get(requester_id)
    person = data.MEMBERS.get(person_id)
    if requester is None or person is None:
        return False
    return requester.relationship == "self" and requester.subscriber_id == person.subscriber_id
