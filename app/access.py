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

ADULT_AGE = 18  # the FAQ's line: "dependent children under 18" vs "18 and older"


def today() -> date:
    """The date used for age checks.

    CONCEPT (INJECT THE CLOCK): time is an INPUT to this rule. Meera turns 18 on
    2032-05-10, and from that day Asha may no longer see Meera's claims. A test
    that reads the real clock would pass today and fail on that date, a "time bomb".
    So the code asks THIS function for the date, and the tests replace it with a
    fixed day (tests/conftest.py pins 2026-12-08), the same idea as replacing the
    LLM with FakeLLM.
    NOTE: date.today() is the SERVER's local date. Around midnight, a member in
    another time zone may already be on the next day. Fine for a birthday cut-off
    here; a real system decides whose time zone counts.
    """
    return date.today()


def age_on(date_of_birth: date, on: date) -> int:
    """Age in whole years on a given date.

    Years between the two dates, minus 1 if the birthday hasn't come yet that year.
    Meera (born 2014-05-10):
        on 2032-05-09:  2032 - 2014 = 18, birthday not yet reached -> 17
        on 2032-05-10:  18, birthday reached                       -> 18
    PYTHON: tuples compare item by item, so (5, 9) < (5, 10) is True ("May 9 comes
    before May 10"), and True counts as 1 when subtracted.
    Born on February 29: in a non-leap year, (2, 28) < (2, 29), so the birthday
    counts as March 1. (Legal rules on this vary; we keep the simple one.)
    """
    birthday_not_reached = (on.month, on.day) < (date_of_birth.month, date_of_birth.day)
    return on.year - date_of_birth.year - birthday_not_reached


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
