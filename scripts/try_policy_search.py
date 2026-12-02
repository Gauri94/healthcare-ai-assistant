"""Try the M8 policy search (keyword / BM25) on member-style questions.

Run from the project folder:   uv run python -m scripts.try_policy_search

Each question lists the section a human would expect, so you can see at a glance
where keyword search works and where it fails. Step 2 turns this into a proper
measurement (recall@k), just like the emergency detector in M6.
"""

from app.policy_search import search_policy

ASHA, BEN = "M123", "M456"  # Asha: GOLD-PPO + dental + vision. Ben: SILVER-HMO + dental, no vision.

# (member, question, the chunk that actually answers it)
QUESTIONS = [
    # Questions that use the SAME words as the documents
    (ASHA, "Is IVF covered?", "GOLD-PPO#fertility-and-assisted-reproductive-technology"),
    (BEN, "Is IVF covered?", "SILVER-HMO#fertility-and-assisted-reproductive-technology"),
    (ASHA, "How much is a generic prescription?", "GOLD-PPO#prescription-drugs"),
    (BEN, "What if I see a specialist without a referral?", "SILVER-HMO#specialist-visits"),
    (ASHA, "Are braces covered for my son?", "DENTAL-PPO#orthodontics"),
    (ASHA, "What is an EOB?", "FAQ#what-is-an-explanation-of-benefits-eob"),
    (ASHA, "Is there a program to help me quit smoking?", "PROGRAMS#tobacco-cessation-program"),
    # Questions in a member's OWN words
    (ASHA, "Can I see a therapist?", "GOLD-PPO#behavioral-health-services"),
    (ASHA, "Does my plan pay for a wheelchair?", "GOLD-PPO#durable-medical-equipment"),
    (ASHA, "I feel really down and want to talk to someone", "GOLD-PPO#behavioral-health-services"),
    (ASHA, "can I get my tummy tucked", "GOLD-PPO#exclusions"),
    (ASHA, "how long does the plan take to approve an MRI", "GOLD-PPO#prior-authorization"),
    (ASHA, "I lost my insurance card", "FAQ#how-do-i-request-a-new-id-card"),
    (ASHA, "can I look at my 20 year old daughter's claims", "FAQ#can-i-see-my-dependents-claims"),
    # Nothing in the documents matches at all
    (ASHA, "xyz qqq", None),
]


def main() -> None:
    found = 0
    for member, question, expected in QUESTIONS:
        hits = search_policy(member, question)
        top = hits[0].chunk.chunk_id if hits else None
        found += top == expected
        print(f"\n{'OK  ' if top == expected else 'MISS'} [{member}] {question}")
        print(f"       expected: {expected}")
        for hit in hits:
            print(f"       {hit.score:5.2f}  {hit.chunk.chunk_id}")
        if not hits:
            print("       (nothing found)")
    print(f"\nRight section ranked first: {found}/{len(QUESTIONS)}")


if __name__ == "__main__":
    main()
