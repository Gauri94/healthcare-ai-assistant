"""M8 policy search tests.

SDET framing: like the classifier tests in test_safety.py, these check the
CONTRACT (chunking, document isolation, empty results), not search QUALITY.
Quality is measured over many questions by scripts/eval_policy_search.py.
"""

from datetime import date

import numpy as np
import pytest

from app import clock, data
from app.policy_search import (
    POLICY_DIR, _index, _vectors, documents_for_member, hybrid_search, load_chunks,
    reciprocal_rank_fusion, search_policy, semantic_search, tokenize, warm_up,
    weighted_score_fusion,
)

ASHA, BEN = "M123", "M456"

# Every search method must keep the same security properties.
ALL_SEARCHES = pytest.mark.parametrize(
    "search", [search_policy, semantic_search, hybrid_search], ids=["bm25", "embeddings", "hybrid"],
)

SECTIONS_PER_DOCUMENT = {
    "GOLD-PPO": 15, "SILVER-HMO": 15, "DENTAL-PPO": 8, "VISION-PLUS": 6, "FAQ": 11, "PROGRAMS": 6,
}


@pytest.mark.parametrize("doc_id, n_sections", SECTIONS_PER_DOCUMENT.items())
def test_each_section_becomes_one_chunk_with_a_unique_id(doc_id, n_sections):
    chunks = load_chunks(POLICY_DIR / f"{doc_id}.md")
    assert len(chunks) == n_sections
    ids = [c.chunk_id for c in chunks]
    assert len(set(ids)) == len(ids)                         # no duplicate IDs (citations need them)
    assert all(c.doc_id == doc_id and c.chunk_id.startswith(f"{doc_id}#") for c in chunks)
    assert all(c.text and "## " not in c.text for c in chunks)  # no empty or merged sections


def test_every_document_on_disk_is_covered_by_the_test_above():
    # Adding a document without updating SECTIONS_PER_DOCUMENT should fail loudly.
    assert {p.stem for p in POLICY_DIR.glob("*.md")} == set(SECTIONS_PER_DOCUMENT)


def test_each_member_searches_their_own_plans_plus_shared_documents():
    assert documents_for_member(ASHA) == ("GOLD-PPO", "DENTAL-PPO", "VISION-PLUS", "FAQ", "PROGRAMS")
    assert documents_for_member(BEN) == ("SILVER-HMO", "DENTAL-PPO", "FAQ", "PROGRAMS")  # no vision plan
    # M12 step 2: enrollment is PER PERSON. Arjun is on Asha's family plan but not on
    # its vision plan, so Arjun's searches leave VISION-PLUS out.
    assert documents_for_member("M125") == ("GOLD-PPO", "DENTAL-PPO", "FAQ", "PROGRAMS")


def test_the_documents_follow_the_plans_active_on_the_date(monkeypatch):
    # M12 step 4: Ravi dropped vision on 2026-08-31, so on 2026-12-08 no VISION-PLUS.
    assert documents_for_member("M124") == ("GOLD-PPO", "DENTAL-PPO", "FAQ", "PROGRAMS")
    assert documents_for_member("M124", on=date(2026, 8, 31))[2] == "VISION-PLUS"
    # Ben searches GOLD-PPO from 2027-01-01: by an explicit date, or by the injected clock.
    assert documents_for_member(BEN, on=date(2027, 1, 1)) == ("GOLD-PPO", "DENTAL-PPO", "FAQ", "PROGRAMS")
    monkeypatch.setattr(clock, "today", lambda: date(2027, 1, 1))
    assert documents_for_member(BEN)[0] == "GOLD-PPO"


# SECURITY: the most important property. A wrong-plan answer ("yes, IVF is
# covered") would be a real harm to a SILVER-HMO member, whose plan excludes it.
#
# SDET LESSON (found by mutation testing): this test first compared results with
# documents_for_member(member), the function under test. When that function was
# broken on purpose to return EVERY document, the test still passed: it was
# checking the code against itself. A test needs an INDEPENDENT expected answer
# (an "oracle"), so the forbidden documents are written out by hand here.
FORBIDDEN = {ASHA: {"SILVER-HMO"}, BEN: {"GOLD-PPO", "VISION-PLUS"}}


@pytest.mark.parametrize("question", [
    "Is IVF covered?", "emergency room copay", "prescription drug tiers",
    "out-of-network care", "eye exam and glasses", "dental cleanings",
])
@pytest.mark.parametrize("member", [ASHA, BEN])
@ALL_SEARCHES
def test_search_never_returns_another_plans_documents(search, member, question):
    hits = search(member, question, k=10)
    assert not any(hit.chunk.doc_id in FORBIDDEN[member] for hit in hits)


@ALL_SEARCHES
def test_member_without_vision_plan_gets_no_vision_sections(search):
    # Embeddings make this test stronger: they ALWAYS return k results, and "eyeglasses"
    # is close in meaning to the vision sections, so any leak would show up here.
    hits = search(BEN, "how often can I get new eyeglasses and contact lenses", k=10)
    assert hits, "expected some (non-vision) results"
    assert not any(hit.chunk.doc_id == "VISION-PLUS" for hit in hits)


def test_same_question_gets_each_plans_own_answer():
    asha = search_policy(ASHA, "Is IVF covered?")[0].chunk
    ben = search_policy(BEN, "Is IVF covered?")[0].chunk
    assert (asha.doc_id, ben.doc_id) == ("GOLD-PPO", "SILVER-HMO")
    assert "up to three IVF cycles" in asha.text
    # Stopwords ("is", "not", "this") are dropped only from the words we SEARCH with.
    # The text must stay exactly as written: in step 5, it's what the LLM reads.
    assert "is not covered under this plan" in ben.text


@pytest.mark.parametrize("question, chunk_id", [
    ("Is IVF covered?", "GOLD-PPO#fertility-and-assisted-reproductive-technology"),
    ("How much is a generic prescription?", "GOLD-PPO#prescription-drugs"),
    ("Are braces covered for my son?", "DENTAL-PPO#orthodontics"),
])
def test_exact_terms_find_the_right_section(question, chunk_id):
    hits = search_policy(ASHA, question)
    assert hits[0].chunk.chunk_id == chunk_id
    assert hits == sorted(hits, key=lambda h: h.score, reverse=True)  # best first


def test_tokenize_drops_stopwords_but_keeps_domain_words():
    assert tokenize("Can I see a therapist?") == ["therapist"]
    # "find" (Find a Provider) and "out" (out-of-network) are in sklearn's stopword
    # list, but they carry meaning in health plan text, so we keep them.
    assert tokenize("How do I find an out-of-network doctor?") == ["find", "out", "network", "doctor"]


# M8 step 5a: contraction endings ('s, 'm, 't...) are removed, and nothing else is.
# SDET: each case guards one piece of the regex; deleting that piece breaks it
# (mutation-tested). The quote example is 'specialist', not 'covered', on purpose:
# only a quoted word starting with an ending letter ("s") tests the \b.
@pytest.mark.parametrize("text, expected", [
    ("what's the weather in Paris?", ["weather", "paris"]),    # no stray 's'
    ("what’s the weather in Paris?", ["weather", "paris"]),    # curly apostrophe (phones)
    ("WHAT'S THE WEATHER IN PARIS?", ["weather", "paris"]),    # capitals: lowercased first
    ("I'm diabetic", ["diabetic"]),                            # no stray 'm'
    ("I'll need an x-ray", ["need", "x", "ray"]),              # the one-letter 'x' is KEPT
    ("Is Tier 1 cheaper?", ["tier", "1", "cheaper"]),          # digits kept
    ("the subscriber's dependents' claims", ["subscriber", "dependents", "claims"]),
    ("my 'specialist' visit", ["specialist", "visit"]),        # a quote mark isn't a contraction:
                                                               # 's is followed by more letters
])
def test_tokenize_removes_contraction_endings_and_nothing_else(text, expected):
    assert tokenize(text) == expected


def test_a_stray_s_no_longer_matches_the_plans_possessive():
    # Before 5a this returned 3 sections: the 's' of "what's" matched "plan's".
    # Our documents can't answer it, so keyword search should find nothing.
    assert search_policy(ASHA, "what's the weather in Paris?") == []


def test_question_made_only_of_stopwords_finds_nothing():
    # Before stopword removal, this matched FAQ headings ("How do I...", "What is...")
    # on common words alone, and returned a confident but meaningless answer.
    assert search_policy(ASHA, "What can I do?") == []


def test_no_matching_words_returns_nothing():
    # [] is what later lets the assistant say "I couldn't find that" instead of guessing.
    assert search_policy(ASHA, "xyz qqq") == []


def test_k_limits_the_number_of_results():
    assert len(search_policy(ASHA, "covered plan", k=2)) == 2


def test_unknown_member_is_an_error_not_an_empty_result():
    # An empty list would look like "nothing in your plan covers this": misleading.
    with pytest.raises(ValueError, match="M999"):
        search_policy("M999", "Is IVF covered?")


# --- Semantic search (M8 step 3) ---------------------------------------------

def test_semantic_search_finds_a_section_with_no_shared_words():
    # The reason we added embeddings: BM25 finds NOTHING here (the plan says
    # "psychotherapy", never "therapist").
    assert search_policy(ASHA, "Can I see a therapist?") == []
    top3 = [hit.chunk.chunk_id for hit in semantic_search(ASHA, "Can I see a therapist?")]
    assert "GOLD-PPO#behavioral-health-services" in top3


def test_semantic_search_always_returns_k_results_even_for_nonsense():
    # A KNOWN LIMIT, pinned down so step 5 can't forget it: unlike BM25, embeddings
    # never say "nothing found". Deciding that needs a separate check.
    assert search_policy(ASHA, "xyz qqq") == []
    assert len(semantic_search(ASHA, "xyz qqq", k=3)) == 3


def test_semantic_search_results_are_best_first():
    hits = semantic_search(BEN, "Is IVF covered?", k=5)
    assert hits[0].chunk.chunk_id == "SILVER-HMO#fertility-and-assisted-reproductive-technology"
    assert hits == sorted(hits, key=lambda h: h.score, reverse=True)


# --- Hybrid search (M8 step 4) -----------------------------------------------

def test_score_fusion_worked_by_hand():
    # 3 sections. Each side is rescaled to 0..1 first (min-max):
    #   BM25        [4, 2, 0]        -> [1, 0.5, 0]
    #   embeddings  [0.7, 0.5, 0.6]  -> [1, 0, 0.5]
    # 0.8 x embeddings + 0.2 x BM25  =  [0.8 + 0.2, 0 + 0.1, 0.4 + 0]  =  [1.0, 0.1, 0.4]
    fused = weighted_score_fusion(np.array([4.0, 2.0, 0.0]), np.array([0.7, 0.5, 0.6]), alpha=0.8)
    assert np.allclose(fused, [1.0, 0.1, 0.4])


def test_score_fusion_when_bm25_matches_nothing_follows_embeddings():
    # "Can I see a therapist?" gives BM25 scores of all 0. Min-max would divide by
    # 0 (highest - lowest); instead the BM25 part is 0 everywhere, no NaN, and
    # embeddings alone decide the order.
    fused = weighted_score_fusion(np.zeros(3), np.array([0.5, 0.7, 0.6]))
    assert not np.isnan(fused).any()
    assert list(np.argsort(-fused)) == [1, 2, 0]


def test_rrf_puts_a_section_in_both_lists_above_embeddings_first_choice():
    # Why RRF lost on our eval (the glasses question, in miniature). Section 0 is
    # embeddings' 1st choice but shares no word with the question; section 1 is
    # 2nd by meaning, and BM25 matched it.
    #   section 0: embeddings rank 1 only           1/61         = 0.0164
    #   section 1: BM25 rank 1 + embeddings rank 2  1/61 + 1/62  = 0.0325   <- wins
    fused = reciprocal_rank_fusion(np.array([0.0, 1.0]), np.array([0.9, 0.8]))
    assert np.allclose(fused, [1 / 61, 1 / 61 + 1 / 62])


def test_hybrid_finds_the_tooth_question_that_embeddings_missed():
    # The reason for step 4: embeddings rank "Basic services" 5th; BM25 finds it
    # through the exact word "tooth" ("simple tooth extractions").
    question = "my tooth needs to be pulled, how much will I pay?"
    assert "DENTAL-PPO#basic-services" not in [h.chunk.chunk_id for h in semantic_search(ASHA, question)]
    assert hybrid_search(ASHA, question)[0].chunk.chunk_id == "DENTAL-PPO#basic-services"


def test_hybrid_keeps_what_embeddings_found_with_no_shared_words():
    # BM25 contributes nothing here (all zeros), so embeddings carry the answer.
    top3 = [hit.chunk.chunk_id for hit in hybrid_search(ASHA, "Can I see a therapist?")]
    assert "GOLD-PPO#behavioral-health-services" in top3


def test_hybrid_results_are_best_first():
    hits = hybrid_search(BEN, "Is IVF covered?", k=5)
    assert hits[0].chunk.chunk_id == "SILVER-HMO#fertility-and-assisted-reproductive-technology"
    assert hits == sorted(hits, key=lambda h: h.score, reverse=True)


# --- Abstention (M8 step 5b) ---------------------------------------------------

def test_hybrid_returns_nothing_for_an_off_topic_question():
    # Before 5b, the weather got 3 sections (Urgent care first). Its best similarity
    # is 0.407, below MIN_SIMILARITY (0.50), so now: nothing found.
    question = "What's the weather in Paris tomorrow?"
    assert hybrid_search(ASHA, question) == []
    # semantic_search, the measuring baseline, is unchanged: abstention is hybrid's job.
    assert len(semantic_search(ASHA, question, k=3)) == 3


def test_abstention_does_not_block_questions_in_members_own_words():
    # The two lowest-scoring answerable questions that hybrid gets right (0.569 and
    # 0.602, see scripts/eval_abstention.py). They share few or no words with their
    # sections, so they're the first real questions a higher threshold would block.
    assert hybrid_search(ASHA, "can I get my tummy tucked")
    assert hybrid_search(ASHA, "Can I see a therapist?")


def test_min_similarity_switches_abstention_on_and_off():
    # "Is IVF covered?" has a best similarity of 0.827: answered at the default,
    # answered with abstention off (0), and refused at an impossible bar (0.99).
    assert len(hybrid_search(ASHA, "Is IVF covered?")) == 3
    assert len(hybrid_search(ASHA, "Is IVF covered?", min_similarity=0.0)) == 3
    assert hybrid_search(ASHA, "Is IVF covered?", min_similarity=0.99) == []


def test_abstention_checks_the_raw_similarity_not_the_fused_score():
    # The fused score of the best section is 0.80 or more for EVERY question (min-max
    # gives the embeddings' best section 1.0), so a check on it could never fire.
    # At a 0.6 bar: the weather's raw similarity is 0.407 (refused) but its fused
    # score would be 0.80 (answered). This fails if someone checks the fused score.
    assert hybrid_search(ASHA, "What's the weather in Paris tomorrow?", min_similarity=0.6) == []


# --- Warm-up at server start (M8 step 5c) -------------------------------------

def test_warm_up_builds_one_index_per_members_set_of_documents():
    # Start cold, as a fresh server process would.
    _vectors.cache_clear()
    _index.cache_clear()
    warm_up()
    # PYTHON: lru_cache's cache_info().currsize = how many results are stored.
    # 5 members, but only 3 different sets of documents (Asha, Ravi and Meera share
    # one; Arjun has no vision plan; Ben) -> 3 sets of vectors and 3 BM25 indexes.
    expected = len({documents_for_member(m) for m in data.MEMBERS})
    assert _vectors.cache_info().currsize == expected == 3
    assert _index.cache_info().currsize == expected
