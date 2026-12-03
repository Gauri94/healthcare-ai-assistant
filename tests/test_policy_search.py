"""M8 policy search tests.

SDET framing: like the classifier tests in test_safety.py, these check the
CONTRACT (chunking, document isolation, empty results), not search QUALITY.
Quality is measured over many questions by scripts/eval_policy_search.py.
"""

import pytest

from app.policy_search import (
    POLICY_DIR, documents_for_member, load_chunks, search_policy, semantic_search, tokenize,
)

ASHA, BEN = "M123", "M456"

# Both search methods must keep the same security properties.
BOTH_SEARCHES = pytest.mark.parametrize("search", [search_policy, semantic_search], ids=["bm25", "embeddings"])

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
@BOTH_SEARCHES
def test_search_never_returns_another_plans_documents(search, member, question):
    hits = search(member, question, k=10)
    assert not any(hit.chunk.doc_id in FORBIDDEN[member] for hit in hits)


@BOTH_SEARCHES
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
