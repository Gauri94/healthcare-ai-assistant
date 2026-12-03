"""Policy search (M8): find the document sections that answer a member's question.

CONCEPT (RAG = Retrieval-Augmented Generation): an OPEN-BOOK EXAM for the LLM.
The LLM doesn't know OUR plan's rules ("is IVF covered on GOLD-PPO?"): they're
private, specific, and change every year. So before it answers:
  1. RETRIEVE: find the few document sections that are relevant     <- this file
  2. AUGMENT:  put them into the prompt                              (step 5)
  3. GENERATE: the LLM answers FROM them and cites them              (step 5)
Why not paste the whole document into every prompt? Cost (you pay per token),
accuracy (models miss details buried in long prompts), and it scales badly: a
real plan document is 100+ pages, and there are hundreds of plans.

CONCEPT (two kinds of data, two ways to answer):
  - STRUCTURED facts about ONE member (claims, deductible used, eligibility) live
    in databases / JSON APIs and are read by TOOLS (app/tools.py). Exact numbers.
  - DOCUMENTS with rules for EVERYONE (plan documents, FAQ, programs) are text,
    searched here. "How much of MY deductible is left?" -> tool.
    "Does the deductible apply to preventive care?" -> this search.

CONCEPT (CHUNKING): we search over CHUNKS, not whole documents, because the
answer is usually one paragraph. Our documents are already organized by topic
("## Emergency care", "## Prescription drugs"), so each section becomes one chunk.
This is STRUCTURE-AWARE chunking: split where the document's own structure says
a new topic starts, so no rule gets cut in half. (Documents without structure
need fixed-size chunks with some overlap instead.)
  "RULE" here means a COVERAGE RULE: a sentence in a plan document that says what is
  covered, what you pay, and on what CONDITIONS. For example (GOLD-PPO.md):
    "The emergency room copay is $250 per visit and is waived if you are admitted
     to the hospital."
  The condition at the end is often the part that matters most. Cutting GOLD-PPO.md
  every 30 words splits exactly this sentence: one piece ends "...is waived if you"
  and the next starts "are admitted to the hospital."
  (Not the regex RULES of the emergency detector in M6, and not the "golden rule"
  of evaluation: same word, different things.)
  WHY IT MATTERS, a real example from SILVER-HMO.md: cutting every 21 words gives
  one piece ending "...in vitro fertilization (IVF) and egg" and the next starting
  "freezing, is not covered under this plan." A search for "IVF" finds the FIRST
  piece, so in step 5 the LLM would never see "not covered" and could tell Ben that
  IVF is covered.
  With one chunk per section, the whole rule stays together.

  MEASURED on the 35-question eval set: how often the WHOLE right section is in the
  top 3, and how many words those 3 results add up to (what the LLM reads in step 5):
      fixed 15 words      0.00    34 words   <- every rule gets cut
      fixed 60 words      0.51   136 words
      fixed 240 words     0.74   479 words   <- finds it, buried in 5x more text
      one per section     0.69    94 words   <- used
  Fixed-size isn't wrong in general: it's the fallback for text with NO structure
  (scanned PDFs, emails, transcripts). Real plan documents have sections that run
  for pages; then split by headings first, split long sections into pieces of a few
  hundred words with some overlap, keep the heading on every piece, and choose the
  size by measuring, as above.
"""

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from app import data
from app.embeddings import embed_passages, embed_query

POLICY_DIR = Path(__file__).resolve().parent.parent / "data" / "policies"

# Documents every member can search, whatever their plans.
SHARED_DOCUMENTS = ("FAQ", "PROGRAMS")


@dataclass(frozen=True)
class PolicyChunk:
    chunk_id: str  # e.g. "GOLD-PPO#prescription-drugs": a stable ID, used for CITATIONS later
    doc_id: str    # e.g. "GOLD-PPO" or "FAQ": which document this came from (= file name)
    section: str   # e.g. "Prescription drugs": the section heading
    text: str      # the section's paragraph


@dataclass(frozen=True)
class SearchHit:
    chunk: PolicyChunk
    score: float  # BM25 score: higher = more relevant. Only meaningful within one search.


def _slug(title: str) -> str:
    """'Behavioral health services' -> 'behavioral-health-services' (safe for IDs)."""
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def load_chunks(path: Path) -> list[PolicyChunk]:
    """One chunk per '## ' section. The file name is the document ID (GOLD-PPO.md -> GOLD-PPO)."""
    doc_id = path.stem  # PYTHON (pathlib): .stem = file name without the extension
    chunks = []
    # Split the text at every "## " heading. Piece [0] is the "# title" line before
    # the first section, so [1:] skips it.
    for block in path.read_text().split("\n## ")[1:]:
        # PYTHON: "a\nb\nc".partition("\n") -> ("a", "\n", "b\nc"): heading, separator, rest.
        section, _, body = block.partition("\n")
        chunks.append(PolicyChunk(
            chunk_id=f"{doc_id}#{_slug(section)}",
            doc_id=doc_id,
            section=section.strip(),
            text=body.strip(),
        ))
    return chunks


# CONCEPT (STOPWORDS): very common words ("what", "can", "i", "my", "the") that say
# nothing about the TOPIC. We drop them before searching. Why it mattered here: the
# FAQ headings are questions ("Can I see my dependents' claims?"), so "can I see a
# therapist?" matched that FAQ on "can", "i", "see" and ranked it first. After
# dropping stopwords, that question is just ['therapist'].
#
# MEASURED on the 35-question eval set (scripts/eval_policy_search.py):
#                                          recall@1  recall@3  MRR
#   before (step 2a baseline)                0.51      0.57    0.54
#   sklearn's stopword list                  0.54      0.66    0.59
#   sklearn's list, but keep "find", "out"   0.54      0.69    0.61   <- used
#   Members' own words, recall@3: 0.25 -> 0.45. Same-words questions stay at 1.00.
#
# SDET: we looked at what got WORSE, not just the total. Two questions regressed:
#   - "I just had a baby, how do I put her on my insurance?" was right BY LUCK: it
#     matched "how do i ... my" in the FAQ heading "How do I add a dependent to my
#     plan". Its real words, "baby" and "insurance", aren't in the documents (they
#     say "birth" and "newborns"). An honest miss now; embeddings should fix it.
#   - "how do I find a doctor near me?": sklearn's list drops "find", but here
#     "Find a Provider" is the name of a feature. So we KEEP "find", and "out"
#     (out-of-network vs in-network). A generic list needs a review for YOUR domain.
# We stop there: adding exceptions one by one until the score goes up would be
# tuning to these 35 questions (the golden rule from the M6 challenge set).
#
# Two things that DON'T change:
#   1. The FULL text is kept. Each chunk exists in two forms:
#        chunk.text (kept exactly as written; in step 5, this is what the LLM reads):
#          "...in vitro fertilization (IVF) and egg freezing, is not covered under this plan."
#        the words BM25 searches with (only used to FIND the chunk):
#          [..., 'vitro', 'fertilization', 'ivf', 'egg', 'freezing', 'covered', 'plan']
#      "not" is gone from the search words, but chunk.text still says "is not covered".
#      Losing "not" costs nothing in search: keyword search can't understand it anyway.
#      "Is IVF covered?" and "Is IVF not covered?" both become ['ivf', 'covered'], and
#      both SHOULD find the same section, since it answers both questions.
#   2. Chunks and questions go through the SAME tokenize(), so both sides agree on
#      what a word is. If they didn't, nothing would match. Example on Ben's documents:
#        tokenize("Is IVF covered?")  -> ['ivf', 'covered']        best score 3.57 (the IVF section)
#        "Is IVF covered?".split()    -> ['Is', 'IVF', 'covered?'] best score 0.0 (nothing)
#      The index holds 'ivf', so 'IVF' (capital letters) and 'covered?' (with a "?")
#      never match. Same idea as _normalize() for the emergency classifier in M6:
#      prepare data the same way when building and when using.
#
# KNOWN ISSUE (found in step 3, to fix in step 5 with "nothing found" handling):
# "what's" becomes ['what', 's'], and the stray 's' matches "plan's", "provider's"...
# So BM25 returns 3 results for "what's the weather in Paris?". Dropping one-letter
# words would fix it (but keep digits, for "Tier 1").
STOPWORDS = ENGLISH_STOP_WORDS - {"find", "out"}


def tokenize(text: str) -> list[str]:
    """'Is IVF covered?' -> ['ivf', 'covered']: lowercase words and numbers, no stopwords."""
    return [word for word in re.findall(r"[a-z0-9]+", text.lower()) if word not in STOPWORDS]


def documents_for_member(member_id: str) -> tuple[str, ...]:
    """The documents THIS member may search: their own plans + the shared ones.

    SECURITY (same idea as the IDOR-safe routes in app/main.py): this is the ONLY
    place that decides which documents a search covers, and it reads the member's
    record. The member_id comes from the login token, never from the message or the
    LLM. So a SILVER-HMO member can't get a GOLD-PPO answer ("yes, IVF is covered"
    to a member whose plan excludes it), and Ben, who has no vision plan, can't get
    vision answers.
    """
    member = data.MEMBERS.get(member_id)
    if member is None:
        raise ValueError(f"Unknown member {member_id!r}")
    plans = (member["plan_id"], member.get("dental_plan_id"), member.get("vision_plan_id"))
    # PYTHON: a generator inside tuple(...) keeps only the plans that aren't None.
    return tuple(p for p in plans if p) + SHARED_DOCUMENTS


# =============================================================================
# Keyword search with BM25
# =============================================================================
# CONCEPT (BM25): the standard KEYWORD search algorithm, used by Elasticsearch and
# OpenSearch by default. You already know its parent, TF-IDF (M6): a chunk scores
# high when it contains the query's words (TF), especially RARE words (IDF):
# "ivf" appears in 1 of Asha's 46 chunks, "covered" in 24, so "ivf" counts far more.
#
# BM25 changes HOW MUCH a matching word counts, in two ways. The numbers below are
# from Asha's 46 real chunks, with the default settings. Lengths are counted after
# stopwords are removed (average 27 words).
#
#   1. SATURATION: saying a word again adds less and less.
#      "tier" appears 6 times in "Prescription drugs" (Tier 1, Tier 2, ...).
#        word said:   1x    2x    3x    6x    10x   100x
#        TF-IDF:      1     2     3     6     10    100    <- keeps growing
#        BM25:        1.0   1.43  1.67  2.0   2.17  2.46   <- levels off, never above 2.5
#      Why: a section that says "tier" 6 times isn't 6x more about drug tiers than
#      one that says it once. And a chunk shouldn't win just by repeating a word.
#
#   2. LENGTH: a match in a SHORT chunk counts more than the same match in a long one.
#        the word said once, in a:   13-word chunk: 1.31   27 words: 1.0   54 words: 0.69
#      Why: a short section that mentions a word is probably ABOUT it; a long one may
#      only mention it in passing.
#      Real example, query "counseling" (the word appears ONCE in each section):
#        3.05  PROGRAMS#employee-assistance-program   (24 words)
#        2.26  GOLD-PPO#behavioral-health-services    (44 words)
#      Same word, same count, same rarity: only the length differs, so the shorter wins.
#
#   FOR INTERVIEWS: BM25 has two knobs. k1 (default 1.5) controls saturation: how
#   fast repeats stop counting. b (default 0.75) controls length: 0 = ignore length,
#   1 = full adjustment.
#
#   MEASURED against plain TF-IDF (sklearn TfidfVectorizer + cosine similarity),
#   with the same chunks, the same words and the same 35 questions:
#                                  recall@1  recall@3  MRR
#     TF-IDF, stopwords removed      0.54      0.69    0.60
#     BM25,   stopwords removed      0.54      0.69    0.61   <- a tie
#     (before stopword removal, TF-IDF was AHEAD: recall@3 0.63 vs 0.57)
#   Why no gain HERE: BM25's two fixes matter for LONG documents of very different
#   lengths, where words repeat. Our chunks are single sections (13-54 words) and
#   words rarely repeat ("tier" 6 times is the exception). sklearn's TF-IDF also
#   already adjusts for length: cosine similarity divides by the vector's length.
#   And both are keyword methods, so both miss "therapist" vs "psychotherapy".
#   We keep BM25 because it's the standard for keyword search (Elasticsearch,
#   OpenSearch) and for hybrid search in step 4, and it holds up on long, uneven
#   documents. But we don't claim it improved OUR numbers.
#
# STRENGTH: exact terms. "IVF", "tier" and "CPAP" each appear in just one section,
# so a query with them goes straight there.
# WEAKNESS: only the EXACT word matches. "therapist" finds nothing (the plan says
# "psychotherapy"), and even "wheelchair" finds nothing (the plan says "wheelchairs").
# Embeddings (step 3) match by MEANING, which fixes the first; stemming
# (wheelchairs -> wheelchair) fixes the second.
#
# CONCEPT (search INDEX): like the index at the back of a book. You build it ONCE,
# then every search just looks things up. _index() builds one for a set of
# documents. For Ben, step by step:
#   1. doc_ids = ("SILVER-HMO", "DENTAL-PPO", "FAQ", "PROGRAMS")
#   2. load_chunks() on each file: 15 + 8 + 11 + 6 = 40 chunks, in one list
#   3. each chunk becomes a list of words:
#        "About this plan. SILVER-HMO is a ..." -> ['plan', 'silver', 'hmo', 'health', ...]
#        (stopwords such as "about", "this", "is", "a" are dropped)
#   4. BM25Okapi(those 40 word lists) counts everything a search will need:
#        - each chunk's length (37, 38, 34, ... words) and the average (27.1)
#        - how often each word appears in each chunk (chunk 0: 'plan': 3, 'hmo': 2, ...)
#        - how rare each word is: idf of 'ivf' = 3.27 (in 1 chunk), 'covered' = 0.0 (everywhere)
#
# WHY _Index KEEPS chunks AND bm25 TOGETHER: BM25 only knows word lists. A search
# gives back 40 plain numbers, in the same order as the 40 chunks. For "Is IVF
# covered?" the highest is number 9, and chunks[9] says WHICH section that is
# (SILVER-HMO#fertility-...). Without the chunks list, a score would point at nothing.
#
# PYTHON: the leading underscore in _Index and _index means "internal to this
# file": other code should call search_policy(), not these.
@dataclass(frozen=True)
class _Index:
    chunks: list[PolicyChunk]
    bm25: BM25Okapi


# CONCEPT (cache): @lru_cache remembers the result for each doc_ids it has seen.
# Ben's first search builds his index (about 0.6 ms); later searches reuse it
# (0.0004 ms). Asha has different documents, so she gets her own: 2 indexes in total.
# PYTHON: lru_cache needs hashable arguments, which is why doc_ids is a TUPLE
# (immutable), not a list.
# (A real search engine keeps ONE big index and filters by document at query time;
# with a handful of documents, one index per set is simpler.)
@lru_cache(maxsize=None)
def _index(doc_ids: tuple[str, ...]) -> _Index:
    chunks = []
    for doc_id in doc_ids:
        path = POLICY_DIR / f"{doc_id}.md"
        if not path.exists():
            raise ValueError(f"No policy document {doc_id!r}")
        chunks.extend(load_chunks(path))
    # CONCEPT (contextual header): we index "heading + paragraph", not just the
    # paragraph. The heading is often the best summary of the section, and its key
    # word may not appear in the paragraph at all. Real examples:
    #   "## Exclusions": the paragraph never says "exclusions". Without headings, a
    #     search for "exclusions" finds nothing; with them, it finds the Exclusions sections.
    #   "## Rewards program": without headings, "rewards program" found the tobacco
    #     cessation PROGRAM instead.
    # MEASURED on the 35-question eval set (scripts/eval_policy_search.py):
    #                                    recall@1  recall@3  MRR
    #   before removing stopwords:
    #     with headings                    0.51      0.57    0.54
    #     without headings                 0.46      0.66    0.54   <- headings HURT recall@3
    #   after removing stopwords (now):
    #     with headings                    0.54      0.69    0.61   <- used
    #     without headings                 0.54      0.66    0.60
    # Before, the FAQ's question-style headings ("Can I see my dependents' claims?")
    # added common words ("can", "i", "see", "my") that pulled FAQ sections into the
    # top 3 of unrelated questions. With stopwords gone, headings help a little (one
    # question, so within noise, but no longer harmful), so we keep them.
    # LESSONS: on 13 hand-picked questions, headings first looked like a clear win
    # (7 -> 8 right); small samples mislead, which is why we built the eval set. And
    # one change can flip the effect of another, so re-measure earlier choices too.
    #
    # PYTHON, one chunk at a time:
    #   f"{c.section}. {c.text}" -> "About this plan. GOLD-PPO is a preferred ..."
    #   tokenize(...)            -> ['plan', 'gold', 'ppo', 'preferred', ...]
    #   [... for c in chunks]    -> a list of word lists, one per chunk
    # BM25Okapi(tokenized) counts lengths, word counts and rarity (see above), and
    # _Index(...) packs the chunks and those counts together.
    tokenized = [tokenize(f"{c.section}. {c.text}") for c in chunks]
    return _Index(chunks=chunks, bm25=BM25Okapi(tokenized))


def search_policy(member_id: str, query: str, k: int = 3) -> list[SearchHit]:
    """The k most relevant sections from this member's documents, best first."""
    index = _index(documents_for_member(member_id))

    # One score per chunk, in the same order as index.chunks.
    scores = index.bm25.get_scores(tokenize(query))
    # PYTHON: zip pairs each chunk with its score; sorted(..., key=score, reverse=True)
    # puts the best first.
    ranked = sorted(zip(index.chunks, scores), key=lambda pair: pair[1], reverse=True)
    # score > 0 means at least one query word appears in the chunk. A question with
    # NO matching words returns [] (nothing found), which step 5 turns into
    # "I couldn't find that in your plan documents" instead of a guess.
    return [SearchHit(chunk, float(score)) for chunk, score in ranked[:k] if score > 0]


# =============================================================================
# Semantic search with embeddings (M8 step 3)
# =============================================================================
# CONCEPT (SEMANTIC SEARCH): instead of matching WORDS, compare MEANINGS.
#   1. Once per set of documents: turn every chunk into a vector (app/embeddings.py).
#   2. Per question: turn the question into a vector the same way.
#   3. Score = cosine similarity between the question and each chunk; best first.
#
# CONCEPT (BI-ENCODER vs CROSS-ENCODER), with real runs on Asha's 46 sections:
#   BI-ENCODER (what we use): the model reads each section ALONE, once, and turns it
#     into a vector that is stored in advance. A question is also read alone: 1 model
#     run, then 46 cheap dot products. About 4 ms per question.
#     Like a library catalogue: every book's card is written once, in advance, and
#     you compare your question with the cards.
#   CROSS-ENCODER (a "reranker"): the model reads the question and ONE section
#     TOGETHER and gives one relevance score. Seeing both at once, it can judge how
#     they relate, but it needs 1 model run PER SECTION, PER QUESTION, and nothing can
#     be prepared in advance (it doesn't know the question yet).
#     46 sections: 138 ms. 1 million sections: about 50 minutes per question.
#     Like a librarian who reads your question next to every book.
#   In practice you use BOTH: the bi-encoder shortlists (say the top 10), and the
#   reranker re-orders only those (29 ms here). That's step 6 (optional).
#   "More accurate" must be MEASURED, not assumed. A small reranker
#   (ms-marco-MiniLM-L-6-v2, trained on web searches) fixed "I feel really down and
#   want to talk to someone" (employee assistance program, 1st) but made "my tooth
#   needs to be pulled, how much will I pay?" worse (orthodontics, 1st).
#
# Unlike BM25, the embedding model gets the FULL text, stopwords included: it was
# trained on whole sentences, and words like "not" carry meaning for it.
# (tokenize() and STOPWORDS above are for BM25 only.)
#
# NO VECTOR DATABASE NEEDED (yet): with 61 chunks, one matrix multiplication scores
# every chunk exactly, in well under a millisecond. Vector databases (pgvector,
# Qdrant, FAISS...) matter with millions of chunks, where they use APPROXIMATE
# nearest-neighbour search to stay fast.
#
# MEASURED on the 35-question eval set (scripts/eval_policy_search.py):
#                            recall@1  recall@3  MRR    recall@3, members' own words
#   BM25 (keywords)            0.54      0.69    0.61     0.45
#   Embeddings (meaning)       0.86      0.94    0.89     0.90
# 15 questions improved: therapist, psychiatrist, wheelchair, glasses, tummy tuck,
# gastric bypass, baby, diabetic, twisted ankle... Misses (not in top 3): 11 -> 2.
# ONE REGRESSION: "my tooth needs to be pulled, how much will I pay?"
#   BM25 ranked "Basic services" 1st thanks to the exact word "tooth" ("simple tooth
#   extractions"). The embedding model focuses on the MEANING of "how much will I
#   pay" and ranks "Annual maximum" 1st ("the plan pays up to $1,500"); "Basic
#   services" comes 5th. Keywords and meaning catch DIFFERENT things, which is the
#   case for combining them: hybrid search (step 4).
# CAVEATS: 0.94 = 33 of 35 questions, on a development set I wrote, over short,
# clean synthetic documents. Real documents and real members will score lower.
#
# KNOWN LIMIT, important for step 5: embeddings ALWAYS return k results. BM25 returns
# [] for "xyz qqq" (no shared words); embeddings return 3 sections scoring 0.49, about
# as high as a real but weak match. Deciding "nothing relevant was found" needs a
# separate check, which step 5 adds.
#
# Measured on this laptop: loading the model and embedding all chunks for both
# members takes about 0.7 s (once per process); each search after that, about 2 ms.
@lru_cache(maxsize=None)
def _vectors(doc_ids: tuple[str, ...]) -> np.ndarray:
    """One vector per chunk, in the SAME order as _index(doc_ids).chunks."""
    chunks = _index(doc_ids).chunks
    # Same contextual header as BM25: heading + paragraph.
    return embed_passages([f"{c.section}. {c.text}" for c in chunks])


def semantic_search(member_id: str, query: str, k: int = 3) -> list[SearchHit]:
    """The k sections whose MEANING is closest to the question, best first."""
    # SECURITY: same documents_for_member() as BM25, so the same plan isolation.
    doc_ids = documents_for_member(member_id)
    chunks = _index(doc_ids).chunks
    # NUMPY: @ = matrix multiplication. (46 x 384 table for Asha, one row per section)
    # @ (384 numbers for the question) -> 46 scores: each row's dot product with the
    # question (multiply matching numbers, add them up). All vectors have length 1,
    # so each score is the cosine similarity. (Ben has 40 sections, so 40 scores.)
    scores = _vectors(doc_ids) @ embed_query(query)
    ranked = sorted(zip(chunks, scores), key=lambda pair: pair[1], reverse=True)
    return [SearchHit(chunk, float(score)) for chunk, score in ranked[:k]]
