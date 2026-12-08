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
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from app import clock, data, eligibility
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
    # Higher = more relevant. A BM25 score, a cosine similarity or a fused score,
    # depending on the search. Only meaningful within one search.
    score: float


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
STOPWORDS = ENGLISH_STOP_WORDS - {"find", "out"}

# CONTRACTIONS (M8 step 5a): the bug found in step 3. [a-z0-9]+ treats the apostrophe
# as a gap between words, so the letters after it became words of their own:
#   "what's the weather in Paris?"  -> ['s', 'weather', 'paris']
#   "I'm diabetic, ..."             -> ['m', 'diabetic', 'help']
#   "I don't have my card"          -> ['don', 't', 'card']
# The documents have the same leftover 's' 10 times ("plan's" x7, "subscriber's",
# "provider's", "phone's"), so a stray 's' in a question MATCHED them: BM25 returned
# 3 sections for the weather in Paris, a question our documents can't answer. That
# matters for step 5b, where "nothing matched" should mean "nothing relevant".
#
# THE OBVIOUS FIX WAS WRONG for our data: "drop one-letter words" (keeping digits for
# "Tier 1"). Listing every short word in the documents first showed the other one:
# 'x', from "X-rays" (DENTAL-PPO). Dropping it, "I'll need an x-ray" -> ['ray'], which
# no longer matches anything. (Same lesson as keeping "find" and "out" above: check a
# generic rule against YOUR documents.) So we remove only the actual cause, the
# contraction endings, and every other word stays.
#
# REGEX, piece by piece:   ['’]  (s|m|t|d|ll|ve|re)  \b
#   ['’]                  a straight OR a curly apostrophe. Phones often type the curly
#                         one: "what’s" must behave like "what's".
#   (s|m|t|d|ll|ve|re)    then one of the endings: 's, 'm, 't, 'd, 'll, 've, 're
#   \b                    and the word ENDS there (a "word boundary"). This is what keeps
#                         quote marks safe: in "my 'specialist' visit", the apostrophe IS
#                         followed by "s", but "pecialist" carries on, so there's no word
#                         end after the "s" and nothing is removed.
# Results:
#   "what's the weather in Paris?"         -> ['weather', 'paris']    (BM25: nothing found)
#   "I don't have my card"                 -> ['don', 'card']         ('don' is harmless:
#                                                                      no document has it)
#   "I'll need an x-ray"                   -> ['need', 'x', 'ray']    ('x' kept)
#   "the subscriber's dependents' claims"  -> ['subscriber', 'dependents', 'claims']
#
# MEASURED on the 35-question eval set: no change at all. BM25 0.54 / 0.69 / 0.61 and
# hybrid 0.86 / 0.97 / 0.90, the same as before, and no question changed rank. This is
# a CORRECTNESS fix (no false matches on a stray letter), not a recall gain, and we
# say so rather than look for a number that went up.
CONTRACTION_ENDING = re.compile(r"['’](s|m|t|d|ll|ve|re)\b")


def tokenize(text: str) -> list[str]:
    """'Is IVF covered?' -> ['ivf', 'covered']: lowercase words and numbers, no stopwords."""
    # PYTHON: .sub("", text) deletes every match. "what's up" -> "what up".
    # Lowercase FIRST, so "WHAT'S" loses its ending too (the pattern looks for lowercase s).
    text = CONTRACTION_ENDING.sub("", text.lower())
    return [word for word in re.findall(r"[a-z0-9]+", text) if word not in STOPWORDS]


def documents_for_member(member_id: str, on: date | None = None) -> tuple[str, ...]:
    """The documents THIS member may search: their plans active ON THAT DATE + the shared ones.

    SECURITY (same idea as the IDOR-safe routes in app/main.py): this is the ONLY
    place that decides which documents a search covers, and it reads the member's
    record. The member_id comes from the login token, never from the message or the
    LLM. So a SILVER-HMO member can't get a GOLD-PPO answer ("yes, IVF is covered"
    to a member whose plan excludes it), and Ben, who has no vision plan, can't get
    vision answers.
    M12 step 4: plans ACTIVE on the date (default: today). Ben searches SILVER-HMO
    until 2026-12-31 and GOLD-PPO from 2027-01-01; Ravi stopped searching VISION-PLUS
    when that coverage ended on 2026-08-31.
    """
    member = data.MEMBERS.get(member_id)
    if member is None:
        raise ValueError(f"Unknown member {member_id!r}")
    plans = eligibility.active_plans(member, on or clock.today())  # None = not covered
    # PYTHON: a generator inside tuple(...) keeps only the plans that aren't None.
    return tuple(p for p in plans.values() if p) + SHARED_DOCUMENTS


@lru_cache(maxsize=None)
def document_title(doc_id: str) -> str:
    """'VISION-PLUS' -> 'VISION-PLUS Vision Benefits Summary': the document's '# ' heading.

    M8 step 5e: the search tool lists these titles as "searched_documents", so the
    model knows WHICH kinds of plan were searched (see app/tools.py).
    SECURITY: doc_id always comes from documents_for_member() (our member record),
    never from the member or the LLM, so it can't steer this file read somewhere
    else ("../../.env").
    """
    first_line = (POLICY_DIR / f"{doc_id}.md").read_text().split("\n", 1)[0]
    # PYTHON: removeprefix / removesuffix (Python 3.9+) cut that text only if it's there.
    return first_line.removeprefix("# ").removesuffix(" (synthetic, for demo only)")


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
# separate check: hybrid_search does it (step 5b, MIN_SIMILARITY). semantic_search
# stays as it is, as the measuring baseline.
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


# =============================================================================
# Hybrid search: BM25 + embeddings together (M8 step 4)
# =============================================================================
# CONCEPT (HYBRID SEARCH): run BOTH searches and combine their scores, because they
# fail on DIFFERENT questions (measured in step 3):
#   - Embeddings miss EXACT words. "my tooth needs to be pulled, how much will I pay?":
#     BM25 ranks "Basic services" 1st ("simple tooth extractions"), embeddings 5th.
#   - BM25 misses OTHER words for the same thing. "Can I see a therapist?": BM25 finds
#     nothing (the plan says "psychotherapy"), embeddings find it.
# Combining the two result lists is called FUSION. The catch: the two scores are on
# different SCALES. For the tooth question, BM25 scores run from 0 to 4.19, cosine
# similarities from 0.417 to 0.748. Add them as they are, and BM25 decides everything.
#
# There are two standard ways to combine them. We measured both.
#
# 1. RECIPROCAL RANK FUSION (RRF): ignore the scores and use only the RANKS. Each
#    search gives every section it ranked 1 / (60 + rank), and we add them up:
#      rank 1: 1/61 = 0.0164    rank 2: 0.0161    rank 3: 0.0159    rank 10: 0.0143
#    (60 is the usual constant, from the paper that introduced RRF.)
#    Why people like it: no scale problem and nothing to tune. It's the built-in
#    hybrid option in Elasticsearch, OpenSearch and several vector databases.
#    BM25 only ranks the sections that share a word with the question (score > 0);
#    embeddings rank every section.
#
# 2. WEIGHTED SCORE FUSION: keep the scores, but first convert both to the same
#    0-to-1 scale, then mix them 80% embeddings / 20% BM25. Step by step, on the tooth
#    question (Asha, 46 sections; 4 of them shown):
#
#    THE PROBLEM: the raw scores live on different scales.
#      BM25 scores run from 0 to 4.19 (big gaps). Embeddings run from 0.417 to 0.748
#      (everything squeezed into a narrow band).
#                                          BM25    embeddings   raw sum
#        DENTAL-PPO#basic-services (right) 4.19    0.696        4.89
#        DENTAL-PPO#annual-maximum-...     0.00    0.748        0.75
#        DENTAL-PPO#major-services         0.00    0.724        0.72
#        FAQ#what-is-a-tpa                 2.10    0.417        2.52
#      If you just add them, BM25's gaps (0 vs 4.19) swamp the embeddings' gaps (0.748
#      vs 0.696 is only 0.05). Checked: the raw sum's top 3 is EXACTLY BM25's top 3,
#      so the embeddings might as well not be there.
#
#    STEP 1, MIN-MAX SCALING: for each list separately, ask "where does this section
#      sit between the WORST and the BEST score for this question?"
#        new score = (score - lowest) / (highest - lowest)
#      Best section -> 1, worst -> 0, halfway -> 0.5. Like turning marks from two exams
#      with different maximums into "how far from the bottom to the top of the class".
#        BM25:       lowest 0, highest 4.19
#          basic services   (4.19 - 0) / (4.19 - 0) = 1.00   (the best)
#          what is a TPA    (2.10 - 0) / (4.19 - 0) = 0.50   (halfway)
#          annual maximum   (0    - 0) / (4.19 - 0) = 0.00   (the worst: no shared word)
#        Embeddings: lowest 0.417, highest 0.748
#          annual maximum   (0.748 - 0.417) / (0.748 - 0.417) = 1.00   (the best)
#          major services   (0.724 - 0.417) / 0.331           = 0.93
#          basic services   (0.696 - 0.417) / 0.331           = 0.84
#          what is a TPA    (0.417 - 0.417) / 0.331           = 0.00   (the worst)
#      Now a 0.05 gap in embeddings and a big gap in BM25 are on the same 0-to-1 ruler.
#      "For this question" matters: the lowest and highest are different for every
#      question, so they're recomputed every time (in _min_max below).
#
#    STEP 2, WEIGHTED AVERAGE:   fused = alpha x embeddings + (1 - alpha) x BM25
#      alpha = 0.8: embeddings get 80% of the say, BM25 20%.
#                                          BM25 0-1   emb 0-1   0.8 x emb + 0.2 x BM25   rank
#        DENTAL-PPO#basic-services (right) 1.00       0.84      0.67 + 0.20 = 0.87         1
#        DENTAL-PPO#annual-maximum-...     0.00       1.00      0.80 + 0.00 = 0.80         2
#        DENTAL-PPO#major-services         0.00       0.93      0.74 + 0.00 = 0.74         3
#        FAQ#what-is-a-tpa                 0.50       0.00      0.00 + 0.10 = 0.10        42
#      Basic services is only 5th for embeddings, but close (0.84 vs 1.00), so BM25's
#      20% lifts it to 1st. The TPA FAQ shares a word with the question ("employers
#      that pay") but is about something else, so it stays near the bottom. The top 3
#      are all dental sections, unlike with the raw sum.
#
# MEASURED on the 35-question eval set (scripts/eval_policy_search.py):
#                                 recall@1  recall@3   MRR   recall@3 own words  misses
#   BM25 alone                      0.54      0.69    0.61        0.45            11
#   Embeddings alone                0.86      0.94    0.89        0.90             2
#   Hybrid, RRF                     0.77      0.91    0.83        0.85             3
#   Hybrid, score fusion (0.8)      0.86      0.97    0.90        0.95             1   <- used
# RRF, the "standard" answer, made things WORSE than embeddings alone.
# (Numbers after the step 5a tokenizer fix. In step 4, RRF measured 0.80 / 0.91 / 0.85;
# the next paragraph explains why it moved. The other rows didn't change.)
#
# RRF TIES, and an honest correction: in step 4, RRF's 0.80 recall@1 included 2 LUCKY
# wins. Swapped ranks give exactly the same score: BM25 1st + embeddings 3rd =
# 1/61 + 1/63, and BM25 3rd + embeddings 1st = 1/63 + 1/61. Real case: "can I do a
# video call with a doctor?"
#   GOLD-PPO#telehealth (right)   BM25 3rd, embeddings 1st   0.032266
#   VISION-PLUS#eye-exams         BM25 1st, embeddings 3rd   0.032266   <- a tie
# sorted() keeps the original order for ties, which is file order, and GOLD-PPO happens
# to come before VISION-PLUS. A first prototype that broke ties differently
# (np.argsort) scored 0.74.
# The other lucky win was "do I need my doctor's permission to see a psychiatrist?"
# It was a tie only because the stray 's' of "doctor's" (the step 5a bug) lifted the
# right section from 7th to 4th in BM25. Once 5a removed the 's', the tie was gone and
# RRF ranked the right section 3rd: recall@1 0.80 -> 0.77.
# A metric that moves with tie-breaking, or with one stray letter, is measuring luck:
# one more reason not to trust RRF here.
#
# WHY RRF LOST HERE, on a real question: "how often can I get new glasses?"
# Its BM25 words are ['new', 'glasses'], and the document says "eyeglasses", so BM25
# can't match "glasses" (exact words only).
#                                     BM25           embeddings     RRF     score fusion
#   VISION-PLUS#eyeglasses (right)    no match       1st (0.769)    0.0164  0.80   <- 1st
#   FAQ#how-do-i-request-a-new-id-card  1st ("new")  4th (0.639)    0.0320  0.73
# RRF puts the ID card 1st, and the eyeglasses section falls out of the top 3. Two reasons:
#   - In RRF, a section ranked by BOTH searches beats one ranked by only ONE, almost
#     whatever the ranks. One search alone gives at most 1/61 = 0.0164. Two searches
#     give at least 2/(60+46) = 0.0189, even for a section ranked LAST in both
#     (Asha has 46 sections). So any section BM25 matched, even on one common word
#     like "new", beats embeddings' 1st choice when BM25 didn't match that choice.
#   - Ranks throw away HOW SURE a search was. Embeddings scored the two sections
#     0.769 and 0.639, a big gap. As ranks (1st and 4th), that's 0.0164 vs 0.0156.
# RRF counts both searches as equally good voters. Ours aren't: on members' own words,
# BM25 has the right section in its top 3 for 45% of questions, embeddings for 90%.
# (Giving BM25's vote a quarter of the weight helped, 0.80 / 0.97 / 0.87, but still
# lost to score fusion on recall@1.)
#
# WHY SCORE FUSION WORKS HERE: embeddings lead (80% of the score), and BM25 breaks
# close calls (20%). In the tooth question (worked out step by step above), the
# embeddings gap was small (0.84 vs 1.00), so BM25 decided: 0.87 vs 0.80. In the
# glasses question, the embeddings gap was big, so BM25's 20% couldn't overturn it
# (0.80 vs 0.73), and the right section stays 1st.
#
# SDET: compared with embeddings alone, exactly 2 questions changed rank:
#   better: the tooth question, 5th -> 1st.
#   worse:  "I'm diabetic, is there anything that can help me?" (Ben), 1st -> 2nd.
#     BM25 can't match "diabetic" with "diabetes" (no stemming, like wheelchair(s)),
#     but it matches "help" in Health coaching ("Coaches help with goals such as...
#     diabetes"). Still in the top 3, so the LLM will still see it in step 5.
# And "I feel really down and want to talk to someone" is still missed (4th -> 5th).
#
# CHOOSING alpha WITHOUT FOOLING OURSELVES: alpha was picked on the same 35 questions
# it's measured on, which is TUNING ON THE DEVELOPMENT SET. So we looked at every value:
#   alpha                    0.5   0.6   0.7   0.75  0.8   0.85  0.9   0.95  1.0 (= embeddings)
#   recall@1 (step 4)        0.74  0.77  0.83  0.86  0.86  0.89  0.86  0.86  0.86
#   recall@1 (after 5a)      0.77  0.77  0.80  0.83  0.86  0.89  0.86  0.86  0.86
#   recall@3 (both)          0.89  0.91  0.97  0.97  0.97  0.97  0.97  0.97  0.94
# In step 4, EVERY value from 0.75 to 0.95 was at least as good as embeddings alone on
# all three metrics: a PLATEAU. We took a value inside it, 0.8, not the peak, 0.85: the
# peak is one extra question (3 points), which our caveats call noise.
# THEN THE PLATEAU MOVED: after the step 5a tokenizer fix, 0.75 dropped to 0.83 (the
# psychiatrist question again, 1st -> 2nd), so the plateau is now 0.8 to 0.95 and 0.8
# sits at its lower edge. We keep 0.8 anyway:
#   - 0.9 has the same totals; it only swaps two questions (tooth 1st -> 2nd, diabetic
#     2nd -> 1st). Moving alpha after every small change would be re-tuning on the
#     same 35 questions.
#   - The real lesson: one removed letter moved the edge by 0.05. 35 questions can't
#     pin alpha down closer than about +/- 0.1. The held-out questions in M10 decide.
#
# HONEST VERDICT: one more question in the top 3 (0.94 -> 0.97), same recall@1. That's
# within the noise of 35 questions. We still use hybrid because (1) no alpha on the
# plateau does worse than embeddings, (2) it fixes the kind of miss we saw BEFORE
# measuring (an exact word, "tooth"), and our set has few exact-term questions while
# real ones are common (drug names, "Tier 3", "CPAP"), and (3) keyword + vector is
# how production RAG systems search. Whether it really helps is a job for held-out
# questions in M10, including exact-term ones written before seeing any results.
#
# WEAKNESSES to remember:
#   - Min-max gives BM25's best section 1.0 even when it matched only one common
#     word ("new"). The 0.8 weight is what keeps that from taking over.
#   - (Fixed in step 5a: stray 's' / 'm' tokens from "what's" / "I'm" used to feed
#     BM25's 20%. See CONTRACTION_ENDING.)
#   - On its own, fusion ALWAYS returns k sections, even for "xyz qqq". Step 5b adds
#     the "nothing relevant found" check (see MIN_SIMILARITY below).
#
# FOR INTERVIEWS: "Hybrid search = keyword search + vector search, merged by a fusion
# step. RRF is the safe default when you can't measure: no scales, nothing to tune.
# With an eval set, I found RRF made our results worse (recall@3 0.94 -> 0.91)
# because our keyword search was much weaker, so I used weighted score fusion and
# let embeddings lead (0.97). I chose the weight from a plateau, not the peak, and
# reported the gain as within noise."

# TYPING: a fusion rule takes the two score arrays (one score per section, in the
# same order as the chunks) and returns one fused score per section.
Fusion = Callable[[np.ndarray, np.ndarray], np.ndarray]

HYBRID_ALPHA = 0.8  # weight of embeddings in weighted_score_fusion (see the table above)
RRF_CONSTANT = 60   # the "60" in 1 / (60 + rank)


def reciprocal_rank_fusion(bm25: np.ndarray, embeddings: np.ndarray) -> np.ndarray:
    """Measured, not used: each search gives each section it ranked 1 / (60 + rank)."""
    fused = np.zeros(len(bm25))
    # NUMPY: np.argsort(-scores) = the positions, from highest score to lowest.
    #   scores [0.2, 0.9, 0.5] -> argsort(-scores) = [1, 2, 0]   (the minus sign: highest first)
    bm25_order = [i for i in np.argsort(-bm25) if bm25[i] > 0]  # only sections sharing a word
    embedding_order = np.argsort(-embeddings)                    # every section
    for order in (bm25_order, embedding_order):
        for rank, i in enumerate(order, start=1):
            fused[i] += 1 / (RRF_CONSTANT + rank)
    return fused


def _min_max(scores: np.ndarray) -> np.ndarray:
    """Rescale to 0..1 for THIS question: best section -> 1, worst -> 0.

    Tooth question, embeddings: lowest 0.417, highest 0.748, so Basic services'
    0.696 becomes (0.696 - 0.417) / (0.748 - 0.417) = 0.84.
    """
    lowest, highest = scores.min(), scores.max()
    if highest == lowest:
        # All scores equal: BM25 for "Can I see a therapist?" is all zeros. Every
        # section gets 0 (no division by zero), so embeddings alone decide.
        return np.zeros(len(scores))
    return (scores - lowest) / (highest - lowest)


def weighted_score_fusion(bm25: np.ndarray, embeddings: np.ndarray,
                          alpha: float = HYBRID_ALPHA) -> np.ndarray:
    """alpha x embeddings + (1 - alpha) x BM25, both rescaled to 0..1 first."""
    return alpha * _min_max(embeddings) + (1 - alpha) * _min_max(bm25)


# =============================================================================
# Abstention: saying "nothing relevant found" (M8 step 5b)
# =============================================================================
# CONCEPT (ABSTENTION): a search that ALWAYS returns 3 sections hands the LLM 3
# sections even for "What's the weather in Paris tomorrow?" (it got Urgent care), and
# an LLM that is given text tends to use it. In a health plan assistant, a confident
# answer from the wrong section ("yes, that's covered") is worse than "I couldn't find
# that in your plan documents; please call member services." Returning [] when nothing
# is relevant lets step 5c say exactly that.
#
# THE DATA: data/policy_unanswerable.csv, 16 questions our documents CAN'T answer,
# labeled by reading the documents (grep), BEFORE running any search on them:
#   off_topic          6  "What's the weather in Paris tomorrow?", "How do I bake sourdough bread?"
#   not_in_documents   7  health plan questions no document answers: "Is acupuncture covered?"
#   not_in_your_plan   3  Ben (no vision plan): "How often can I get new glasses?"
# Checking first mattered: "hearing aids", "ambulance" and "travel abroad" looked
# unanswerable but ARE in the documents (GOLD-PPO covers hearing aids up to $1,500
# every three years), so they were left out.
#
# WHICH SCORE CAN TELL? Measured on these 16 + the 35 answerable questions:
#                          top embedding similarity   top fused score   top BM25 score
#   answerable (35)        0.555 to 0.949             0.80 to 1.00      0 to 11.95
#   off_topic (6)          0.389 to 0.452             0.80 always       0 always
#   not_in_documents (7)   0.552 to 0.686             0.80 to 1.00      0.79 to 6.19
#   not_in_your_plan (3)   0.639 to 0.672             0.80 to 1.00      0 to 3.31
#   - The FUSED score can't: min-max (see _min_max) always gives the best section 1.0
#     on the embeddings side, so the top fused score is 0.80 or more for EVERY question,
#     the weather included. Min-max keeps the ORDER and throws away the LEVEL:
#       ORDER = which section beats which, within one question.
#       LEVEL = how high the best score is in itself, i.e. how good the best match is.
#     Asha, best section:              raw similarity   after min-max   top fused score
#       weather in Paris (off-topic)   0.407 (weak)     1.00            0.80
#       "Is IVF covered?" (real)       0.827 (strong)   1.00            1.00
#     Each question is scaled by its OWN range (weather 0.250 to 0.407, IVF 0.443 to
#     0.827), so the best section always becomes 1.00, however weak it was. Like
#     grading on a curve: the top student in each class gets 100%, whether the class
#     scored around 40 or around 83. And 0.80 vs 1.00 isn't relevance either: it only
#     says whether BM25 agreed (no shared word with the weather: 0.8 x 1 + 0.2 x 0).
#   - BM25 can't: 0 for every off-topic question, but also 0 for "Can I see a
#     therapist?", which IS answerable (it just shares no word with the section).
#   - The raw TOP EMBEDDING SIMILARITY (the cosine before min-max) can, for off-topic
#     questions: all 6 are below 0.46, all 35 answerable ones are above 0.55.
#
# THE THRESHOLD: return [] if the best section's similarity is below 0.50.
#   0.50 is the middle of the gap (highest off-topic 0.452, lowest answerable 0.555),
#   not one of its edges: the same "middle, not edge" rule as alpha.
#   Measured with scripts/eval_abstention.py:
#     threshold   off-topic caught   near-misses caught   answerable blocked   recall@3
#       0.45          5 of 6              0 of 10              0 of 35            0.97
#       0.50          6 of 6              0 of 10              0 of 35            0.97   <- used
#       0.56          6 of 6              1 of 10              1 of 35            0.97
#       0.60          6 of 6              1 of 10              3 of 35            0.91
#       0.65          6 of 6              3 of 10              5 of 35            0.86
#       0.70          6 of 6             10 of 10              9 of 35            0.74
#   (At 0.56 the one blocked question is "I feel really down...", which hybrid misses
#   anyway, so recall@3 doesn't move. Above that, every near-miss caught costs real
#   answers: catching all 10 would block 9 real questions.)
#
# HONEST VERDICT: the threshold catches OFF-TOPIC questions and nothing else.
# Near-misses (0.552 to 0.686) overlap with real questions in members' own words
# (0.555 to 0.707): "Is acupuncture covered?" (0.654) scores HIGHER than "Can I see a
# therapist?" (0.602). No threshold separates them; see the table.
# The clearest case: "Is LASIK covered?" scores 0.846 for Asha (VISION-PLUS answers it)
# and 0.672 for Ben, who has no vision plan; his closest section is SILVER-HMO
# Exclusions, which doesn't mention LASIK. Above the threshold, so Ben gets results.
# WHY: the embedding model squeezes a question into one vector. "Is acupuncture
# covered?" lands near every "is X covered?" section: the model knows it's a health
# coverage question, but it can't check whether a section MENTIONS acupuncture. That
# needs reading the question and the section TOGETHER:
#   - the LLM in step 5c, told "answer only from these sections; if they don't answer
#     the question, say so" (and graded by the M10 evals);
#   - a cross-encoder reranker (step 6, optional), which scores each question+section
#     pair. Whether it separates near-misses has to be measured, not assumed.
# TWO LAYERS, like the emergency detector in M6 (rules = hard block, classifier = soft
# flag): this cheap threshold removes the obvious cases; the LLM handles the gray zone.
#
# KNOWN LIMIT: very short messages score unpredictably: "hello" 0.465, "ok" 0.508,
# "thanks!" 0.531, "asdf" 0.559 (above the lowest answerable question). A one-word text
# carries little meaning to embed. In 5c the agent decides whether to search at all,
# and "thanks!" shouldn't trigger a search.
#
# FOR INTERVIEWS: "Our retriever always returned results, so I built a small set of
# unanswerable questions and compared signals. The fused score was useless for this,
# because min-max normalisation erases the absolute level, so I thresholded the raw
# top cosine in the middle of the gap. It caught every off-topic question without
# losing any answerable one. Near-miss questions overlapped with real ones, so those
# are left to the LLM's grounding instruction and, if needed, a reranker."
MIN_SIMILARITY = 0.50


def hybrid_search(member_id: str, query: str, k: int = 3,
                  fuse: Fusion = weighted_score_fusion,
                  min_similarity: float = MIN_SIMILARITY) -> list[SearchHit]:
    """The k best sections by keywords AND meaning combined, best first.

    Returns [] when even the best section isn't similar enough (step 5b): nothing
    relevant was found, so the agent should say so instead of answering.
    This is the search step 5c will give the agent.
    PYTHON: fuse is a FUNCTION passed as an argument, like evaluate(search=...) in
    the eval script. The eval passes reciprocal_rank_fusion to measure RRF on the
    same questions, and a range of min_similarity values to measure abstention.
    """
    # SECURITY: the same documents_for_member() as the other two searches, so the
    # same plan isolation. Both score arrays below cover exactly these sections.
    doc_ids = documents_for_member(member_id)
    index = _index(doc_ids)
    bm25 = index.bm25.get_scores(tokenize(query))             # BM25 gets the stopword-free words
    embeddings = _vectors(doc_ids) @ embed_query(query)       # the model gets the full question

    # ABSTENTION: check the RAW similarity, before fusion rescales it (see above).
    # "What's the weather in Paris tomorrow?": best section 0.407 < 0.50 -> [].
    if embeddings.max() < min_similarity:
        return []

    fused = fuse(bm25, embeddings)
    ranked = sorted(zip(index.chunks, fused), key=lambda pair: pair[1], reverse=True)
    return [SearchHit(chunk, float(score)) for chunk, score in ranked[:k]]


def warm_up() -> None:
    """Load the embedding model and build every member's indexes, before the first request.

    CONCEPT (COLD START): the first search in a fresh process loads the model and
    embeds that member's sections. Measured on this laptop: about 0.4 s for Asha's
    first search and 0.26 s for Ben's, then about 2 ms per search once warm.
    Where Asha's cold 0.4 s goes:
      1. load the embedding model (64 MB file -> memory)      80 ms   once per process
      2. read her 5 documents, build the BM25 index            1 ms   once per set of documents
      3. embed all 46 of her sections (46 model runs)        341 ms   once per set of documents
      4. the search itself (1 model run, on the question)      2 ms   every question
    COLD = 1 + 2 + 3 + 4. WARM = 4 only: steps 1-3 are cached (lru_cache on _model,
    _index and _vectors). Like a kitchen at opening time: the oven and the chopping
    come before the first order; after that, each order only needs cooking. The
    agent runs each tool with a 2 s timeout, so a cold first search is slow but OK
    today; on a busy server, it might not be. Paying it at startup instead means:
      - no member waits for it (the same reason main.py loads the classifier early),
      - FAIL FAST: if the model can't load (say, the first run has no internet to
        download it), the server refuses to start, instead of failing on a member's
        question.
    Here that means one index per member's set of documents: 3 sets for 5 members
    (Asha, Ravi and Meera share one set; Arjun's has no vision plan; Ben's).
    (A real system with thousands of members would share one index for all of them
    and filter by document at query time; see the note above _index.)
    """
    for member_id in data.MEMBERS:
        # _vectors builds the BM25 index (_index) too, and both stay cached.
        _vectors(documents_for_member(member_id))
        # 5e: read the titles now too, so a member's request never waits on a file read.
        for doc_id in documents_for_member(member_id):
            document_title(doc_id)
