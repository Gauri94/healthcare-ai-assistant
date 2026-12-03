"""Tests for app/embeddings.py.

These load the real model (about 0.5 s, once per test run). The first run on a new
machine downloads it (64 MB, needs internet); after that, everything is offline.
"""

import numpy as np

from app.embeddings import embed_passages, embed_query


def test_every_text_becomes_384_numbers_of_length_1():
    passages = embed_passages(["IVF is covered.", "Braces are covered for children."])
    query = embed_query("Is IVF covered?")
    assert passages.shape == (2, 384)
    assert query.shape == (384,)
    # Length 1 is what makes "dot product = cosine similarity" true in semantic_search.
    assert np.allclose(np.linalg.norm(passages, axis=1), 1.0)
    assert np.isclose(np.linalg.norm(query), 1.0)


def test_same_text_gives_the_same_vector():
    # Search results must be reproducible: same question, same answer.
    assert np.allclose(embed_query("Is IVF covered?"), embed_query("Is IVF covered?"))


def test_similar_meaning_scores_higher_than_unrelated_text():
    therapy, braces = embed_passages([
        "Outpatient psychotherapy and counseling are covered.",
        "Orthodontic treatment such as braces is covered for children.",
    ])
    question = embed_query("Can I see a therapist?")   # shares no word with either
    assert question @ therapy > question @ braces
