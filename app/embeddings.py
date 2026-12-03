"""Text embeddings (M8 step 3): turn text into numbers that capture its MEANING.

CONCEPT (EMBEDDING): a model reads a piece of text and returns a fixed-length list
of numbers (here 384). Think of it as a point in a "meaning space": texts with
similar meaning land close together, even when they share NO words.
  Real numbers (cosine similarity, below) for "Can I see a therapist?":
      vs "Behavioral health services ... psychotherapy and counseling ..."   0.59
      vs "Employee assistance program ... counseling sessions ..."            0.58
      vs "Orthodontics ... braces ..."                                         0.49
      vs "Eyeglasses ... lenses ... frames ..."                                0.46
  The question shares NO word with the behavioral health section, so BM25 scores
  it 0. The model still puts it closest: it learned from huge amounts of text that
  "therapist" and "psychotherapy" are about the same thing.

CONCEPT (COSINE SIMILARITY): how much two vectors point in the same direction.
  1 = same meaning, 0 = unrelated. We scale every vector to length 1; then cosine
  similarity is just the dot product (multiply matching numbers, add them up).
  CAREFUL: the scores only mean something RELATIVE to each other. With this model,
  even nonsense scores around 0.4-0.5 ("xyz qqq" scores 0.49 against the wheelchair
  section), so 0.49 does NOT mean "half related".

CONCEPT (QUERY vs PASSAGE): questions are short, document sections are long. Some
models are trained with a different prefix on each side (e5 models expect "query: "
and "passage: "), and getting it wrong quietly lowers search quality. fastembed's
query_embed() and passage_embed() add the right prefix for each model.
  For OUR model it makes no difference: bge-small-en-v1.5 was built to work without
  a prefix, and both functions return the SAME vector (checked). We keep the two
  functions anyway, so switching to a model that needs prefixes just works.
  SDET: mutation testing found this. Swapping query_embed for passage_embed broke no
  test and didn't change the eval at all. A surviving mutant usually means a missing
  test; here it was an EQUIVALENT MUTANT, a change that doesn't change behaviour.
  Worth checking, because it corrected a wrong claim in this very comment.

SECURITY / PRIVACY: the model runs HERE, on our server. With an embedding API
(OpenAI, Cohere, Voyage...), every member question would be sent to that company.
Health questions are protected health information (PHI) under HIPAA, so that needs
a Business Associate Agreement with the provider. Also: embeddings of PHI are
sensitive too (they can be partly turned back into text), so store them as
carefully as the text itself.

MODEL: BAAI/bge-small-en-v1.5, a small, widely used open model.
  - 384 numbers per text; reads at most 512 tokens (about 380 words). Longer text
    is CUT OFF without any warning: another reason chunk size matters.
  - About 64 MB, runs on the CPU through ONNX Runtime: no GPU and no PyTorch needed.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

MODEL_NAME = "BAAI/bge-small-en-v1.5"
# Outside the project folder, so the 64 MB model never ends up in git.
CACHE_DIR = Path.home() / ".cache" / "fastembed"


@lru_cache(maxsize=1)
def _model() -> TextEmbedding:
    # The first call ever downloads the model from Hugging Face (needs internet);
    # after that it loads from CACHE_DIR. lru_cache: load once per process, not per call.
    return TextEmbedding(MODEL_NAME, cache_dir=str(CACHE_DIR))


def _unit_length(vectors: np.ndarray) -> np.ndarray:
    """Scale every row to length 1, so a dot product is the cosine similarity."""
    # NUMPY: norm(..., axis=-1, keepdims=True) = the length of each row, kept as a
    # column so the division applies row by row (broadcasting).
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def embed_passages(texts: list[str]) -> np.ndarray:
    """Document sections -> a matrix with one row of 384 numbers per text."""
    # PYTHON: fastembed returns a generator (one vector at a time); list() collects
    # them and np.array() stacks them into a matrix of shape (len(texts), 384).
    return _unit_length(np.array(list(_model().passage_embed(texts))))


def embed_query(text: str) -> np.ndarray:
    """A member's question -> one row of 384 numbers."""
    return _unit_length(np.array(list(_model().query_embed(text)))[0])
