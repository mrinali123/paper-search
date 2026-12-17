"""Step 29, piece 4a: a search index over files the user uploaded, built in memory only.

    build_upload_index(uploads, embedder)  ->  UploadIndex(engine, corpus, files, chunks, duplicates)

What happens, in this order:
    1. every file's text is cut into passages (chunking.py),
    2. exact repeats are dropped (chunking.dedupe), so a header or a pasted paragraph that appears ten times is
       searched, and later sent to the LLM, only once,
    3. if there are more than MAX_CHUNKS passages the whole upload is REFUSED (never silently cut: an answer from
       half a document would look complete and not be),
    4. a keyword index (BM25) and a meaning index (embeddings) are built, and fused exactly like the SciFact
       engine (same k and weights: the ones chosen on the train split).
The result has the same shape as the SciFact engine and corpus, so rag / checked_answer work on it unchanged.

Passage ids look like "2.3": file number 2 (as uploaded, counting from 1), part 3 of that file. The title of a
passage is the cleaned file name. Part numbers are counted before repeats are removed, so a gap in the numbers
means a repeat was dropped there.

Privacy: NOTHING is written to disk. The SciFact helpers keep their embeddings in a cache folder; this file
deliberately does not use them, because user text must not be left behind in a folder.

The model is shared and was not proven safe for two threads at once, so every call into it goes through ONE lock
(SerialEmbedder). The documents are embedded in slices, taking the lock for one slice at a time, so a search by
another visitor can slip in between slices instead of waiting for the whole upload.
"""
import threading
from dataclasses import dataclass

import numpy as np

from paper_search.bm25 import BM25
from paper_search.chunking import chunk_text, dedupe
from paper_search.data import Document
from paper_search.dense import DenseSearcher
from paper_search.hybrid import HybridSearcher
from paper_search.index import InvertedIndex
from paper_search.results import HYBRID_BM25_WEIGHT, HYBRID_DENSE_WEIGHT, HYBRID_K
from paper_search.tokenizer import tokenize_stemmed
from paper_search.upload_check import Upload

MAX_CHUNKS = 1500
EMBED_SLICE = 32

_MODEL_LOCK = threading.Lock()


class TooManyPassages(ValueError):
    """The uploaded files hold more passages than MAX_CHUNKS. The message is fixed text, safe to show."""


class SerialEmbedder:
    """Wraps an embedder so only one thread uses the model at a time."""

    def __init__(self, embedder):
        self._embedder = embedder
        self.dimension = embedder.dimension

    def embed_documents(self, texts):
        with _MODEL_LOCK:
            return self._embedder.embed_documents(texts)

    def embed_queries(self, texts):
        with _MODEL_LOCK:
            return self._embedder.embed_queries(texts)


@dataclass(frozen=True)
class UploadIndex:
    engine: object      # engine.search(query, top_k) -> [(passage_id, score), ...]
    corpus: dict        # passage_id -> Document
    names: tuple        # names[0] is file 1, names[1] is file 2 ...
    chunks: int         # passages indexed
    duplicates: int     # exact repeats that were dropped


def _too_many():
    return (f"The files hold too many passages to search (the limit is {MAX_CHUNKS}). "
            "Upload fewer or shorter files.")


def make_corpus(uploads):
    """Cut, de-duplicate and number the passages. Returns (corpus, dropped). Raises TooManyPassages."""
    items = []
    for number, upload in enumerate(uploads, start=1):
        for part, chunk in enumerate(chunk_text(upload.text), start=1):
            items.append((number, part, upload.name, chunk))
    kept, dropped = dedupe(items, text=lambda item: item[3])
    if len(kept) > MAX_CHUNKS:
        raise TooManyPassages(_too_many())
    corpus = {}
    for number, part, name, chunk in kept:
        passage_id = f"{number}.{part}"
        corpus[passage_id] = Document(passage_id, name, chunk)
    return corpus, dropped


def _embed(corpus, embedder, progress):
    texts = [doc.full_text for doc in corpus.values()]
    parts = []
    for start in range(0, len(texts), EMBED_SLICE):
        parts.append(np.asarray(embedder.embed_documents(texts[start:start + EMBED_SLICE])))
        if progress:
            progress(min(start + EMBED_SLICE, len(texts)), len(texts))
    return np.concatenate(parts)


def build_upload_index(uploads, embedder, progress=None):
    """Index checked uploads (a list of upload_check.Upload). Nothing is saved to disk."""
    uploads = list(uploads)
    if not uploads:
        raise ValueError("there are no files to index")
    for upload in uploads:
        if not isinstance(upload, Upload):
            raise TypeError(f"every upload must be an Upload, got {type(upload).__name__}")
    corpus, dropped = make_corpus(uploads)
    if not corpus:
        raise ValueError("the files contain no text to index")
    embedder = SerialEmbedder(embedder)
    bm25 = BM25(InvertedIndex.build(corpus, tokenizer=tokenize_stemmed))
    dense = DenseSearcher(embedder, list(corpus), _embed(corpus, embedder, progress))
    engine = HybridSearcher(bm25, dense, k=HYBRID_K, bm25_weight=HYBRID_BM25_WEIGHT, dense_weight=HYBRID_DENSE_WEIGHT)
    return UploadIndex(engine, corpus, tuple(upload.name for upload in uploads), len(corpus), dropped)