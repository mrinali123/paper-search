"""Embed every document once and keep the result on disk (a cache).

Run from the project root:
    python -m paper_search.embed_corpus
    python -m paper_search.embed_corpus --force      (recompute even if cached)

Embedding 5,183 abstracts takes minutes. Searching needs them every time. So the
numbers are computed once and saved in data/embeddings/.

A cache is dangerous if it is silently out of date: vectors from another model,
or for a different corpus, would give wrong search results with no error. So the
cache is only used when ALL of this matches:
  * the model identity (a fingerprint of the exact model files and max length),
  * the corpus fingerprint (a hash of every document id and text, in order),
  * the saved list of document ids, the array shape, and that every row is a
    finite vector of length 1.
Anything else is treated as "no cache": the vectors are recomputed.

Row i of the saved array is the embedding of the i-th document of the corpus.
Files are written under a temporary name and renamed at the end, so a crash
cannot leave a half-written cache that looks valid.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from paper_search.data import DatasetError, load_split
from paper_search.download_model import MODEL_DIR
from paper_search.embedder import Embedder, ModelNotFoundError

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "data" / "scifact"
CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "embeddings"
NORM_TOLERANCE = 1e-3


def corpus_fingerprint(corpus):
    """Hash of every (doc_id, text) pair, in order. Any change gives a different value."""
    digest = hashlib.sha256()
    for doc_id, doc in corpus.items():
        digest.update(json.dumps([doc_id, doc.full_text], ensure_ascii=False).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def cache_paths(cache_dir, identity, fingerprint):
    stem = f"{identity}-{fingerprint[:12]}"
    return Path(cache_dir) / f"{stem}.npy", Path(cache_dir) / f"{stem}.json"


def save_cache(cache_dir, identity, corpus, matrix):
    """Write the matrix and its description. The description is written last: it marks the cache as complete."""
    fingerprint = corpus_fingerprint(corpus)
    array_path, meta_path = cache_paths(cache_dir, identity, fingerprint)
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    meta = {
        "identity": identity,
        "corpus_fingerprint": fingerprint,
        "doc_ids": list(corpus),
        "shape": list(matrix.shape),
    }
    array_tmp = array_path.with_name(array_path.name + ".tmp")
    meta_tmp = meta_path.with_name(meta_path.name + ".tmp")
    with open(array_tmp, "wb") as f:
        np.save(f, matrix)
    with open(meta_tmp, "w", encoding="utf-8") as f:
        json.dump(meta, f)
    os.replace(array_tmp, array_path)
    os.replace(meta_tmp, meta_path)
    return array_path


def load_cache(cache_dir, identity, corpus):
    """Return (matrix, None) if a valid cache exists, else (None, reason)."""
    fingerprint = corpus_fingerprint(corpus)
    array_path, meta_path = cache_paths(cache_dir, identity, fingerprint)
    if not array_path.is_file() or not meta_path.is_file():
        return None, "no cache yet"
    try:
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        matrix = np.load(array_path, allow_pickle=False)
    except (OSError, ValueError, json.JSONDecodeError) as e:
        return None, f"cache files are unreadable ({e})"
    if meta.get("identity") != identity:
        return None, "cache was made by a different model"
    if meta.get("corpus_fingerprint") != fingerprint:
        return None, "cache was made for a different corpus"
    if meta.get("doc_ids") != list(corpus):
        return None, "cache document list does not match the corpus"
    if matrix.ndim != 2 or matrix.shape[0] != len(corpus) or list(matrix.shape) != meta.get("shape"):
        return None, f"cache has the wrong shape {matrix.shape}"
    if matrix.dtype != np.float32:
        return None, f"cache has the wrong number type {matrix.dtype}"
    if not np.isfinite(matrix).all():
        return None, "cache contains numbers that are not finite"
    norms = np.linalg.norm(matrix, axis=1)
    if not np.allclose(norms, 1.0, atol=NORM_TOLERANCE):
        return None, "cache rows are not all of length 1"
    return matrix, None


def embed_corpus(corpus, embedder, cache_dir=CACHE_DIR, force=False, progress=None, log=print):
    """Embeddings of every document of the corpus, in corpus order. Uses the cache when it is valid."""
    if not corpus:
        raise ValueError("the corpus is empty")
    if not force:
        matrix, reason = load_cache(cache_dir, embedder.identity, corpus)
        if matrix is not None:
            log(f"using the saved embeddings ({matrix.shape[0]} documents)")
            return matrix
        log(f"computing embeddings: {reason}")
    matrix = embedder.embed_documents([doc.full_text for doc in corpus.values()], progress=progress)
    save_cache(cache_dir, embedder.identity, corpus, matrix)
    return matrix


def main(argv=None):
    parser = argparse.ArgumentParser(description="Embed the SciFact corpus and cache the result.")
    parser.add_argument("--dir", default=str(DEFAULT_DIR), help="dataset folder")
    parser.add_argument("--model-dir", default=str(MODEL_DIR), help="folder with the model files")
    parser.add_argument("--cache-dir", default=str(CACHE_DIR), help="where to keep the embeddings")
    parser.add_argument("--force", action="store_true", help="recompute even if a valid cache exists")
    args = parser.parse_args(argv)

    try:
        split = load_split(args.dir, "test")  # the corpus is the same for every split
        embedder = Embedder.from_directory(args.model_dir)
    except (DatasetError, ModelNotFoundError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    last_report = [0.0]

    def progress(done, total):
        now = time.perf_counter()
        if done == total or now - last_report[0] >= 5:
            last_report[0] = now
            print(f"  embedded {done} of {total} documents", flush=True)

    started = time.perf_counter()
    try:
        matrix = embed_corpus(split.corpus, embedder, args.cache_dir, args.force, progress)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    elapsed = time.perf_counter() - started
    norms = np.linalg.norm(matrix, axis=1)
    print(f"embeddings:      {matrix.shape[0]} documents x {matrix.shape[1]} numbers ({matrix.dtype})")
    print(f"vector lengths:  min {norms.min():.4f}, max {norms.max():.4f} (should be 1)")
    print(f"time (this computer): {elapsed:.1f} s")
    print(f"cache folder:    {args.cache_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())