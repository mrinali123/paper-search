"""Quick check that the embedding model works and behaves sensibly.

Run from the project root, after python -m paper_search.download_model:
    python -m paper_search.embed_check

It embeds three short sentences and checks that the two about the same thing are
closer to each other than to the unrelated one, then times a few real abstracts
so you know roughly how long the full corpus will take.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

from paper_search.data import DatasetError, load_split
from paper_search.download_model import MODEL_DIR
from paper_search.embedder import QUERY_INSTRUCTION, Embedder, ModelNotFoundError

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "data" / "scifact"
SAMPLE_DOCUMENTS = 64

SENTENCES = (
    "Statins lower blood cholesterol levels.",
    "Atorvastatin therapy reduces LDL cholesterol in patients.",
    "The football team won the championship match last night.",
)


def similarity_lines(embedder):
    """Return (lines, ok): the similarity table and whether the related pair beat the unrelated pair."""
    vectors = embedder.embed_documents(list(SENTENCES))
    similarity = vectors @ vectors.T
    lines = [
        f"vector size: {vectors.shape[1]}, lengths: " + ", ".join(f"{n:.4f}" for n in np.linalg.norm(vectors, axis=1)),
        "similarity (1 = same meaning):",
    ]
    for i, sentence in enumerate(SENTENCES):
        lines.append(f"  [{i}] {sentence}")
    lines.append(f"  [0] vs [1] (same topic):   {similarity[0, 1]:.3f}")
    lines.append(f"  [0] vs [2] (unrelated):    {similarity[0, 2]:.3f}")
    ok = bool(similarity[0, 1] > similarity[0, 2] + 0.1)
    return lines, ok


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check the embedding model.")
    parser.add_argument("--dir", default=str(DEFAULT_DIR), help="dataset folder")
    parser.add_argument("--model-dir", default=str(MODEL_DIR), help="folder with the model files")
    args = parser.parse_args(argv)

    try:
        started = time.perf_counter()
        embedder = Embedder.from_directory(args.model_dir)
    except ModelNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(f"model loaded in {time.perf_counter() - started:.1f} s")

    lines, ok = similarity_lines(embedder)
    print("\n".join(lines))

    query = embedder.embed_queries(["Do statins lower cholesterol?"])
    print(f"\nquery instruction (used for queries only, a choice made later on train data):\n  '{QUERY_INSTRUCTION}'")
    print(f"query vector length: {np.linalg.norm(query, axis=1)[0]:.4f}")

    try:
        split = load_split(args.dir, "test")
        texts = [doc.full_text for doc in list(split.corpus.values())[:SAMPLE_DOCUMENTS]]
        started = time.perf_counter()
        embedder.embed_documents(texts)
        seconds = time.perf_counter() - started
        per_second = len(texts) / seconds
        total = len(split.corpus)
        print(f"\nspeed: {len(texts)} abstracts in {seconds:.1f} s = {per_second:.1f} per second")
        print(f"estimate for all {total} abstracts: about {total / per_second / 60:.1f} minutes")
    except DatasetError:
        print("\n(dataset not found, skipping the speed estimate)")

    print()
    print("OK: related sentences are closer than unrelated ones." if ok else "CHECK FAILED: the model does not rank the related pair higher.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())