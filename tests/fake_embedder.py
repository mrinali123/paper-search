"""A small stand-in for the real embedding model, for tests: words are hashed into a 64-number vector of length 1,
so texts that share words get similar vectors. No model file is needed."""
import hashlib
import re

import numpy as np

DIMENSION = 64


def _vector(text):
    vector = np.zeros(DIMENSION, dtype=np.float32)
    for word in re.findall(r"\w+", text.casefold()):
        vector[hashlib.sha256(word.encode()).digest()[0] % DIMENSION] += 1.0
    if not vector.any():
        vector[0] = 1.0
    return vector / np.linalg.norm(vector)


class FakeEmbedder:
    dimension = DIMENSION

    def __init__(self):
        self.document_calls = []      # the number of texts in each call
        self.query_calls = 0
        self.on_call = None           # optional hook, called at the start of every call

    def embed_documents(self, texts):
        if self.on_call:
            self.on_call()
        self.document_calls.append(len(texts))
        return np.stack([_vector(t) for t in texts]).astype(np.float32)

    def embed_queries(self, texts):
        if self.on_call:
            self.on_call()
        self.query_calls += 1
        return np.stack([_vector(t) for t in texts]).astype(np.float32)