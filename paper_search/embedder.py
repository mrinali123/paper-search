"""Turn texts into embeddings: lists of numbers where similar meanings are close.

    "statins lower cholesterol"  ->  [0.03, -0.11, 0.07, ... 384 numbers]

Two texts with similar meaning get vectors that point in similar directions,
even if they share no words. That is what BM25 cannot do.

The steps, which are written out here instead of hidden in a library:
  1. TOKENIZE   the model's own tokenizer cuts the text into word pieces and maps
                them to numbers (at most max_length of them; the rest is cut off).
  2. RUN        the ONNX network turns each token into a vector, using the whole
                sentence as context.
  3. POOL       this model (bge) defines the sentence vector as the vector of the
                very first token, [CLS]. That is called CLS pooling.
  4. NORMALISE  scale the vector to length 1. Then the dot product of two
                vectors IS their cosine similarity, so search is just a dot product.

Texts of different lengths are sorted by length before batching so that short
texts are not padded up to the length of a long one (that would waste time).
Padding is masked out, so a text gets the same vector alone or in a batch.

Queries may get an instruction prepended (query_prefix). The bge model card
recommends one for short search queries; documents never get one.
"""
import hashlib
from pathlib import Path

import numpy as np

from paper_search.download_model import MODEL_DIR

QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
DEFAULT_MAX_LENGTH = 512
DEFAULT_BATCH_SIZE = 32


class ModelNotFoundError(FileNotFoundError):
    """The model files are not where they should be."""


def _check_texts(texts):
    if isinstance(texts, str) or not hasattr(texts, "__len__") or not hasattr(texts, "__iter__"):
        raise TypeError("texts must be a list of strings, not a single string")
    texts = list(texts)
    for text in texts:
        if not isinstance(text, str):
            raise TypeError(f"every text must be a string, got {type(text).__name__}")
    return texts


class Embedder:
    def __init__(
        self,
        session,
        tokenizer,
        identity,
        max_length=DEFAULT_MAX_LENGTH,
        batch_size=DEFAULT_BATCH_SIZE,
        query_prefix="",
    ):
        if max_length < 3:
            raise ValueError("max_length must be at least 3 (start token, one token, end token)")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.session = session
        self.tokenizer = tokenizer
        self.identity = identity
        self.max_length = max_length
        self.batch_size = batch_size
        self.query_prefix = query_prefix
        self.tokenizer.enable_truncation(max_length=max_length)
        self.tokenizer.no_padding()
        pad_id = self.tokenizer.token_to_id("[PAD]")
        self.pad_id = 0 if pad_id is None else pad_id
        self._input_names = [model_input.name for model_input in session.get_inputs()]
        # Run once on an empty text to learn the vector size and to fail early if the model is odd.
        probe = self._pooled([self.tokenizer.encode("").ids])
        self.dimension = probe.shape[1]

    @classmethod
    def from_directory(cls, model_dir=MODEL_DIR, **options):
        """Load model.onnx and tokenizer.json from a folder (see download_model)."""
        model_dir = Path(model_dir)
        model_path = model_dir / "model.onnx"
        tokenizer_path = model_dir / "tokenizer.json"
        for path in (model_path, tokenizer_path):
            if not path.is_file():
                raise ModelNotFoundError(
                    f"missing model file: {path}\nRun:  python -m paper_search.download_model"
                )
        try:
            import onnxruntime
            from tokenizers import Tokenizer
        except ImportError as e:
            raise ModelNotFoundError(
                f"{e.name} is not installed. Run:  pip install -r requirements.txt"
            ) from e

        session = onnxruntime.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        # The identity ties cached embeddings to these exact model bytes.
        digest = hashlib.sha256()
        for path in (model_path, tokenizer_path):
            digest.update(hashlib.sha256(path.read_bytes()).digest())
        max_length = options.get("max_length", DEFAULT_MAX_LENGTH)
        identity = f"onnx-{digest.hexdigest()[:16]}-len{max_length}"
        return cls(session, tokenizer, identity, **options)

    def _pooled(self, id_lists):
        """Run the network on token-id lists: one un-normalised CLS vector per list."""
        longest = max(len(ids) for ids in id_lists)
        input_ids = np.full((len(id_lists), longest), self.pad_id, dtype=np.int64)
        attention_mask = np.zeros((len(id_lists), longest), dtype=np.int64)
        for row, ids in enumerate(id_lists):
            input_ids[row, : len(ids)] = ids
            attention_mask[row, : len(ids)] = 1
        available = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": np.zeros_like(input_ids),
        }
        unknown = [name for name in self._input_names if name not in available]
        if unknown:
            raise ValueError(f"the model wants inputs this code does not provide: {unknown}")
        feeds = {name: available[name] for name in self._input_names}
        hidden = np.asarray(self.session.run(None, feeds)[0])
        if hidden.ndim != 3 or hidden.shape[0] != len(id_lists):
            raise ValueError(f"unexpected model output shape {hidden.shape}; expected (batch, tokens, size)")
        return hidden[:, 0, :].astype(np.float32)

    def _embed(self, texts, progress=None):
        texts = _check_texts(texts)
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        encodings = self.tokenizer.encode_batch(texts)
        id_lists = [encoding.ids for encoding in encodings]
        order = sorted(range(len(texts)), key=lambda i: len(id_lists[i]))
        result = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for start in range(0, len(order), self.batch_size):
            chosen = order[start : start + self.batch_size]
            pooled = self._pooled([id_lists[i] for i in chosen])
            if pooled.shape[1] != self.dimension:
                raise ValueError(f"model changed its output size: {pooled.shape[1]} vs {self.dimension}")
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            if not np.isfinite(pooled).all():
                raise ValueError("the model produced numbers that are not finite (NaN or infinity)")
            if (norms == 0).any():
                raise ValueError("the model produced an all-zero vector, which cannot be normalised")
            result[chosen] = pooled / norms
            if progress:
                progress(min(start + self.batch_size, len(order)), len(order))
        return result

    def embed_documents(self, texts, progress=None):
        """Embeddings of documents (no instruction). Returns a float32 array (n, dimension), rows of length 1."""
        return self._embed(texts, progress)

    def embed_queries(self, texts, progress=None):
        """Embeddings of search queries, with query_prefix prepended to each."""
        texts = _check_texts(texts)
        return self._embed([self.query_prefix + text for text in texts], progress)