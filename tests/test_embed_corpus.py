import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from paper_search.data import Document
from paper_search.embed_corpus import (
    cache_paths,
    corpus_fingerprint,
    embed_corpus,
    load_cache,
    save_cache,
)
from paper_search.embedder import Embedder
from tests.embed_helpers import make_tokenizer
from tests.test_embedder import tiny_session


def make_corpus(texts=None):
    texts = texts or {"d1": "statins lower cholesterol", "d2": "football match won", "d3": "a b c"}
    return {doc_id: Document(doc_id, "", text) for doc_id, text in texts.items()}


class CountingEmbedder(Embedder):
    """A real (tiny) embedder that counts how many documents it was asked to embed."""

    def __init__(self, identity="tiny"):
        super().__init__(tiny_session(), make_tokenizer(), identity)
        self.documents_embedded = 0

    def embed_documents(self, texts, progress=None):
        self.documents_embedded += len(texts)
        return super().embed_documents(texts, progress)


class CacheTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.cache = Path(self._tmp.name) / "emb"

    def run_embed(self, corpus, embedder, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return embed_corpus(corpus, embedder, self.cache, **kwargs)


class FingerprintTests(unittest.TestCase):
    def test_same_corpus_same_fingerprint(self):
        self.assertEqual(corpus_fingerprint(make_corpus()), corpus_fingerprint(make_corpus()))

    def test_changed_text_changes_it(self):
        changed = make_corpus({"d1": "statins lower cholesterol!", "d2": "football match won", "d3": "a b c"})
        self.assertNotEqual(corpus_fingerprint(make_corpus()), corpus_fingerprint(changed))

    def test_changed_id_changes_it(self):
        changed = make_corpus({"x1": "statins lower cholesterol", "d2": "football match won", "d3": "a b c"})
        self.assertNotEqual(corpus_fingerprint(make_corpus()), corpus_fingerprint(changed))

    def test_order_matters(self):
        reordered = make_corpus({"d3": "a b c", "d1": "statins lower cholesterol", "d2": "football match won"})
        self.assertNotEqual(corpus_fingerprint(make_corpus()), corpus_fingerprint(reordered))

    def test_ids_and_texts_cannot_be_confused(self):
        one = {"ab": Document("ab", "", "c")}
        two = {"a": Document("a", "", "bc")}
        self.assertNotEqual(corpus_fingerprint(one), corpus_fingerprint(two))


class EmbedCorpusTests(CacheTestCase):
    def test_rows_follow_corpus_order(self):
        corpus = make_corpus()
        embedder = CountingEmbedder()
        matrix = self.run_embed(corpus, embedder)
        self.assertEqual(matrix.shape, (3, 8))
        expected = embedder.embed_documents([doc.full_text for doc in corpus.values()])
        np.testing.assert_allclose(matrix, expected, atol=1e-6)

    def test_second_call_uses_the_cache(self):
        corpus = make_corpus()
        first = CountingEmbedder()
        matrix = self.run_embed(corpus, first)
        second = CountingEmbedder()
        again = self.run_embed(corpus, second)
        self.assertEqual(second.documents_embedded, 0)
        np.testing.assert_array_equal(matrix, again)

    def test_force_recomputes(self):
        corpus = make_corpus()
        self.run_embed(corpus, CountingEmbedder())
        embedder = CountingEmbedder()
        self.run_embed(corpus, embedder, force=True)
        self.assertEqual(embedder.documents_embedded, 3)

    def test_changed_corpus_is_not_served_from_old_cache(self):
        self.run_embed(make_corpus(), CountingEmbedder())
        changed = make_corpus({"d1": "statins lower cholesterol", "d2": "football match lost", "d3": "a b c"})
        embedder = CountingEmbedder()
        matrix = self.run_embed(changed, embedder)
        self.assertEqual(embedder.documents_embedded, 3)
        expected = embedder.embed_documents([doc.full_text for doc in changed.values()])
        np.testing.assert_allclose(matrix, expected, atol=1e-6)

    def test_other_model_identity_is_not_served_from_old_cache(self):
        corpus = make_corpus()
        self.run_embed(corpus, CountingEmbedder("model-one"))
        embedder = CountingEmbedder("model-two")
        self.run_embed(corpus, embedder)
        self.assertEqual(embedder.documents_embedded, 3)

    def test_empty_corpus_is_an_error(self):
        with self.assertRaises(ValueError):
            self.run_embed({}, CountingEmbedder())

    def test_progress_is_forwarded(self):
        calls = []
        self.run_embed(make_corpus(), CountingEmbedder(), progress=lambda d, t: calls.append((d, t)))
        self.assertEqual(calls[-1], (3, 3))

    def test_no_temporary_files_are_left_behind(self):
        self.run_embed(make_corpus(), CountingEmbedder())
        self.assertEqual(sorted(p.suffix for p in self.cache.iterdir()), [".json", ".npy"])


class LoadCacheTests(CacheTestCase):
    def setUp(self):
        super().setUp()
        self.corpus = make_corpus()
        self.matrix = self.run_embed(self.corpus, CountingEmbedder())
        self.array_path, self.meta_path = cache_paths(self.cache, "tiny", corpus_fingerprint(self.corpus))

    def assert_rejected(self, text):
        matrix, reason = load_cache(self.cache, "tiny", self.corpus)
        self.assertIsNone(matrix)
        self.assertIn(text, reason)

    def test_valid_cache_loads(self):
        matrix, reason = load_cache(self.cache, "tiny", self.corpus)
        self.assertIsNone(reason)
        np.testing.assert_array_equal(matrix, self.matrix)

    def test_no_cache(self):
        matrix, reason = load_cache(self.cache / "nowhere", "tiny", self.corpus)
        self.assertIsNone(matrix)
        self.assertIn("no cache", reason)

    def test_missing_description_file_means_incomplete(self):
        self.meta_path.unlink()
        self.assert_rejected("no cache")

    def test_unreadable_array(self):
        self.array_path.write_bytes(b"this is not a numpy file")
        self.assert_rejected("unreadable")

    def test_unreadable_description(self):
        self.meta_path.write_text("{not json", encoding="utf-8")
        self.assert_rejected("unreadable")

    def test_wrong_identity_in_description(self):
        meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        meta["identity"] = "someone-else"
        self.meta_path.write_text(json.dumps(meta), encoding="utf-8")
        self.assert_rejected("different model")

    def test_wrong_corpus_fingerprint_in_description(self):
        meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        meta["corpus_fingerprint"] = "0" * 64
        self.meta_path.write_text(json.dumps(meta), encoding="utf-8")
        self.assert_rejected("different corpus")

    def test_wrong_document_list(self):
        meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        meta["doc_ids"] = ["d1", "d3", "d2"]
        self.meta_path.write_text(json.dumps(meta), encoding="utf-8")
        self.assert_rejected("document list")

    def test_wrong_shape(self):
        np.save(self.array_path, self.matrix[:2])
        self.assert_rejected("shape")

    def test_wrong_number_type(self):
        np.save(self.array_path, self.matrix.astype(np.float64))
        self.assert_rejected("number type")

    def test_nan_values(self):
        bad = self.matrix.copy()
        bad[1, 2] = np.nan
        np.save(self.array_path, bad)
        self.assert_rejected("not finite")

    def test_rows_not_length_one(self):
        np.save(self.array_path, self.matrix * 2)
        self.assert_rejected("length 1")

    def test_pickled_array_is_refused(self):
        np.save(self.array_path, np.array([{"evil": 1}], dtype=object), allow_pickle=True)
        self.assert_rejected("unreadable")

    def test_corrupt_cache_is_repaired_by_recomputing(self):
        self.array_path.write_bytes(b"garbage")
        embedder = CountingEmbedder()
        matrix = self.run_embed(self.corpus, embedder)
        self.assertEqual(embedder.documents_embedded, 3)
        np.testing.assert_allclose(matrix, self.matrix, atol=1e-6)
        self.assertIsNone(load_cache(self.cache, "tiny", self.corpus)[1])


class SaveCacheTests(CacheTestCase):
    def test_save_then_load_roundtrip(self):
        corpus = make_corpus()
        matrix = CountingEmbedder().embed_documents([d.full_text for d in corpus.values()])
        save_cache(self.cache, "tiny", corpus, matrix)
        loaded, reason = load_cache(self.cache, "tiny", corpus)
        self.assertIsNone(reason)
        np.testing.assert_array_equal(loaded, matrix)


if __name__ == "__main__":
    unittest.main()