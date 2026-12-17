import os
import tempfile
import threading
import time
import unittest
from unittest import mock

import numpy as np

from paper_search import upload_index as module
from paper_search.chunking import MAX_CHARS
from paper_search.hybrid import HybridSearcher
from paper_search.results import HYBRID_BM25_WEIGHT, HYBRID_DENSE_WEIGHT, HYBRID_K
from paper_search.upload_check import Upload
from paper_search.upload_index import (EMBED_SLICE, MAX_CHUNKS, SerialEmbedder, TooManyPassages, build_upload_index,
                                       make_corpus)
from tests.fake_embedder import FakeEmbedder

COOKING = "Boil the pasta in salted water for ten minutes. Drain it and add tomato sauce. Serve with basil."
SPACE = "The telescope observed a distant galaxy. Its light took billions of years to reach the mirror."


def paragraphs(count, prefix="topic"):
    """count different long paragraphs, each one chunk on its own."""
    return "\n\n".join(f"{prefix} number {i} " + ("word%d " % i) * 150 for i in range(count))


class MakeCorpusTests(unittest.TestCase):
    def test_ids_titles_and_text(self):
        corpus, dropped = make_corpus([Upload("a.txt", COOKING), Upload("b.md", SPACE)])
        self.assertEqual(list(corpus), ["1.1", "2.1"])
        self.assertEqual((corpus["1.1"].title, corpus["1.1"].text), ("a.txt", COOKING))
        self.assertEqual((corpus["2.1"].title, corpus["2.1"].doc_id), ("b.md", "2.1"))
        self.assertEqual(dropped, 0)

    def test_a_long_file_gets_several_numbered_parts(self):
        corpus, _ = make_corpus([Upload("long.txt", paragraphs(4))])
        self.assertGreaterEqual(len(corpus), 4)
        self.assertEqual(list(corpus), [f"1.{i}" for i in range(1, len(corpus) + 1)])
        self.assertTrue(all(len(doc.text) <= MAX_CHARS for doc in corpus.values()))

    def test_a_repeat_in_another_file_is_dropped_and_the_first_is_kept(self):
        corpus, dropped = make_corpus([Upload("a.txt", COOKING), Upload("b.txt", COOKING.upper()), Upload("c.txt", SPACE)])
        self.assertEqual((list(corpus), dropped), (["1.1", "3.1"], 1))

    def test_a_repeat_inside_one_file_leaves_a_gap_in_the_part_numbers(self):
        text = f"{COOKING}\n\n{SPACE}\n\n{COOKING}"
        with mock.patch("paper_search.upload_index.chunk_text", return_value=[COOKING, SPACE, COOKING]):
            corpus, dropped = make_corpus([Upload("a.txt", text)])
        self.assertEqual((list(corpus), dropped), (["1.1", "1.2"], 1))

    def test_ids_are_unique_even_with_the_same_file_name_twice(self):
        corpus, _ = make_corpus([Upload("a.txt", COOKING), Upload("a.txt", SPACE)])
        self.assertEqual(list(corpus), ["1.1", "2.1"])

    def test_the_passage_limit_is_exact(self):
        uploads = [Upload("a.txt", paragraphs(5))]
        count = len(make_corpus(uploads)[0])
        with mock.patch.object(module, "MAX_CHUNKS", count):
            self.assertEqual(len(make_corpus(uploads)[0]), count)
        with mock.patch.object(module, "MAX_CHUNKS", count - 1):
            with self.assertRaises(TooManyPassages):
                make_corpus(uploads)

    def test_repeats_do_not_count_towards_the_limit(self):
        uploads = [Upload("a.txt", COOKING), Upload("b.txt", COOKING), Upload("c.txt", COOKING)]
        with mock.patch.object(module, "MAX_CHUNKS", 1):
            self.assertEqual(len(make_corpus(uploads)[0]), 1)

    def test_the_refusal_never_contains_text_from_the_files(self):
        with mock.patch.object(module, "MAX_CHUNKS", 1):
            with self.assertRaises(TooManyPassages) as caught:
                make_corpus([Upload("SECRETNAME.txt", "TOPSECRET " + paragraphs(3))])
        self.assertNotIn("TOPSECRET", str(caught.exception))
        self.assertNotIn("SECRETNAME", str(caught.exception))
        self.assertIn("(the limit is 1)", str(caught.exception))


class BuildTests(unittest.TestCase):
    def setUp(self):
        self.uploads = [Upload("cooking.txt", COOKING), Upload("space.md", SPACE),
                        Upload("mixed.txt", "Dinner recipes and star charts. " + "Pizza dough needs flour. " * 3)]
        self.embedder = FakeEmbedder()

    def test_the_engine_is_the_agreed_hybrid(self):
        index = build_upload_index(self.uploads, self.embedder)
        self.assertIsInstance(index.engine, HybridSearcher)
        self.assertEqual((index.engine.k, index.engine.weights), (HYBRID_K, [HYBRID_BM25_WEIGHT, HYBRID_DENSE_WEIGHT]))
        self.assertEqual((index.engine.k, index.engine.weights), (20, [1, 2]))

    def test_the_summary(self):
        index = build_upload_index(self.uploads + [Upload("again.txt", COOKING)], self.embedder)
        self.assertEqual((index.chunks, index.duplicates, index.names),
                         (3, 1, ("cooking.txt", "space.md", "mixed.txt", "again.txt")))
        self.assertEqual(len(index.corpus), index.chunks)

    def test_a_question_finds_the_right_passage(self):
        index = build_upload_index(self.uploads, self.embedder)
        self.assertEqual(index.engine.search("how long to boil pasta", 2)[0][0], "1.1")
        self.assertEqual(index.engine.search("telescope and a distant galaxy", 2)[0][0], "2.1")

    def test_works_with_a_single_passage(self):
        index = build_upload_index([Upload("a.txt", COOKING)], self.embedder)
        self.assertEqual([doc_id for doc_id, _ in index.engine.search("pasta", 5)], ["1.1"])

    def test_a_passage_made_only_of_common_words_does_not_break_search(self):
        index = build_upload_index([Upload("a.txt", "the and of to it is")], self.embedder)
        self.assertIsInstance(index.engine.search("the", 3), list)

    def test_embedding_is_done_in_slices_with_progress(self):
        progress = []
        with mock.patch.object(module, "MAX_CHUNKS", 10_000):
            index = build_upload_index([Upload("a.txt", paragraphs(80))], self.embedder, progress=lambda d, t: progress.append((d, t)))
        total = index.chunks
        self.assertGreater(total, EMBED_SLICE)
        self.assertTrue(all(size <= EMBED_SLICE for size in self.embedder.document_calls))
        self.assertEqual(sum(self.embedder.document_calls), total)
        self.assertEqual(progress[-1], (total, total))
        self.assertEqual([d for d, _ in progress], sorted(d for d, _ in progress))
        self.assertTrue(all(t == total for _, t in progress))

    def test_the_model_lock_is_held_during_every_model_call(self):
        seen = []
        self.embedder.on_call = lambda: seen.append(module._MODEL_LOCK.locked())
        index = build_upload_index(self.uploads, self.embedder)
        index.engine.search("pasta", 2)
        self.assertGreaterEqual(len(seen), 2)
        self.assertTrue(all(seen))

    def test_nothing_is_written_to_disk(self):
        with tempfile.TemporaryDirectory() as folder:
            old = os.getcwd()
            os.chdir(folder)
            try:
                with mock.patch("paper_search.embed_corpus.embed_corpus", side_effect=AssertionError("cache used")):
                    index = build_upload_index(self.uploads, self.embedder)
                    index.engine.search("pasta", 2)
                self.assertEqual(os.listdir(folder), [])
            finally:
                os.chdir(old)

    def test_bad_input(self):
        with self.assertRaisesRegex(ValueError, "no files to index"):
            build_upload_index([], self.embedder)
        with self.assertRaisesRegex(ValueError, "no text to index"):
            build_upload_index([Upload("a.txt", "--- ***")], self.embedder)
        for bad in ("text", ("a.txt", "x"), None):
            with self.assertRaises(TypeError):
                build_upload_index([bad], self.embedder)

    def test_a_model_that_returns_the_wrong_number_of_rows_is_caught(self):
        class Broken(FakeEmbedder):
            def embed_documents(self, texts):
                return super().embed_documents(texts)[:-1]
        with self.assertRaises(ValueError):
            build_upload_index(self.uploads, Broken())

    def test_the_limit_is_checked_before_the_slow_part(self):
        with mock.patch.object(module, "MAX_CHUNKS", 1), self.assertRaises(TooManyPassages):
            build_upload_index(self.uploads, self.embedder)
        self.assertEqual(self.embedder.document_calls, [])

    def test_the_limits_are_the_agreed_ones(self):
        self.assertEqual((MAX_CHUNKS, EMBED_SLICE), (1500, 32))


class SerialEmbedderTests(unittest.TestCase):
    def test_it_passes_through_and_keeps_the_dimension(self):
        embedder = SerialEmbedder(FakeEmbedder())
        self.assertEqual(embedder.dimension, 64)
        self.assertEqual(embedder.embed_documents(["a b"]).shape, (1, 64))
        self.assertEqual(embedder.embed_queries(["a b", "c"]).shape, (2, 64))

    def test_two_threads_never_use_the_model_at_the_same_time(self):
        state = {"inside": 0, "most": 0}
        guard = threading.Lock()

        class Slow(FakeEmbedder):
            def embed_documents(self, texts):
                with guard:
                    state["inside"] += 1
                    state["most"] = max(state["most"], state["inside"])
                time.sleep(0.05)
                with guard:
                    state["inside"] -= 1
                return super().embed_documents(texts)

            embed_queries = embed_documents

        embedder = SerialEmbedder(Slow())
        threads = [threading.Thread(target=embedder.embed_documents, args=(["x"],)) for _ in range(4)]
        threads += [threading.Thread(target=embedder.embed_queries, args=(["y"],)) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(state["most"], 1)

    def test_the_lock_is_released_after_an_error(self):
        class Boom(FakeEmbedder):
            def embed_documents(self, texts):
                raise RuntimeError("boom")
        with self.assertRaises(RuntimeError):
            SerialEmbedder(Boom()).embed_documents(["x"])
        self.assertFalse(module._MODEL_LOCK.locked())


if __name__ == "__main__":
    unittest.main()