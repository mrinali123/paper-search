import contextlib
import io
import math
import tempfile
import unittest
from pathlib import Path

from paper_search.bm25 import BM25
from paper_search.data import Document
from paper_search.index import InvertedIndex
from paper_search.metrics import evaluate
from paper_search.search_cli import main as search_main


def make_index(texts):
    corpus = {doc_id: Document(doc_id, "", text) for doc_id, text in texts.items()}
    return InvertedIndex.build(corpus)


def idf(num_docs, df):
    return math.log(1 + (num_docs - df + 0.5) / (df + 0.5))


class ScoreFormulaTests(unittest.TestCase):
    def setUp(self):
        # Lengths: d1 = 3, d2 = 2, d3 = 4. Average length = 3.
        self.index = make_index(
            {"d1": "cell cell tissue", "d2": "tissue gene", "d3": "gene gene gene gene"}
        )

    def test_score_matches_hand_calculation_without_length_penalty(self):
        # k1 = 1, b = 0: score = idf * tf * 2 / (tf + 1). "cell": df = 1, tf = 2 in d1.
        engine = BM25(self.index, k1=1.0, b=0.0)
        expected = idf(3, 1) * 2 * 2 / (2 + 1)
        self.assertAlmostEqual(engine.scores("cell")["d1"], expected)
        self.assertAlmostEqual(expected, 1.30777, places=4)

    def test_score_matches_hand_calculation_with_length_penalty(self):
        # k1 = 1, b = 1: the length part is length / average. "gene": df = 2.
        engine = BM25(self.index, k1=1.0, b=1.0)
        scores = engine.scores("gene")
        d2 = idf(3, 2) * 1 * 2 / (1 + 1 * (2 / 3))  # tf 1, length 2
        d3 = idf(3, 2) * 4 * 2 / (4 + 1 * (4 / 3))  # tf 4, length 4
        self.assertAlmostEqual(scores["d2"], d2)
        self.assertAlmostEqual(scores["d3"], d3)

    def test_default_settings_are_the_standard_ones(self):
        engine = BM25(self.index)
        self.assertEqual((engine.k1, engine.b), (1.2, 0.75))
        expected = idf(3, 1) * 2 * 2.2 / (2 + 1.2 * (1 - 0.75 + 0.75 * 3 / 3))
        self.assertAlmostEqual(engine.scores("cell")["d1"], expected)

    def test_two_query_words_add_up(self):
        engine = BM25(self.index)
        both = engine.scores("cell tissue")
        cell, tissue = engine.scores("cell"), engine.scores("tissue")
        self.assertAlmostEqual(both["d1"], cell["d1"] + tissue["d1"])
        self.assertAlmostEqual(both["d2"], tissue["d2"])

    def test_a_repeated_query_word_counts_twice(self):
        engine = BM25(self.index)
        self.assertAlmostEqual(engine.scores("cell cell")["d1"], 2 * engine.scores("cell")["d1"])


class BehaviourTests(unittest.TestCase):
    def test_rare_words_weigh_more_than_common_words(self):
        index = make_index({"d1": "cell rare", "d2": "cell", "d3": "cell", "d4": "cell"})
        engine = BM25(index)
        self.assertGreater(engine.idf("rare"), engine.idf("cell"))

    def test_idf_stays_positive_even_for_a_word_in_every_document(self):
        index = make_index({"d1": "cell", "d2": "cell"})
        self.assertGreater(BM25(index).idf("cell"), 0)

    def test_repeating_a_word_helps_but_saturates(self):
        index = make_index({"few": "cell x", "many": "cell " * 10, "padding": "other words here"})
        engine = BM25(index, k1=1.2, b=0.0)
        scores = engine.scores("cell")
        self.assertGreater(scores["many"], scores["few"])
        self.assertLess(scores["many"], 10 * scores["few"])
        self.assertLess(scores["many"], engine.idf("cell") * (1.2 + 1))  # the ceiling

    def test_longer_document_scores_lower_with_the_same_word_count(self):
        index = make_index({"short": "cell gene", "long": "cell " + "filler " * 20})
        scores = BM25(index, b=0.75).scores("cell")
        self.assertGreater(scores["short"], scores["long"])
        # With b = 0 the length no longer matters.
        flat = BM25(index, b=0.0).scores("cell")
        self.assertAlmostEqual(flat["short"], flat["long"])

    def test_only_documents_with_a_query_word_are_returned(self):
        index = make_index({"d1": "cell", "d2": "gene"})
        self.assertEqual(set(BM25(index).scores("cell")), {"d1"})

    def test_unknown_words_are_ignored_not_errors(self):
        index = make_index({"d1": "cell", "d2": "gene"})
        engine = BM25(index)
        self.assertEqual(engine.scores("cell zebra"), engine.scores("cell"))
        self.assertEqual(engine.search("zebra"), [])

    def test_empty_and_stop_word_queries_find_nothing(self):
        engine = BM25(make_index({"d1": "cell"}))
        for query in ("", "   ", "the of and", "!!!"):
            self.assertEqual(engine.search(query), [])

    def test_stop_words_in_the_query_make_no_difference(self):
        engine = BM25(make_index({"d1": "cell tissue", "d2": "tissue"}))
        self.assertEqual(engine.search("the cell"), engine.search("cell"))

    def test_case_does_not_matter(self):
        engine = BM25(make_index({"d1": "Cell Tissue"}))
        self.assertEqual(engine.search("CELL"), engine.search("cell"))

    def test_documents_without_tokens_never_cause_trouble(self):
        engine = BM25(make_index({"d1": "cell", "d2": "the of"}))
        self.assertEqual([doc_id for doc_id, _ in engine.search("cell")], ["d1"])


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.index = make_index({"d1": "cell", "d2": "cell", "d3": "cell", "d4": "gene"})
        self.engine = BM25(self.index)

    def test_results_are_best_first(self):
        index = make_index({"weak": "cell " + "filler " * 30, "strong": "cell cell", "none": "gene"})
        results = BM25(index).search("cell")
        self.assertEqual([doc_id for doc_id, _ in results], ["strong", "weak"])
        self.assertGreater(results[0][1], results[1][1])

    def test_ties_are_broken_by_document_id(self):
        self.assertEqual([doc_id for doc_id, _ in self.engine.search("cell")], ["d1", "d2", "d3"])

    def test_top_k_limits_the_results(self):
        self.assertEqual(len(self.engine.search("cell", top_k=2)), 2)
        self.assertEqual(len(self.engine.search("cell", top_k=50)), 3)

    def test_bad_top_k_is_rejected(self):
        for bad in (0, -1, 1.5, "3", True):
            with self.assertRaises(ValueError):
                self.engine.search("cell", top_k=bad)

    def test_same_query_always_gives_the_same_answer(self):
        self.assertEqual(self.engine.search("cell gene"), self.engine.search("cell gene"))

    def test_bad_settings_are_rejected(self):
        for kwargs in ({"k1": -0.1}, {"b": -0.1}, {"b": 1.1}):
            with self.assertRaises(ValueError):
                BM25(self.index, **kwargs)

    def test_run_returns_ranked_ids_for_every_query(self):
        run = self.engine.run({"q1": "gene", "q2": "cell", "q3": "zebra"}, top_k=2)
        self.assertEqual(run, {"q1": ["d4"], "q2": ["d1", "d2"], "q3": []})

    def test_run_plugs_into_the_metrics(self):
        index = make_index({"a": "cholesterol statin", "b": "bone vitamin", "c": "gene"})
        run = BM25(index).run({"q1": "statin cholesterol", "q2": "vitamin"})
        result = evaluate(run, {"q1": {"a": 1}, "q2": {"b": 1}})
        self.assertAlmostEqual(result["ndcg@10"], 1.0)
        self.assertAlmostEqual(result["mrr@10"], 1.0)


class SearchCommandTests(unittest.TestCase):
    def make_dataset(self, folder):
        folder = Path(folder)
        (folder / "qrels").mkdir()
        (folder / "corpus.jsonl").write_text(
            '{"_id": "1", "title": "Cholesterol and statins", "text": "Statins lower cholesterol."}\n'
            '{"_id": "2", "title": "Bone health", "text": "Vitamin D builds bone."}\n',
            encoding="utf-8",
        )
        (folder / "queries.jsonl").write_text('{"_id": "q1", "text": "statins"}\n', encoding="utf-8")
        (folder / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\nq1\t1\t1\n", encoding="utf-8")

    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = search_main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_finds_and_prints_the_matching_paper(self):
        with tempfile.TemporaryDirectory() as folder:
            self.make_dataset(folder)
            code, out, _ = self.run_cli(["--dir", folder, "lower", "cholesterol"])
        self.assertEqual(code, 0)
        self.assertIn("[1] Cholesterol and statins", out)
        self.assertNotIn("Bone health", out)

    def test_no_match_is_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            self.make_dataset(folder)
            code, out, _ = self.run_cli(["--dir", folder, "zebra"])
        self.assertEqual(code, 0)
        self.assertIn("No paper contains", out)

    def test_query_with_only_common_words_is_an_error(self):
        with tempfile.TemporaryDirectory() as folder:
            self.make_dataset(folder)
            code, _, err = self.run_cli(["--dir", folder, "the", "of"])
        self.assertEqual(code, 1)
        self.assertIn("no searchable words", err)

    def test_missing_data_is_a_clean_error(self):
        with tempfile.TemporaryDirectory() as folder:
            code, _, err = self.run_cli(["--dir", folder, "cell"])
        self.assertEqual(code, 1)
        self.assertIn("ERROR", err)

    def test_bad_top_is_an_error(self):
        code, _, err = self.run_cli(["--top", "0", "cell"])
        self.assertEqual(code, 1)
        self.assertIn("--top", err)


if __name__ == "__main__":
    unittest.main()