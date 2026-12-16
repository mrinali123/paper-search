import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from paper_search.data import Document, Split
from paper_search.evaluate_bm25 import (
    main,
    queries_without_hits,
    report,
    run_bm25,
)


def make_split():
    corpus = {
        "a": Document("a", "Statins", "Statins lower cholesterol in patients."),
        "b": Document("b", "Bone", "Vitamin D builds strong bone."),
        "c": Document("c", "Genes", "Gene expression in cells."),
    }
    queries = {
        "q1": "statins cholesterol",       # found at rank 1
        "q2": "vitamin bone",              # found at rank 1
        "q3": "heart surgery outcomes",    # shares no word with the relevant paper
    }
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}, "q3": {"c": 1}}
    return Split("test", corpus, queries, qrels)


class RunTests(unittest.TestCase):
    def test_run_covers_every_query_and_reports_time(self):
        run, seconds = run_bm25(make_split())
        self.assertEqual(set(run), {"q1", "q2", "q3"})
        self.assertEqual(run["q1"][0], "a")
        self.assertEqual(run["q2"][0], "b")
        self.assertEqual(run["q3"], [])
        self.assertGreaterEqual(seconds, 0)

    def test_settings_are_passed_through(self):
        split = make_split()
        run_default, _ = run_bm25(split)
        with self.assertRaises(ValueError):
            run_bm25(split, k1=-1)
        self.assertEqual(run_default, run_bm25(split, k1=1.2, b=0.75)[0])


class FailureTests(unittest.TestCase):
    def test_queries_without_hits_finds_the_failed_query(self):
        split = make_split()
        run, _ = run_bm25(split)
        self.assertEqual(queries_without_hits(run, split.qrels, 10), ["q3"])
        self.assertEqual(queries_without_hits(run, split.qrels, 100), ["q3"])

    def test_cutoff_matters(self):
        qrels = {"q": {"target": 1}}
        run = {"q": ["x", "y", "target"]}
        self.assertEqual(queries_without_hits(run, qrels, 2), ["q"])
        self.assertEqual(queries_without_hits(run, qrels, 3), [])

    def test_grade_zero_documents_are_not_hits(self):
        qrels = {"q": {"bad": 0, "good": 1}}
        self.assertEqual(queries_without_hits({"q": ["bad"]}, qrels, 10), ["q"])


class ReportTests(unittest.TestCase):
    def test_report_numbers(self):
        split = make_split()
        run, seconds = run_bm25(split)
        text = "\n".join(report(split, run, seconds, 1.2, 0.75))
        # Two of three queries are perfect, one finds nothing: nDCG = 2/3.
        self.assertIn("ndcg@10     0.667", text)
        self.assertIn("recall@10   0.667", text)
        self.assertIn("mrr@10      0.667", text)
        self.assertIn("no relevant paper in the top 10:   1 of 3", text)
        self.assertRegex(text, r"difference [+-]0\.\d{3}\)")
        self.assertIn("[q3] heart surgery outcomes", text)

    def test_failures_can_be_turned_off(self):
        split = make_split()
        run, seconds = run_bm25(split)
        text = "\n".join(report(split, run, seconds, 1.2, 0.75, failures=0))
        self.assertNotIn("examples of queries", text)


class CommandTests(unittest.TestCase):
    def make_dataset(self, folder):
        folder = Path(folder)
        (folder / "qrels").mkdir()
        split = make_split()
        with open(folder / "corpus.jsonl", "w", encoding="utf-8") as f:
            for doc in split.corpus.values():
                f.write(f'{{"_id": "{doc.doc_id}", "title": "{doc.title}", "text": "{doc.text}"}}\n')
        with open(folder / "queries.jsonl", "w", encoding="utf-8") as f:
            for query_id, text in split.queries.items():
                f.write(f'{{"_id": "{query_id}", "text": "{text}"}}\n')
        with open(folder / "qrels" / "test.tsv", "w", encoding="utf-8") as f:
            f.write("query-id\tcorpus-id\tscore\n")
            for query_id, judged in split.qrels.items():
                for doc_id, grade in judged.items():
                    f.write(f"{query_id}\t{doc_id}\t{grade}\n")

    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_full_run_on_a_small_dataset(self):
        with tempfile.TemporaryDirectory() as folder:
            self.make_dataset(folder)
            code, out, _ = self.run_cli(["--dir", folder])
        self.assertEqual(code, 0)
        self.assertIn("BM25 on SciFact (test split, 3 queries)", out)
        self.assertIn("settings: k1=1.2, b=0.75", out)
        self.assertIn("ndcg@10     0.667", out)

    def test_settings_can_be_changed(self):
        with tempfile.TemporaryDirectory() as folder:
            self.make_dataset(folder)
            code, out, _ = self.run_cli(["--dir", folder, "--k1", "1.5", "--b", "0.5"])
        self.assertEqual(code, 0)
        self.assertIn("settings: k1=1.5, b=0.5", out)

    def test_invalid_settings_are_a_clean_error(self):
        with tempfile.TemporaryDirectory() as folder:
            self.make_dataset(folder)
            code, _, err = self.run_cli(["--dir", folder, "--b", "2"])
        self.assertEqual(code, 1)
        self.assertIn("b must be between 0 and 1", err)

    def test_missing_data_is_a_clean_error(self):
        with tempfile.TemporaryDirectory() as folder:
            code, _, err = self.run_cli(["--dir", folder])
        self.assertEqual(code, 1)
        self.assertIn("ERROR", err)


if __name__ == "__main__":
    unittest.main()