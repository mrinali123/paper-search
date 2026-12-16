import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from paper_search.data import Document, Split
from paper_search.embedder import QUERY_INSTRUCTION
from paper_search.evaluate_dense import (
    MIN_GAIN,
    comparison_lines,
    main,
    overlap_counts,
    paired_counts,
    report,
    run_dense,
    use_instruction,
)
from tests.embed_helpers import TINY_MODEL, make_tokenizer


def make_split(name="test"):
    corpus = {
        "a": Document("a", "A", "statins lower cholesterol"),
        "b": Document("b", "B", "football match won"),
        "c": Document("c", "C", "a b c"),
    }
    queries = {"q1": "statins cholesterol", "q2": "football won", "q3": "a b"}
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}, "q3": {"c": 1}}
    return Split(name, corpus, queries, qrels)


class FakeEngine:
    def __init__(self, run):
        self._run = run
        self.calls = []

    def run(self, queries, top_k=100):
        self.calls.append((dict(queries), top_k))
        return self._run


PERFECT = {"q1": ["a", "b", "c"], "q2": ["b", "a", "c"], "q3": ["c", "a", "b"]}
ONE_WRONG = {"q1": ["a", "b", "c"], "q2": ["b", "a", "c"], "q3": ["a", "b", "c"]}  # q3 misses at rank 1, finds at 3
ONE_LOST = {"q1": ["a", "b", "c"], "q2": ["a", "c", "b"], "q3": ["c", "a", "b"]}  # q2 worse


class RunTests(unittest.TestCase):
    def test_run_passes_queries_and_depth_and_times(self):
        engine = FakeEngine(PERFECT)
        split = make_split()
        run, seconds = run_dense(engine, split)
        self.assertEqual(run, PERFECT)
        self.assertEqual(engine.calls, [(split.queries, 100)])
        self.assertGreaterEqual(seconds, 0)


class RuleTests(unittest.TestCase):
    def test_instruction_must_win_by_the_minimum_gain(self):
        self.assertTrue(use_instruction(0.600, 0.600 + MIN_GAIN + 1e-9))
        self.assertTrue(use_instruction(0.600, 0.700))
        self.assertFalse(use_instruction(0.600, 0.600 + MIN_GAIN - 1e-4))
        self.assertFalse(use_instruction(0.600, 0.600))

    def test_instruction_that_hurts_is_not_used(self):
        self.assertFalse(use_instruction(0.700, 0.600))


class PairedTests(unittest.TestCase):
    def test_counts_better_worse_same(self):
        qrels = make_split().qrels
        self.assertEqual(paired_counts(PERFECT, ONE_WRONG, qrels), (0, 1, 2))
        self.assertEqual(paired_counts(ONE_WRONG, PERFECT, qrels), (1, 0, 2))
        self.assertEqual(paired_counts(PERFECT, PERFECT, qrels), (0, 0, 3))
        self.assertEqual(paired_counts(PERFECT, ONE_LOST, qrels), (0, 1, 2))


class OverlapTests(unittest.TestCase):
    def test_partition_of_queries(self):
        qrels = make_split().qrels
        run_a = {"q1": ["a"], "q2": ["a"], "q3": ["a"]}      # hits q1 only
        run_b = {"q1": ["a"], "q2": ["b"], "q3": ["a"]}      # hits q1 and q2
        self.assertEqual(overlap_counts(run_a, run_b, qrels, 10), (1, 0, 1, 1))
        self.assertEqual(overlap_counts(run_b, run_a, qrels, 10), (1, 1, 0, 1))

    def test_counts_add_up(self):
        qrels = make_split().qrels
        self.assertEqual(sum(overlap_counts(PERFECT, ONE_LOST, qrels, 1)), 3)

    def test_cutoff_matters(self):
        qrels = {"q": {"t": 1}}
        late = {"q": ["x", "y", "t"]}
        self.assertEqual(overlap_counts(late, late, qrels, 2), (0, 0, 0, 1))
        self.assertEqual(overlap_counts(late, late, qrels, 3), (1, 0, 0, 0))


class ReportTests(unittest.TestCase):
    def test_report_numbers_and_failures(self):
        split = make_split()
        text = "\n".join(report(split, ONE_WRONG, 0.01, instruction=False))
        self.assertIn("(test split, 3 queries)", text)
        self.assertIn("no query instruction", text)
        self.assertIn("recall@10   1.000", text)
        self.assertIn("no relevant paper in the top 10:   0 of 3", text)
        self.assertNotIn("examples of queries", text)

    def test_instruction_shown_in_settings(self):
        text = "\n".join(report(make_split(), PERFECT, 0.01, instruction=True))
        self.assertIn("with query instruction", text)

    def test_failed_query_is_listed(self):
        run = {"q1": ["a"], "q2": ["b"], "q3": ["x"]}
        text = "\n".join(report(make_split(), run, 0.01, instruction=False))
        self.assertIn("top 10:   1 of 3", text)
        self.assertIn("[q3] a b", text)

    def test_failures_can_be_turned_off(self):
        run = {"q1": ["a"], "q2": ["b"], "q3": ["x"]}
        text = "\n".join(report(make_split(), run, 0.01, instruction=False, failures=0))
        self.assertNotIn("examples of queries", text)


class ComparisonTests(unittest.TestCase):
    def test_instruction_wins_clearly(self):
        split = make_split("train")
        text = "\n".join(comparison_lines(split, ONE_LOST, PERFECT, ONE_WRONG))
        self.assertIn("RESULT: use the query instruction", text)
        self.assertIn("better on 1, worse on 0, equal on 2", text)
        self.assertIn("both engines", text)

    def test_instruction_loses(self):
        text = "\n".join(comparison_lines(make_split("train"), PERFECT, ONE_LOST, ONE_WRONG))
        self.assertIn("RESULT: do not use the instruction", text)

    def test_a_tie_keeps_the_simple_setting(self):
        text = "\n".join(comparison_lines(make_split("train"), PERFECT, PERFECT, ONE_WRONG))
        self.assertIn("RESULT: do not use the instruction", text)

    def test_table_contains_the_numbers(self):
        text = "\n".join(comparison_lines(make_split("train"), ONE_LOST, PERFECT, ONE_WRONG))
        self.assertIn("ndcg@10", text)
        self.assertRegex(text, r"ndcg@10\s+0\.\d{3}\s+1\.000\s+\+0\.\d{3}\s+0\.\d{3}")
        self.assertIn("on the train split (3 queries)", text)


    def test_overlap_uses_the_chosen_setting(self):
        split = make_split("train")
        plain = {"q1": ["a"], "q2": ["x"], "q3": ["c"]}
        bm25 = {"q1": ["a"], "q2": ["x"], "q3": ["x"]}
        won = "\n".join(comparison_lines(split, plain, PERFECT, bm25))
        self.assertRegex(won, r"both engines\s+1 queries")
        self.assertRegex(won, r"only dense\s+2 queries")
        lost = "\n".join(comparison_lines(split, PERFECT, plain, bm25))  # instruction is worse: plain is chosen
        self.assertRegex(lost, r"only dense\s+2 queries")
        tie = "\n".join(comparison_lines(split, plain, plain, bm25))
        self.assertRegex(tie, r"only dense\s+1 queries")
        self.assertRegex(tie, r"neither\s+1 queries")


class CommandTests(unittest.TestCase):
    """Plumbing only: the tiny test model cannot really search, so numbers are not checked here."""

    def make_world(self, folder):
        folder = Path(folder)
        data = folder / "data"
        (data / "qrels").mkdir(parents=True)
        model = folder / "model"
        model.mkdir()
        (model / "model.onnx").write_bytes(TINY_MODEL)
        make_tokenizer().save(str(model / "tokenizer.json"))
        split = make_split()
        with open(data / "corpus.jsonl", "w", encoding="utf-8") as f:
            for doc in split.corpus.values():
                f.write(f'{{"_id": "{doc.doc_id}", "title": "{doc.title}", "text": "{doc.text}"}}\n')
        with open(data / "queries.jsonl", "w", encoding="utf-8") as f:
            for query_id, text in split.queries.items():
                f.write(f'{{"_id": "{query_id}", "text": "{text}"}}\n')
        for name in ("train", "test"):
            with open(data / "qrels" / f"{name}.tsv", "w", encoding="utf-8") as f:
                f.write("query-id\tcorpus-id\tscore\n")
                for query_id, judged in split.qrels.items():
                    for doc_id, grade in judged.items():
                        f.write(f"{query_id}\t{doc_id}\t{grade}\n")
        return data, model

    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_single_run_on_test(self):
        with tempfile.TemporaryDirectory() as folder:
            data, model = self.make_world(folder)
            code, out, err = self.run_cli(["--dir", str(data), "--model-dir", str(model), "--cache-dir", str(Path(folder) / "cache"), "--split", "test"])
        self.assertEqual(code, 0, err)
        self.assertIn("(test split, 3 queries)", out)
        self.assertIn("no query instruction", out)

    def test_instruction_flag(self):
        with tempfile.TemporaryDirectory() as folder:
            data, model = self.make_world(folder)
            code, out, err = self.run_cli(["--dir", str(data), "--model-dir", str(model), "--cache-dir", str(Path(folder) / "cache"), "--instruction"])
        self.assertEqual(code, 0, err)
        self.assertIn("with query instruction", out)

    def test_compare_runs_on_train(self):
        with tempfile.TemporaryDirectory() as folder:
            data, model = self.make_world(folder)
            code, out, err = self.run_cli(["--dir", str(data), "--model-dir", str(model), "--cache-dir", str(Path(folder) / "cache"), "--compare"])
        self.assertEqual(code, 0, err)
        self.assertIn("Choosing the query instruction on the train split", out)
        self.assertIn("RESULT:", out)

    def prefixes_seen(self, extra_args):
        """The query prefix the embedder had each time the engine was run."""
        seen = []
        real = run_dense

        def spy(engine, split):
            seen.append(engine.embedder.query_prefix)
            return real(engine, split)

        with tempfile.TemporaryDirectory() as folder:
            data, model = self.make_world(folder)
            argv = ["--dir", str(data), "--model-dir", str(model), "--cache-dir", str(Path(folder) / "cache")] + extra_args
            with mock.patch("paper_search.evaluate_dense.run_dense", spy):
                code, _, err = self.run_cli(argv)
        self.assertEqual(code, 0, err)
        return seen

    def test_prefix_is_applied_as_asked(self):
        self.assertEqual(self.prefixes_seen([]), [""])
        self.assertEqual(self.prefixes_seen(["--instruction"]), [QUERY_INSTRUCTION])

    def test_compare_runs_without_then_with_the_instruction(self):
        self.assertEqual(self.prefixes_seen(["--compare"]), ["", QUERY_INSTRUCTION])

    def test_compare_refuses_the_test_split(self):
        with tempfile.TemporaryDirectory() as folder:
            data, model = self.make_world(folder)
            code, out, err = self.run_cli(["--dir", str(data), "--model-dir", str(model), "--cache-dir", str(Path(folder) / "cache"), "--compare", "--split", "test"])
        self.assertEqual(code, 1)
        self.assertIn("only runs on the train split", err)
        self.assertNotIn("RESULT", out)

    def test_missing_model_is_a_clean_error(self):
        with tempfile.TemporaryDirectory() as folder:
            data, model = self.make_world(folder)
            code, _, err = self.run_cli(["--dir", str(data), "--model-dir", str(Path(folder) / "nowhere"), "--cache-dir", str(Path(folder) / "cache")])
        self.assertEqual(code, 1)
        self.assertIn("download_model", err)

    def test_missing_data_is_a_clean_error(self):
        with tempfile.TemporaryDirectory() as folder:
            code, _, err = self.run_cli(["--dir", str(Path(folder) / "nowhere"), "--cache-dir", str(Path(folder) / "cache")])
        self.assertEqual(code, 1)
        self.assertIn("ERROR", err)


if __name__ == "__main__":
    unittest.main()