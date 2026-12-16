import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from paper_search import results as module
from paper_search.results import (
    COMPARISONS,
    SYSTEMS,
    format_p,
    main,
    report_lines,
    verdict,
)
from paper_search.significance import Comparison
from tests.world_helpers import make_split, make_world

# q1 is answered perfectly by every system except plain BM25, q3 only by hybrid
RUNS = {
    "BM25 (plain)": {"q1": ["x"], "q2": ["b", "a", "c"], "q3": ["x"]},
    "BM25 (stemmed)": {"q1": ["a", "b", "c"], "q2": ["b", "a", "c"], "q3": ["x"]},
    "dense": {"q1": ["a", "b", "c"], "q2": ["b", "a", "c"], "q3": ["a", "c", "b"]},
    "hybrid": {"q1": ["a", "b", "c"], "q2": ["b", "a", "c"], "q3": ["c", "a", "b"]},
}


def clear(low, high):
    return Comparison(0.5, 0.6, 0.1, low, high, 0.01, 10, 1, 5)


class SmallHelperTests(unittest.TestCase):
    def test_format_p(self):
        self.assertEqual(format_p(0.0002), "<0.001")
        self.assertEqual(format_p(0.0123), "0.012")
        self.assertEqual(format_p(1.0), "1.000")

    def test_verdict_needs_both_the_interval_and_the_corrected_p(self):
        self.assertEqual(verdict(clear(0.01, 0.05), 0.01), "clear")
        self.assertEqual(verdict(clear(-0.01, 0.05), 0.01), "not clear")   # interval includes 0
        self.assertEqual(verdict(clear(0.01, 0.05), 0.20), "not clear")    # p too large
        self.assertEqual(verdict(clear(-0.05, -0.01), 0.01), "clear")      # a clear LOSS is also a clear difference

    def test_every_comparison_names_known_systems(self):
        for system, baseline in COMPARISONS:
            self.assertIn(system, SYSTEMS)
            self.assertIn(baseline, SYSTEMS)


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.lines = report_lines(make_split("test"), RUNS, resamples=500)
        self.text = "\n".join(self.lines)

    def test_header_and_every_system_is_listed(self):
        self.assertIn("(test split, 3 queries)", self.text)
        for name in SYSTEMS:
            self.assertRegex(self.text, rf"\| {name.replace('(', r'\(').replace(')', r'\)')} \| \d\.\d{{3}} \|")

    def test_table_values(self):
        # dense nDCG@10: (1 + 1 + 1/log2(3)) / 3 = 0.877 ; hybrid is perfect
        self.assertIn("| hybrid | 1.000 |", self.text)
        self.assertIn("| dense | 0.877 |", self.text)

    def test_comparison_rows_and_direction(self):
        # hybrid vs dense: better only on q3 -> 1 / 0 / 2 ; difference = 1 - 0.877 = +0.123
        self.assertRegex(self.text, r"\| hybrid vs dense \| \+0\.123 \|.*\| 1 / 0 / 2 \|")
        # dense vs stemmed BM25: better on q3 only
        self.assertRegex(self.text, r"\| dense vs BM25 \(stemmed\) \|.*\| 1 / 0 / 2 \|")

    def test_published_reference_lines_use_our_numbers(self):
        self.assertIn("Plain BM25: published 0.665 (BEIR paper); ours 0.333.", self.text)
        self.assertIn("published 0.713 (model card, MTEB); ours 0.877 with no query instruction", self.text)

    def test_credit_and_license(self):
        self.assertIn("Wadden et al.", self.text)
        self.assertIn("CC BY-NC 2.0", self.text)
        self.assertIn("not included in this repository", self.text)

    def test_the_chosen_settings_are_stated(self):
        self.assertIn("k=20, BM25 weight 1, dense weight 2", self.text)

    def test_resamples_and_seed_reach_every_interval(self):
        calls = []
        real = module.bootstrap_ci

        def spy(values, resamples=0, seed=None, **kw):
            calls.append((resamples, seed))
            return real(values, resamples, seed, **kw)

        with mock.patch.object(module, "bootstrap_ci", spy):
            report_lines(make_split("test"), RUNS, resamples=500, seed=11)
        self.assertEqual(calls, [(500, 11)] * len(SYSTEMS))

    def test_the_report_is_reproducible(self):
        again = report_lines(make_split("test"), RUNS, resamples=500)
        self.assertEqual(self.lines, again)


class SettingsAreFixedTests(unittest.TestCase):
    def test_chosen_settings(self):
        self.assertEqual((module.HYBRID_K, module.HYBRID_DENSE_WEIGHT, module.HYBRID_BM25_WEIGHT), (20, 2, 1))

    def test_command_line_cannot_change_them(self):
        for flag in (["--k", "5"], ["--dense-weight", "3"], ["--split", "train"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(flag)


class CommandTests(unittest.TestCase):
    """Plumbing only: the tiny test model cannot really search."""

    def run_cli(self, folder, output=None, extra=()):
        data, model = make_world(folder)
        output = output or Path(folder) / "out" / "results.md"
        argv = [
            "--dir", str(data), "--model-dir", str(model),
            "--cache-dir", str(Path(folder) / "cache"), "--output", str(output), *extra,
        ]
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue(), Path(output)

    def test_writes_the_file_and_prints_it(self):
        with tempfile.TemporaryDirectory() as folder:
            code, out, err, output = self.run_cli(folder)
            self.assertEqual(code, 0, err)
            self.assertTrue(output.is_file())  # the missing "out" folder was created
            text = output.read_text(encoding="utf-8")
            self.assertIn("(test split, 3 queries)", text)
            self.assertIn(text, out)
            self.assertIn(f"written to {output}", out)

    def test_two_runs_give_identical_files(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            _, _, _, a = self.run_cli(first)
            _, _, _, b = self.run_cli(second)
            self.assertEqual(a.read_text(encoding="utf-8"), b.read_text(encoding="utf-8"))

    def test_runs_on_the_test_split_with_the_chosen_setups(self):
        seen = {}
        real = module.engine_runs

        def spy(split, embedder, cache_dir):
            seen["split"] = split.name
            result = real(split, embedder, cache_dir)
            seen["prefix"] = embedder.query_prefix
            return result

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(module, "engine_runs", spy):
            code, _, err, _ = self.run_cli(folder)
        self.assertEqual(code, 0, err)
        self.assertEqual(seen, {"split": "test", "prefix": ""})

    def test_hybrid_uses_the_fixed_fusion_settings(self):
        seen = {}
        real = module.fuse_runs

        def spy(rankings, weights, k, top_k):
            seen.update(weights=list(weights), k=k)
            return real(rankings, weights, k, top_k)

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(module, "fuse_runs", spy):
            code, _, err, _ = self.run_cli(folder)
        self.assertEqual(code, 0, err)
        self.assertEqual(seen, {"weights": [1, 2], "k": 20})

    def test_plain_bm25_row_really_is_unstemmed(self):
        """Mutation guard: the plain row must use the default tokenizer, the stemmed row the stemmer."""
        from paper_search.data import Document, Split
        from paper_search.tokenizer import tokenize_stemmed

        corpus = {"a": Document("a", "", "cats"), "b": Document("b", "", "dogs")}
        split = Split("test", corpus, {"q": "cat"}, {"q": {"a": 1}})
        seen = {}
        real = module.InvertedIndex.build

        def spy(corpus, tokenizer=None):
            seen["tokenizer"] = tokenizer
            return real(corpus) if tokenizer is None else real(corpus, tokenizer=tokenizer)

        class FakeEmbedder:
            query_prefix = "x"

        stemmed = {"q": ["a", "b"]}
        dense = {"q": ["b", "a"]}
        with mock.patch.object(module, "engine_runs", lambda s, e, c: (stemmed, dense)), \
                mock.patch.object(module.InvertedIndex, "build", staticmethod(spy)):
            runs = module.build_runs(split, FakeEmbedder(), "unused")
        self.assertIsNone(seen["tokenizer"])            # plain index: default tokenizer
        self.assertEqual(runs["BM25 (plain)"], {"q": []})  # "cat" does not match "cats" without stemming
        self.assertEqual(runs["BM25 (stemmed)"], stemmed)
        self.assertEqual(runs["dense"], dense)
        self.assertNotEqual(tokenize_stemmed("cats"), ["cats"])

    def test_missing_dataset_is_a_clean_error(self):
        with tempfile.TemporaryDirectory() as folder:
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = main(["--dir", str(Path(folder) / "nope"), "--output", str(Path(folder) / "o.md")])
            self.assertEqual(code, 1)
            self.assertIn("ERROR", err.getvalue())

    def test_unwritable_output_is_a_clean_error(self):
        with tempfile.TemporaryDirectory() as folder:
            blocker = Path(folder) / "file"
            blocker.write_text("x")
            code, _, err, _ = self.run_cli(folder, output=blocker / "results.md")  # parent is a file
            self.assertEqual(code, 1)
            self.assertIn("could not write", err)


if __name__ == "__main__":
    unittest.main()