import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from paper_search import search_cli as module
from paper_search.search_cli import main
from tests.world_helpers import make_world


class SearchCommandTests(unittest.TestCase):
    """Dataset (a: statins/cholesterol, b: football, c: 'a b c') and the tiny test model live in a temp folder."""

    def run_cli(self, argv, folder, with_model=True):
        data, model = make_world(folder)
        base = ["--dir", str(data), "--cache-dir", str(Path(folder) / "cache")]
        base += ["--model-dir", str(model if with_model else Path(folder) / "no-model")]
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(base + argv)
        return code, out.getvalue(), err.getvalue()

    # --- bm25 engine ---------------------------------------------------------------------------

    def test_bm25_finds_and_prints_the_matching_paper(self):
        with tempfile.TemporaryDirectory() as folder:
            code, out, _ = self.run_cli(["--engine", "bm25", "lower", "cholesterol"], folder)
        self.assertEqual(code, 0)
        self.assertIn("[a] A", out)
        self.assertNotIn("[b]", out)
        self.assertIn("(bm25)", out)

    def test_bm25_is_stemmed(self):
        # "statin" matches "statins" only if both are stemmed
        with tempfile.TemporaryDirectory() as folder:
            code, out, _ = self.run_cli(["--engine", "bm25", "statin"], folder)
        self.assertEqual(code, 0)
        self.assertIn("[a]", out)

    def test_bm25_needs_no_model(self):
        with tempfile.TemporaryDirectory() as folder:
            code, out, err = self.run_cli(["--engine", "bm25", "cholesterol"], folder, with_model=False)
        self.assertEqual(code, 0, err)
        self.assertIn("[a]", out)

    def test_bm25_no_match_is_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            code, out, _ = self.run_cli(["--engine", "bm25", "zebra"], folder)
        self.assertEqual(code, 0)
        self.assertIn("No paper contains", out)

    def test_bm25_query_with_only_common_words_is_an_error(self):
        with tempfile.TemporaryDirectory() as folder:
            code, _, err = self.run_cli(["--engine", "bm25", "the", "of"], folder)
        self.assertEqual(code, 1)
        self.assertIn("no searchable words", err)

    # --- dense and hybrid ----------------------------------------------------------------------

    def test_dense_and_hybrid_return_results_with_the_model(self):
        for engine in ("dense", "hybrid"):
            with tempfile.TemporaryDirectory() as folder:
                code, out, err = self.run_cli(["--engine", engine, "--top", "3", "cholesterol"], folder)
            self.assertEqual(code, 0, err)
            self.assertIn(f"({engine})", out)
            self.assertRegex(out, r"\n\s*1\. .*\[\w\]")

    def test_common_words_only_is_fine_for_dense_and_hybrid(self):
        # only keyword search needs searchable words; meaning-based search can still embed the text
        for engine in ("dense", "hybrid"):
            with tempfile.TemporaryDirectory() as folder:
                code, out, err = self.run_cli(["--engine", engine, "the", "of"], folder)
            self.assertEqual(code, 0, (engine, err))
            self.assertIn(f"({engine})", out)

    def test_missing_model_is_a_clean_error_for_dense_and_hybrid(self):
        for engine in ("dense", "hybrid"):
            with tempfile.TemporaryDirectory() as folder:
                code, out, err = self.run_cli(["--engine", engine, "cholesterol"], folder, with_model=False)
            self.assertEqual(code, 1, engine)
            self.assertIn("download_model", err)
            self.assertEqual(out, "")

    def test_hybrid_is_the_default_engine(self):
        with tempfile.TemporaryDirectory() as folder:
            code, out, err = self.run_cli(["cholesterol"], folder)
        self.assertEqual(code, 0, err)
        self.assertIn("(hybrid)", out)

    def test_hybrid_uses_the_fixed_chosen_settings(self):
        seen = {}
        real = module.HybridSearcher

        def spy(bm25, dense, **settings):
            seen.update(settings)
            seen["bm25_tokenizer"] = bm25.index.tokenizer
            return real(bm25, dense, **settings)

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(module, "HybridSearcher", spy):
            code, _, err = self.run_cli(["cholesterol"], folder)
        self.assertEqual(code, 0, err)
        self.assertEqual(
            {key: seen[key] for key in ("k", "bm25_weight", "dense_weight")},
            {"k": 20, "bm25_weight": 1, "dense_weight": 2},
        )
        self.assertIs(seen["bm25_tokenizer"], module.tokenize_stemmed)

    def test_dense_runs_without_the_query_instruction(self):
        seen = {}
        real = module.Embedder.from_directory

        def spy(model_dir, **options):
            seen.update(options)
            return real(model_dir, **options)

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(module.Embedder, "from_directory", spy):
            code, _, err = self.run_cli(["--engine", "dense", "cholesterol"], folder)
        self.assertEqual(code, 0, err)
        self.assertEqual(seen, {"query_prefix": ""})

    # --- arguments and data errors -------------------------------------------------------------

    def test_unknown_engine_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                self.run_cli(["--engine", "magic", "cholesterol"], folder)

    def test_blank_query_is_an_error(self):
        with tempfile.TemporaryDirectory() as folder:
            code, _, err = self.run_cli(["   "], folder)
        self.assertEqual(code, 1)
        self.assertIn("empty", err)

    def test_missing_data_is_a_clean_error(self):
        with tempfile.TemporaryDirectory() as folder:
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = main(["--dir", str(Path(folder) / "nope"), "--engine", "bm25", "cell"])
        self.assertEqual(code, 1)
        self.assertIn("ERROR", err.getvalue())

    def test_bad_top_is_an_error(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = main(["--top", "0", "cell"])
        self.assertEqual(code, 1)
        self.assertIn("--top", err.getvalue())

    def test_long_titles_are_shortened(self):
        from paper_search.data import Document

        corpus = {"a": Document("a", "T" * 200, "cholesterol")}
        with mock.patch.object(module, "load_split", lambda d, s: type("S", (), {"corpus": corpus})()):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = main(["--engine", "bm25", "cholesterol"])
        self.assertEqual(code, 0)
        self.assertIn("T" * 87 + "...", out.getvalue())
        self.assertNotIn("T" * 88, out.getvalue())


if __name__ == "__main__":
    unittest.main()