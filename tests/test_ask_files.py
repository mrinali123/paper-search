import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from paper_search import ask_files as module
from paper_search.llm import LlmError, LlmReply, MissingKeyError
from paper_search.embedder import ModelNotFoundError
from paper_search.rag_prompt import NO_ANSWER
from paper_search.upload_check import MAX_FILE_BYTES, MAX_FILES
from tests.fake_embedder import FakeEmbedder
from tests.pdf_files import make_pdf

COOKING = "Boil the pasta in salted water for ten minutes. Drain it and add tomato sauce."
SPACE = "The telescope observed a distant galaxy. Its light took billions of years to arrive."


class FakeLlm:
    def __init__(self, text="Boil the pasta in salted water for ten minutes [1]."):
        self.text = text
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return LlmReply(self.text, False)


def run(args, llm=None, embedder=None):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = module.main(args, llm=llm, embedder=embedder or FakeEmbedder())
    return code, out.getvalue(), err.getvalue()


class AskFilesTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)

    def write(self, name, content):
        path = self.root / name
        path.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
        return str(path)

    def test_a_question_about_two_files(self):
        a, b = self.write("cooking.txt", COOKING), self.write("space.md", SPACE)
        llm = FakeLlm()
        code, out, err = run([a, b, "-q", "How long do I boil the pasta?"], llm)
        self.assertEqual(code, 0, err)
        self.assertIn("Question: How long do I boil the pasta?", out)
        self.assertIn("Boil the pasta in salted water for ten minutes [1].", out)
        self.assertIn("[1] [1.1] cooking.txt", out)
        self.assertIn("Citation check: passed", out)
        self.assertIn("Searched 2 passages from 2 files.", out)
        self.assertIn("Files: 1 = cooking.txt, 2 = space.md", out)
        self.assertIn("Note: your files were read into memory only. Only the passages listed above (not the whole files) "
                      "were sent to Google Gemini.", out)
        self.assertNotIn("strict", out)
        self.assertEqual(len(llm.prompts), 1)

    def test_the_question_is_cleaned_before_it_is_used(self):
        a = self.write("a.txt", COOKING)
        llm = FakeLlm()
        code, out, _ = run([a, "-q", "  How   long\n to boil   pasta?  "], llm)
        self.assertIn("Question: How long to boil pasta?", out)
        self.assertIn("How long to boil pasta?", llm.prompts[0])
        self.assertNotIn("How   long", llm.prompts[0])

    def test_a_pdf_works_end_to_end(self):
        pdf = self.write("recipe.pdf", make_pdf([COOKING]))
        code, out, err = run([pdf, "-q", "pasta"], FakeLlm())
        self.assertEqual(code, 0, err)
        self.assertIn("[1] [1.1] recipe.pdf", out)

    def test_exact_repeats_are_reported(self):
        a, b = self.write("a.txt", COOKING), self.write("b.txt", COOKING)
        code, out, _ = run([a, b, "-q", "pasta"], FakeLlm())
        self.assertEqual(code, 0)
        self.assertIn("Searched 1 passage from 2 files (1 exact repeat skipped).", out)
        c = self.write("c.txt", COOKING)
        code, out, _ = run([a, b, c, "-q", "pasta"], FakeLlm())
        self.assertIn("Searched 1 passage from 3 files (2 exact repeats skipped).", out)

    def test_a_flagged_answer_gets_the_strictness_note(self):
        a = self.write("a.txt", COOKING)
        code, out, _ = run([a, "-q", "pasta"], FakeLlm("Cooking noodles takes roughly a quarter hour [1]."))
        self.assertEqual(code, 0)
        self.assertIn("problem", out)
        self.assertIn("citation check is strict", out)

    def test_a_refusal_from_the_llm_is_shown(self):
        a = self.write("a.txt", COOKING)
        code, out, _ = run([a, "-q", "pasta"], FakeLlm(NO_ANSWER))
        self.assertEqual(code, 0)
        self.assertIn("do not contain the answer", out)
        self.assertNotIn("strict", out)

    def test_top_limits_the_passages_sent(self):
        a = self.write("a.txt", "\n\n".join(f"Paragraph {i} about topic{i} " + ("filler%d " % i) * 150 for i in range(6)))
        llm = FakeLlm("Something [1].")
        run([a, "-q", "topic3", "--top", "2"], llm)
        self.assertEqual(llm.prompts[0].count("<source number="), 2)

    def test_nothing_is_written_to_disk(self):
        a = self.write("a.txt", COOKING)
        before = sorted(os.listdir(self.root))
        old = os.getcwd()
        os.chdir(self.root)
        try:
            run([a, "-q", "pasta"], FakeLlm())
        finally:
            os.chdir(old)
        self.assertEqual(sorted(os.listdir(self.root)), before)

    def assert_fails_early(self, args, text, llm=None):
        llm = llm or FakeLlm()
        built = mock.Mock()
        with mock.patch.object(module, "build_upload_index", built):
            code, out, err = run(args, llm)
        self.assertEqual((code, out), (1, ""))
        self.assertIn("ERROR:", err)
        self.assertIn(text, err)
        self.assertEqual(llm.prompts, [])
        built.assert_not_called()
        self.assertNotIn("Traceback", err)

    def test_mistakes_fail_before_anything_slow(self):
        good = self.write("a.txt", COOKING)
        self.assert_fails_early([good, "-q", "   "], "empty")
        self.assert_fails_early([good, "-q", "x" * 1001], "longer than")
        self.assert_fails_early([good, "-q", "ok", "--top", "0"], "--top")
        self.assert_fails_early([good, "-q", "ok", "--top", "9"], "--top")
        self.assert_fails_early([str(self.root / "missing.txt"), "-q", "ok"], "not a file")
        self.assert_fails_early([str(self.root), "-q", "ok"], "not a file")
        self.assert_fails_early([self.write("a.exe", b"MZ"), "-q", "ok"], "not allowed")
        self.assert_fails_early([self.write("e.txt", b""), "-q", "ok"], "empty")
        self.assert_fails_early([self.write("b.txt", b"\x00\x01binary"), "-q", "ok"], "binary")
        self.assert_fails_early([self.write("s.pdf", make_pdf([""])), "-q", "ok"], "no readable text")

    def test_too_many_files_is_refused_before_any_is_read(self):
        paths = [str(self.root / f"nothing{i}.txt") for i in range(MAX_FILES + 1)]
        self.assert_fails_early(paths + ["-q", "ok"], "too many files")

    def test_a_bad_file_says_which_one(self):
        self.assert_fails_early([self.write("a.txt", COOKING), self.write("b.exe", b"x"), "-q", "ok"], "File 2:")

    def test_only_the_size_limit_plus_one_byte_is_read_from_a_huge_file(self):
        path = self.write("big.txt", b"a " * (MAX_FILE_BYTES // 2 + 10))
        reads = []
        real_open = Path.open

        def spy(self_, *args, **kwargs):
            handle = real_open(self_, *args, **kwargs)
            original = handle.read
            handle.read = lambda n=-1: (reads.append(n), original(n))[1]
            return handle

        with mock.patch.object(Path, "open", spy):
            self.assert_fails_early([path, "-q", "ok"], "too large")
        self.assertEqual(reads, [MAX_FILE_BYTES + 1])

    def test_a_missing_key_stops_everything(self):
        a = self.write("a.txt", COOKING)
        err = io.StringIO()
        with mock.patch.object(module, "make_client", side_effect=MissingKeyError("no key")), \
             mock.patch.object(module, "read_files") as read, contextlib.redirect_stderr(err):
            code = module.main([a, "-q", "pasta"], embedder=FakeEmbedder())
        self.assertEqual(code, 1)
        self.assertIn("ERROR: no key", err.getvalue())
        read.assert_not_called()

    def test_a_missing_model_is_a_clean_error(self):
        a = self.write("a.txt", COOKING)
        err = io.StringIO()
        with mock.patch.object(module.Embedder, "from_directory", side_effect=ModelNotFoundError("no model here")), \
             contextlib.redirect_stderr(err):
            code = module.main([a, "-q", "pasta"], llm=FakeLlm())
        self.assertEqual(code, 1)
        self.assertIn("ERROR: no model here", err.getvalue())

    def test_the_model_is_loaded_with_no_query_prefix_from_the_given_folder(self):
        a = self.write("a.txt", COOKING)
        with mock.patch.object(module.Embedder, "from_directory", return_value=FakeEmbedder()) as load, \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(module.main([a, "-q", "pasta", "--model-dir", "somewhere"], llm=FakeLlm()), 0)
        load.assert_called_once_with("somewhere", query_prefix="")

    def test_an_llm_error_is_a_clean_error(self):
        a = self.write("a.txt", COOKING)

        class Down:
            def generate(self, prompt):
                raise LlmError("the LLM is down")
        code, out, err = run([a, "-q", "pasta"], Down())
        self.assertEqual((code, out), (1, ""))
        self.assertIn("ERROR: the LLM is down", err)

    def test_too_many_passages_is_a_clean_error(self):
        a = self.write("a.txt", COOKING + "\n\n" + SPACE * 40)
        with mock.patch("paper_search.upload_index.MAX_CHUNKS", 0):
            code, out, err = run([a, "-q", "pasta"], FakeLlm())
        self.assertEqual(code, 1)
        self.assertIn("too many passages", err)

    def test_progress_goes_to_the_error_stream_not_the_answer(self):
        a = self.write("a.txt", COOKING)
        code, out, err = run([a, "-q", "pasta"], FakeLlm())
        self.assertIn("Embedding passages: 1/1", err)
        self.assertNotIn("Embedding passages", out)

    def test_question_is_required(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            module.main([self.write("a.txt", COOKING)], llm=FakeLlm(), embedder=FakeEmbedder())

    def test_a_question_that_matches_nothing_sends_nothing_to_the_llm(self):
        a = self.write("a.txt", COOKING)
        llm = FakeLlm()
        with mock.patch("paper_search.upload_index.HybridSearcher.search", return_value=[]):
            code, out, _ = run([a, "-q", "pasta"], llm)
        self.assertEqual(code, 0)
        self.assertIn("nothing was sent to the LLM", out)
        self.assertEqual(llm.prompts, [])


class ReadFilesTests(unittest.TestCase):
    def test_a_directory_name_is_the_file_name_shown(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "my notes.txt"
            path.write_text("Hello there friend", encoding="utf-8")
            self.assertEqual([u.name for u in module.read_files([str(path)])], ["my notes.txt"])

    def test_the_file_limit(self):
        with self.assertRaisesRegex(ValueError, "Too many files"):
            module.read_files(["x"] * (MAX_FILES + 1))


if __name__ == "__main__":
    unittest.main()