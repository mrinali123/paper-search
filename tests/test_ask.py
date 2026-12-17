import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from paper_search import ask as module
from paper_search.ask import format_answer, main
from paper_search.checked_answer import CheckedAnswer
from paper_search.citations import check_citations
from paper_search.llm import LlmError, LlmReply, MissingKeyError
from paper_search.rag import RagAnswer
from paper_search.rag_prompt import NO_ANSWER, Passage
from tests.world_helpers import make_world


class FakeLlm:
    def __init__(self, text="Statins lower cholesterol [1].", truncated=False, error=None):
        self.text, self.truncated, self.error, self.prompts = text, truncated, error, []

    def generate(self, prompt):
        self.prompts.append(prompt)
        if self.error:
            raise self.error
        return LlmReply(self.text, self.truncated)


class AskCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.data, self.model = make_world(self.root)

    def run_cli(self, *argv, llm=None, data=None):
        base = ["--dir", str(data or self.data), "--model-dir", str(self.model), "--cache-dir", str(self.root / "cache")]
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(base + list(argv), llm=llm)
        return code, out.getvalue(), err.getvalue()


class CommandTests(AskCase):
    def test_a_full_run(self):
        llm = FakeLlm()
        code, out, err = self.run_cli("--engine", "bm25", "What", "lowers", "cholesterol?", llm=llm)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("Question: What lowers cholesterol?", out)
        self.assertIn("Answer:\nStatins lower cholesterol [1].", out)
        self.assertIn("Sources:\n[1] [a] A", out)
        self.assertIn("sent to Google Gemini", out)
        self.assertNotIn("not verified yet", out)
        self.assertIn("Citation check: passed", out)
        self.assertIn("compares words, not meaning", out)
        self.assertEqual(len(llm.prompts), 1)
        self.assertIn("What lowers cholesterol?", llm.prompts[0])
        self.assertIn("statins lower cholesterol", llm.prompts[0])

    def test_hybrid_is_the_default_engine_and_works_with_the_model(self):
        llm = FakeLlm()
        code, out, err = self.run_cli("cholesterol", llm=llm)
        self.assertEqual(code, 0, err)
        self.assertRegex(out, r"Sources:\n\[1\] \[\w\] ")

    def test_top_limits_the_number_of_sources(self):
        llm = FakeLlm()
        code, out, err = self.run_cli("--top", "1", "cholesterol", llm=llm)
        self.assertEqual(code, 0, err)
        self.assertIn("[1] [", out)
        self.assertNotIn("[2] [", out)
        self.assertNotIn('number="2"', llm.prompts[0])

    def test_the_default_number_of_sources_is_five_and_eight_is_allowed(self):
        seen = []
        real = module.answer_and_check
        with mock.patch.object(module, "answer_and_check", lambda *a, **kw: seen.append(kw["max_passages"]) or real(*a, **kw)):
            self.assertEqual(self.run_cli("--engine", "bm25", "cholesterol", llm=FakeLlm())[0], 0)
            self.assertEqual(self.run_cli("--top", "8", "--engine", "bm25", "cholesterol", llm=FakeLlm())[0], 0)
        self.assertEqual(seen, [5, 8])

    def test_nothing_found_does_not_call_the_llm(self):
        llm = FakeLlm()
        code, out, err = self.run_cli("--engine", "bm25", "zebra", llm=llm)
        self.assertEqual((code, llm.prompts), (0, []))
        self.assertIn(NO_ANSWER, out)
        self.assertIn("nothing was sent to the LLM", out)
        self.assertNotIn("sent to Google", out)
        self.assertNotIn("Sources:", out)
        self.assertNotIn("Citation check", out)

    def test_a_refusal_and_a_cut_off_answer_are_noted(self):
        _, out, _ = self.run_cli("--engine", "bm25", "cholesterol", llm=FakeLlm(NO_ANSWER))
        self.assertIn("do not contain the answer", out)
        self.assertNotIn("Citation check", out)
        self.assertNotIn("compares words", out)
        _, out, _ = self.run_cli("--engine", "bm25", "cholesterol", llm=FakeLlm(truncated=True))
        self.assertIn("may be cut off", out)
        _, out, _ = self.run_cli("--engine", "bm25", "cholesterol", llm=FakeLlm())
        self.assertNotIn("do not contain the answer", out)
        self.assertNotIn("may be cut off", out)

    def test_flagged_sentences_are_listed_with_their_reasons(self):
        text = "Statins lower cholesterol [1]. Zebras gallop wildly [1]. Statins lower cholesterol. Statins lower cholesterol [9]."
        code, out, err = self.run_cli("--engine", "bm25", "cholesterol", llm=FakeLlm(text))
        self.assertEqual((code, err), (0, ""))
        self.assertIn("Citation check: 3 problems found", out)
        self.assertIn("- the cited sources contain only 0% of its words (the check needs 80%): Zebras gallop wildly [1].", out)
        self.assertIn("- no citation: Statins lower cholesterol.", out)
        self.assertIn("- cites a source number that does not exist: Statins lower cholesterol [9].", out)
        self.assertNotIn("Citation check: passed", out)
        self.assertIn("compares words, not meaning", out)

    def test_one_problem_is_not_called_problems(self):
        _, out, _ = self.run_cli("--engine", "bm25", "cholesterol", llm=FakeLlm("Zebras gallop wildly [1]."))
        self.assertIn("Citation check: 1 problem found", out)

    def test_the_check_comes_after_the_sources_and_before_the_notes(self):
        _, out, _ = self.run_cli("--engine", "bm25", "cholesterol", llm=FakeLlm("Zebras gallop wildly [1]."))
        self.assertLess(out.index("Sources:"), out.index("Citation check"))
        self.assertLess(out.index("Citation check"), out.index("sent to Google Gemini"))

    def test_an_llm_error_is_a_clean_error(self):
        code, out, err = self.run_cli("--engine", "bm25", "cholesterol", llm=FakeLlm(error=LlmError("the key was rejected")))
        self.assertEqual((code, out), (1, ""))
        self.assertIn("ERROR: the key was rejected", err)

    def test_unusual_characters_do_not_crash_a_console_that_cannot_show_them(self):
        raw = io.BytesIO()
        console = io.TextIOWrapper(raw, encoding="ascii", errors="strict", write_through=True)
        base = ["--dir", str(self.data), "--model-dir", str(self.model), "--cache-dir", str(self.root / "cache"),
                "--engine", "bm25", "cholesterol"]
        with contextlib.redirect_stdout(console), contextlib.redirect_stderr(io.StringIO()):
            code = main(base, llm=FakeLlm("PGE2 \u2265 5 \u2013 done [1]."))
        self.assertEqual(code, 0)
        self.assertIn(b"PGE2 ? 5 ? done [1].", raw.getvalue())


class CheckedFirstTests(AskCase):
    """Bad input must fail before the dataset is opened or any key is looked up."""

    def broken_dir(self):
        return self.root / "nowhere"

    def test_bad_questions(self):
        for argv in (["   "], ["x" * 1001]):
            code, out, err = self.run_cli(*argv, llm=FakeLlm(), data=self.broken_dir())
            self.assertEqual((code, out), (1, ""))
            self.assertIn("ERROR", err)
            self.assertNotIn("missing file", err)

    def test_bad_top(self):
        for top in ("0", "-1", "9"):
            code, out, err = self.run_cli("--top", top, "q", llm=FakeLlm(), data=self.broken_dir())
            self.assertEqual((code, out), (1, ""), top)
            self.assertIn("--top must be from 1 to 8", err)

    def test_a_missing_key_stops_before_the_dataset_is_read(self):
        with mock.patch.object(module, "make_client", side_effect=MissingKeyError("GEMINI_API_KEY is not set")) as made, \
                mock.patch.object(module, "load_split", side_effect=AssertionError("dataset must not be read")):
            code, out, err = self.run_cli("cholesterol", data=self.broken_dir())
        self.assertEqual((code, out), (1, ""))
        self.assertIn("ERROR: GEMINI_API_KEY is not set", err)
        made.assert_called_once()

    def test_the_real_client_is_made_only_when_none_is_given(self):
        fake = FakeLlm()
        with mock.patch.object(module, "make_client", return_value=fake) as made:
            code, _, err = self.run_cli("--engine", "bm25", "cholesterol")
        self.assertEqual((code, made.call_count, len(fake.prompts)), (0, 1, 1), err)
        with mock.patch.object(module, "make_client", side_effect=AssertionError("not needed")):
            self.assertEqual(self.run_cli("--engine", "bm25", "cholesterol", llm=FakeLlm())[0], 0)

    def test_a_missing_dataset_or_model_is_a_clean_error(self):
        code, out, err = self.run_cli("cholesterol", llm=FakeLlm(), data=self.broken_dir())
        self.assertEqual((code, out), (1, ""))
        self.assertIn("ERROR", err)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(["--dir", str(self.data), "--model-dir", str(self.root / "no-model"),
                         "--cache-dir", str(self.root / "cache"), "cholesterol"], llm=FakeLlm())
        self.assertEqual((code, out.getvalue()), (1, ""))
        self.assertIn("ERROR", err.getvalue())

    def test_abbreviated_options_are_refused(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(["--to", "3", "q"], llm=FakeLlm())


class FormatTests(unittest.TestCase):
    def checked(self, text="Title one [1].", **changes):
        passages = changes.pop("passages", (Passage(1, "d1", "Title one", "x"),))
        fields = dict(question="Q?", text=text, passages=passages, refused=False, truncated=False, llm_called=True)
        fields.update(changes)
        answer = RagAnswer(**fields)
        return CheckedAnswer(answer, check_citations(answer.text, answer.passages))

    def test_layout(self):
        text = format_answer(self.checked())
        self.assertTrue(text.startswith("Question: Q?\n\nAnswer:\nTitle one [1].\n\nSources:\n[1] [d1] Title one\n\n"))

    def test_long_titles_are_cut(self):
        text = format_answer(self.checked(passages=(Passage(1, "d1", "T" * 200, "x"),)))
        self.assertIn("[1] [d1] " + "T" * 87 + "...\n", text)

    def test_a_title_of_exactly_the_width_is_not_cut(self):
        text = format_answer(self.checked(passages=(Passage(1, "d1", "T" * 90, "x"),)))
        self.assertIn("[1] [d1] " + "T" * 90 + "\n", text)

    def test_the_standing_notes_appear_only_when_the_llm_was_called(self):
        self.assertIn("sent to Google Gemini", format_answer(self.checked()))
        text = format_answer(self.checked(NO_ANSWER, passages=(), llm_called=False, refused=True))
        self.assertNotIn("Google", text)
        self.assertNotIn("Sources:", text)
        self.assertNotIn("Citation check", text)
        self.assertIn("nothing was sent to the LLM", text)

    def test_a_passed_check_says_so_with_the_threshold_of_the_report(self):
        text = format_answer(self.checked())
        self.assertIn("Citation check: passed (every claim cites a listed source holding at least 80% of its words).", text)
        self.assertNotIn("problem", text)

    def test_a_weak_sentence_shows_its_support_as_a_whole_percent(self):
        passages = (Passage(1, "d1", "Aspirin", "Aspirin lowers PGE2 in cells"),)
        text = format_answer(self.checked("Aspirin lowers insulin in blood glucose [1].", passages=passages))
        self.assertIn("- the cited sources contain only 40% of its words (the check needs 80%): "
                      "Aspirin lowers insulin in blood glucose [1].", text)

    def test_a_sentence_with_two_problems_is_listed_twice(self):
        text = format_answer(self.checked("Zebras gallop wildly [9][1]."))
        self.assertIn("Citation check: 2 problems found", text)
        self.assertIn("- cites a source number that does not exist: Zebras gallop wildly [9][1].", text)
        self.assertIn("- the cited sources contain only 0% of its words (the check needs 80%): Zebras gallop wildly [9][1].", text)

    def test_a_refusal_has_no_check_lines_and_no_words_note(self):
        text = format_answer(self.checked(NO_ANSWER, refused=True))
        self.assertIn("do not contain the answer", text)
        self.assertNotIn("Citation check", text)
        self.assertNotIn("compares words", text)

    def test_output_is_plain_ascii_apart_from_the_answer_and_titles(self):
        format_answer(self.checked("plain", passages=())).encode("ascii")


if __name__ == "__main__":
    unittest.main()