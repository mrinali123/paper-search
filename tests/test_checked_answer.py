import unittest

from paper_search.checked_answer import CheckedAnswer, answer_and_check
from paper_search.citations import INVALID, SUPPORT_THRESHOLD, UNCITED, WEAK, check_citations
from paper_search.data import Document
from paper_search.llm import LlmError, LlmReply
from paper_search.rag import answer_question
from paper_search.rag_prompt import NO_ANSWER

CORPUS = {
    "d1": Document("d1", "Aspirin", "Aspirin lowers PGE2 in cells."),
    "d2": Document("d2", "Statins", "Statins reduce cholesterol in blood."),
}


class FakeEngine:
    def __init__(self, results):
        self.results, self.calls = results, []

    def search(self, query, top_k):
        self.calls.append((query, top_k))
        return self.results[:top_k]


class FakeLlm:
    def __init__(self, text="Aspirin lowers PGE2 in cells [1].", error=None):
        self.text, self.error, self.calls = text, error, 0

    def generate(self, prompt):
        self.calls += 1
        if self.error:
            raise self.error
        return LlmReply(self.text, False)


ENGINE_RESULTS = [("d1", 0.9), ("d2", 0.5)]


def run(text, results=ENGINE_RESULTS, **kw):
    return answer_and_check("What does aspirin do?", FakeEngine(results), CORPUS, FakeLlm(text), **kw)


class AnswerAndCheckTests(unittest.TestCase):
    def test_a_good_answer_passes(self):
        checked = run("Aspirin lowers PGE2 in cells [1].")
        self.assertIsInstance(checked, CheckedAnswer)
        self.assertTrue(checked.report.checked)
        self.assertTrue(checked.report.ok)
        self.assertEqual(checked.report.problems, [])
        self.assertEqual(checked.answer.text, "Aspirin lowers PGE2 in cells [1].")

    def test_the_answer_is_the_one_answer_question_gives(self):
        engine, llm = FakeEngine(ENGINE_RESULTS), FakeLlm()
        checked = answer_and_check("What does aspirin do?", engine, CORPUS, llm)
        self.assertEqual(checked.answer, answer_question("What does aspirin do?", FakeEngine(ENGINE_RESULTS), CORPUS, FakeLlm()))
        self.assertEqual(llm.calls, 1)

    def test_the_report_is_the_checker_applied_to_that_answer(self):
        checked = run("Aspirin lowers PGE2 in cells [1]. Statins reduce cholesterol in blood [1].")
        self.assertEqual(checked.report, check_citations(checked.answer.text, checked.answer.passages))

    def test_a_citation_of_the_wrong_source_is_flagged(self):
        checked = run("Aspirin lowers PGE2 in cells [2].")
        self.assertFalse(checked.report.ok)
        self.assertEqual(checked.report.problems, [("Aspirin lowers PGE2 in cells [2].", WEAK)])

    def test_missing_and_fake_citations_are_flagged(self):
        checked = run("Aspirin lowers PGE2 in cells. Aspirin lowers PGE2 in cells [7].")
        self.assertEqual([code for _, code in checked.report.problems], [UNCITED, INVALID])

    def test_the_numbers_checked_are_those_of_the_sources_given(self):
        checked = run("Aspirin lowers PGE2 in cells [2].", results=[("d1", 0.9)])
        self.assertEqual([code for _, code in checked.report.problems], [INVALID])

    def test_the_llm_refusal_is_not_checked(self):
        checked = run(NO_ANSWER)
        self.assertTrue(checked.answer.refused)
        self.assertFalse(checked.report.checked)
        self.assertTrue(checked.report.ok)
        self.assertEqual(checked.report.problems, [])

    def test_nothing_found_means_no_llm_call_and_nothing_checked(self):
        llm = FakeLlm()
        checked = answer_and_check("What does aspirin do?", FakeEngine([]), CORPUS, llm)
        self.assertEqual(llm.calls, 0)
        self.assertFalse(checked.answer.llm_called)
        self.assertFalse(checked.report.checked)

    def test_the_default_threshold_is_the_calibrated_one(self):
        self.assertEqual(SUPPORT_THRESHOLD, 0.8)
        self.assertEqual(run("Aspirin lowers PGE2 in cells [1].").report.threshold, 0.8)

    def test_a_sentence_at_the_edge_of_the_threshold(self):
        # four content words, three of them in source 1: support 0.75, so flagged at 0.8 but not at 0.7
        text = "Aspirin lowers PGE2 insulin [1]."
        self.assertEqual([code for _, code in run(text).report.problems], [WEAK])
        self.assertTrue(run(text, threshold=0.7).report.ok)
        self.assertEqual(run(text, threshold=0.7).report.threshold, 0.7)

    def test_max_passages_is_passed_on(self):
        engine = FakeEngine(ENGINE_RESULTS)
        checked = answer_and_check("q", engine, CORPUS, FakeLlm(), max_passages=1)
        self.assertEqual(engine.calls, [("q", 1)])
        self.assertEqual(len(checked.answer.passages), 1)

    def test_errors_are_not_hidden(self):
        with self.assertRaises(LlmError):
            answer_and_check("q", FakeEngine(ENGINE_RESULTS), CORPUS, FakeLlm(error=LlmError("down")))
        with self.assertRaisesRegex(ValueError, "empty"):
            answer_and_check("  ", FakeEngine(ENGINE_RESULTS), CORPUS, FakeLlm())
        with self.assertRaisesRegex(ValueError, "threshold"):
            run("Aspirin lowers PGE2 in cells [1].", threshold=2)

    def test_the_check_does_not_call_the_llm_again(self):
        llm = FakeLlm()
        answer_and_check("q", FakeEngine(ENGINE_RESULTS), CORPUS, llm)
        self.assertEqual(llm.calls, 1)


if __name__ == "__main__":
    unittest.main()