import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from paper_search import inspect_refusals as module
from paper_search.data import Document
from paper_search.inspect_refusals import (
    EXCERPT_CHARS,
    Row,
    classify,
    example_lines,
    main,
    relevant_ids,
    summarize,
    summary_lines,
)
from tests.world_helpers import make_world

QRELS = {"q1": {"d1": 1, "d2": 0}, "q2": {"d3": 1, "d4": 2}, "q3": {}, "q4": {"d1": 1}}
CORPUS = {"d1": Document("d1", "Aspirin", "Aspirin lowers PGE2."), "d3": Document("d3", "Statins", "S " * 400)}


def rec(query_id, doc_ids, refused, question="Q?"):
    return {"query_id": query_id, "question": question, "text": "t", "doc_ids": doc_ids, "refused": refused}


class RelevantTests(unittest.TestCase):
    def test_only_positive_scores_count(self):
        self.assertEqual(relevant_ids(QRELS, "q1"), {"d1"})
        self.assertEqual(relevant_ids(QRELS, "q2"), {"d3", "d4"})
        self.assertEqual(relevant_ids(QRELS, "q3"), set())
        self.assertEqual(relevant_ids(QRELS, "missing"), set())


class ClassifyTests(unittest.TestCase):
    def test_rows_count_the_relevant_papers_among_the_sources(self):
        rows = classify([rec("q2", ["d3", "x"], True), rec("q1", ["x"], False)], QRELS)
        self.assertEqual(rows, [Row("q1", "Q?", False, 1, 0), Row("q2", "Q?", True, 2, 1)])

    def test_a_record_without_a_question_is_fine(self):
        record = rec("q1", ["d1"], False)
        del record["question"]
        self.assertEqual(classify([record], QRELS)[0].question, "")


class SummaryTests(unittest.TestCase):
    def rows(self):
        return [Row("a", "", True, 1, 1), Row("b", "", True, 1, 0), Row("c", "", True, 2, 0), Row("d", "", False, 1, 1),
                Row("e", "", False, 1, 0), Row("f", "", True, 0, 0)]

    def test_the_four_cells_and_the_unjudged(self):
        self.assertEqual(summarize(self.rows()), {"answers": 6, "unjudged": 1, "answered_found": 1, "answered_missed": 1,
                                                  "refused_found": 1, "refused_missed": 2})

    def test_the_lines_say_which_case_is_which(self):
        text = "\n".join(summary_lines(summarize(self.rows())))
        self.assertIn("| answered | 1 | 1 |", text)
        self.assertIn("| refused | 1 | 2 |", text)
        self.assertIn("Of 3 refusals: 2 were a search miss (case A), 1 had the relevant paper in front of the LLM (case B).", text)
        self.assertIn("Of 2 answered: 1 had the relevant paper among the sources.", text)
        self.assertIn("set aside, no relevant paper judged: 1", text)

    def test_no_refusals_and_no_answers(self):
        self.assertIn("There were no refusals.", "\n".join(summary_lines(summarize([Row("a", "", False, 1, 1)]))))
        text = "\n".join(summary_lines(summarize([Row("a", "", True, 1, 1)])))
        self.assertNotIn("answered:", text)


class ExampleTests(unittest.TestCase):
    def setUp(self):
        self.records = [rec("q1", ["d1"], True, "Does aspirin work?"), rec("q2", ["d3", "d4"], True, "Statins?"),
                        rec("q3", ["d1"], False), rec("q4", ["d1"], False)]
        self.rows = classify(self.records, QRELS)

    def test_only_refused_with_evidence_are_shown_with_the_paper(self):
        text = "\n".join(example_lines(self.rows, self.records, CORPUS, QRELS, 5))
        self.assertIn("claim used as the question: Does aspirin work?", text)
        self.assertIn("relevant paper [d1] Aspirin", text)
        self.assertIn("starts: Aspirin lowers PGE2.", text)
        self.assertIn("relevant paper [d3] Statins", text)
        self.assertNotIn("query q3", text)
        self.assertNotIn("query q4", text)          # answered although the paper was there: not an example

    def test_the_limit_and_the_excerpt_length(self):
        text = "\n".join(example_lines(self.rows, self.records, CORPUS, QRELS, 1))
        self.assertIn("query q1", text)
        self.assertNotIn("query q2", text)
        long_text = "\n".join(example_lines(self.rows, self.records, CORPUS, QRELS, 5))
        starts = [line for line in long_text.splitlines() if line.startswith("  starts: S")][0]
        self.assertEqual(len(starts), len("  starts: ") + EXCERPT_CHARS + len(" ..."))
        self.assertEqual(example_lines(self.rows, self.records, CORPUS, QRELS, 0), [])

    def test_a_relevant_paper_missing_from_the_corpus_is_skipped_not_a_crash(self):
        lines = example_lines(self.rows, self.records, {}, QRELS, 5)
        self.assertTrue(any("query q1" in line for line in lines))
        self.assertFalse(any("relevant paper" in line for line in lines))


class CommandTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.data, _ = make_world(self.root)
        self.results = self.root / "results"

    def save(self, records):
        self.results.mkdir(exist_ok=True)
        with open(self.results / "cite_answers_train.jsonl", "w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record) + "\n")

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(["--dir", str(self.data), "--results-dir", str(self.results), *argv])
        return code, out.getvalue(), err.getvalue()

    def test_a_full_run_on_the_tiny_world(self):
        # the tiny world: q1 -> a, q2 -> b, q3 -> c
        self.save([rec("q1", ["a"], True, "statins cholesterol"), rec("q2", ["c"], True, "football won"),
                   rec("q3", ["c"], False, "a b")])
        code, out, err = self.run_cli()
        self.assertEqual((code, err), (0, ""))
        self.assertIn("| answered | 1 | 0 |", out)
        self.assertIn("| refused | 1 | 1 |", out)
        self.assertIn("relevant paper [a] A", out)
        self.assertIn("claim used as the question: statins cholesterol", out)

    def test_only_the_train_split_is_read(self):
        names = []
        real = module.load_split
        self.save([rec("q1", ["a"], True)])
        with mock.patch.object(module, "load_split", lambda d, name: names.append(name) or real(d, name)):
            self.assertEqual(self.run_cli()[0], 0)
        self.assertEqual(names, ["train"])

    def test_show_zero_prints_no_examples(self):
        self.save([rec("q1", ["a"], True)])
        _, out, _ = self.run_cli("--show", "0")
        self.assertNotIn("relevant paper [", out)

    def test_problems_are_clean_errors(self):
        code, out, err = self.run_cli()
        self.assertEqual((code, out), (1, ""))
        self.assertIn("generate --split train", err)
        self.save([rec("q1", ["a"], True)])
        code, out, err = self.run_cli("--show", "-1")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("--show cannot be negative", err)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = main(["--dir", str(self.root / "nowhere"), "--results-dir", str(self.results)])
        self.assertEqual(code, 1)

    def test_abbreviated_options_are_refused_and_there_is_no_test_option(self):
        for argv in (["--sho", "1"], ["--split", "test"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(argv)


if __name__ == "__main__":
    unittest.main()