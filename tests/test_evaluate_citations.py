import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from paper_search import evaluate_citations as module
from paper_search.citations import check_citations
from paper_search.data import Document, Split
from paper_search.evaluate_citations import (
    GRID,
    ChoiceError,
    Item,
    build_items,
    choose_threshold,
    final_lines,
    generate_answers,
    load_choice,
    load_records,
    main,
    rates,
    sample_query_ids,
    support_for,
    train_lines,
    train_record,
    wilson,
)
from paper_search.llm import LlmError, LlmReply, MissingKeyError
from paper_search.rag_prompt import Passage
from tests.world_helpers import make_world

CORPUS = {
    "d1": Document("d1", "Aspirin", "Aspirin lowers PGE2 in cells"),
    "d2": Document("d2", "Statins", "Statins reduce cholesterol"),
    "d3": Document("d3", "Football", "football match won"),
    "d4": Document("d4", "Zebra", "zebra gallop wildly"),
    "d5": Document("d5", "More", "aspirin lowers pge2 cells too"),
}


def record(query_id="q1", text="Aspirin lowers PGE2 in cells [1].", doc_ids=("d1", "d2"), refused=False, **extra):
    base = {"query_id": query_id, "question": "Q?", "text": text, "doc_ids": list(doc_ids), "refused": refused,
            "truncated": False, "model": "m"}
    base.update(extra)
    return base


class SampleTests(unittest.TestCase):
    def test_deterministic_sorted_without_repeats(self):
        queries = {f"q{i:03d}": "x" for i in range(100)}
        first = sample_query_ids(queries, 10, seed=1)
        self.assertEqual(first, sample_query_ids(queries, 10, seed=1))
        self.assertEqual(first, sorted(first))
        self.assertEqual(len(set(first)), 10)
        self.assertNotEqual(first, sample_query_ids(queries, 10, seed=2))
        self.assertTrue(set(first) <= set(queries))

    def test_the_seed_defaults_to_the_fixed_one(self):
        queries = {f"q{i:03d}": "x" for i in range(100)}
        self.assertEqual(sample_query_ids(queries, 10), sample_query_ids(queries, 10, seed=module.SEED))

    def test_asking_for_more_than_there_are_gives_all(self):
        self.assertEqual(sample_query_ids({"b": 1, "a": 2}, 50), ["a", "b"])

    def test_bad_n(self):
        for bad in (0, -1, True, 2.0, "3", None):
            with self.assertRaisesRegex(ValueError, "whole number", msg=repr(bad)):
                sample_query_ids({"a": 1}, bad)


class LoadRecordsTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / "a.jsonl"

    def test_missing_file_is_empty(self):
        self.assertEqual(load_records(self.path), [])

    def test_good_lines_and_blank_lines(self):
        self.path.write_text(json.dumps(record("q1")) + "\n\n" + json.dumps(record("q2")) + "\n", encoding="utf-8")
        self.assertEqual([r["query_id"] for r in load_records(self.path)], ["q1", "q2"])

    def test_damaged_lines_name_the_line(self):
        good = json.dumps(record())
        bad_lines = ["{oops", "[1]", json.dumps({"query_id": "q"}), json.dumps({**record(), "refused": "no"}),
                     json.dumps({**record(), "doc_ids": "d1"}), json.dumps(record(text=5)), json.dumps(record(query_id=5))]
        for bad in bad_lines:
            self.path.write_text(good + "\n" + bad + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "line 2 is not a saved answer", msg=bad):
                load_records(self.path)


class FakeEngine:
    def __init__(self, ids=("d1", "d2")):
        self.ids = ids

    def search(self, query, top_k):
        return [(d, 1.0) for d in self.ids][:top_k]


class FakeLlm:
    model = "fake-model"

    def __init__(self, text="Aspirin lowers PGE2 in cells [1].", fail_at=None, truncated=False):
        self.text, self.fail_at, self.calls, self.truncated = text, fail_at, 0, truncated

    def generate(self, prompt):
        self.calls += 1
        if self.calls == self.fail_at:
            raise LlmError("quota used up")
        return LlmReply(self.text, self.truncated)


class GenerateTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / "sub" / "a.jsonl"
        self.split = Split("train", CORPUS, {f"q{i}": f"claim {i}" for i in range(6)}, {})

    def run_generate(self, llm, n=4, **kw):
        pauses = []
        kw.setdefault("sleep", pauses.append)
        added = generate_answers(self.split, FakeEngine(), llm, self.path, n=n, pause=2.5, **kw)
        return added, pauses

    def test_answers_are_saved_with_everything_needed_to_rebuild_them(self):
        llm = FakeLlm()
        added, pauses = self.run_generate(llm)
        records = load_records(self.path)
        self.assertEqual((added, len(records), llm.calls), (4, 4, 4))
        first = records[0]
        self.assertEqual(first["query_id"], sample_query_ids(self.split.queries, 4)[0])
        self.assertEqual((first["text"], first["doc_ids"], first["refused"], first["truncated"], first["model"]),
                         ("Aspirin lowers PGE2 in cells [1].", ["d1", "d2"], False, False, "fake-model"))
        self.assertEqual(first["question"], self.split.queries[first["query_id"]])

    def test_the_pause_comes_between_calls_not_before_the_first(self):
        _, pauses = self.run_generate(FakeLlm())
        self.assertEqual(pauses, [2.5, 2.5, 2.5])

    def test_running_again_asks_nothing_new(self):
        self.run_generate(FakeLlm())
        llm = FakeLlm()
        added, pauses = self.run_generate(llm)
        self.assertEqual((added, llm.calls, pauses, len(load_records(self.path))), (0, 0, [], 4))

    def test_it_continues_where_it_stopped(self):
        self.run_generate(FakeLlm(), n=2)
        llm = FakeLlm()
        added, pauses = self.run_generate(llm, n=4)
        self.assertEqual((added, llm.calls, pauses), (2, 2, [2.5]))
        ids = [r["query_id"] for r in load_records(self.path)]
        self.assertEqual(len(set(ids)), 4)
        self.assertEqual(set(ids), set(sample_query_ids(self.split.queries, 4)) | set(ids[:2]))

    def test_an_llm_error_keeps_what_was_saved_and_stops(self):
        with self.assertRaisesRegex(LlmError, "quota"):
            self.run_generate(FakeLlm(fail_at=3))
        self.assertEqual(len(load_records(self.path)), 2)

    def test_a_refusal_is_saved_as_one(self):
        from paper_search.rag_prompt import NO_ANSWER
        self.run_generate(FakeLlm(NO_ANSWER), n=1)
        (only,) = load_records(self.path)
        self.assertTrue(only["refused"])

    def test_progress_is_logged(self):
        messages = []
        self.run_generate(FakeLlm(), n=2, log=messages.append)
        self.assertEqual(messages, ["saved 1 of 2", "saved 2 of 2"])

    def test_a_cut_off_answer_is_saved_as_one(self):
        self.run_generate(FakeLlm(truncated=True), n=1)
        self.assertTrue(load_records(self.path)[0]["truncated"])

    def test_the_model_name_is_none_when_the_llm_has_none(self):
        class Nameless:
            def generate(self, prompt):
                return LlmReply("Aspirin lowers PGE2 in cells [1].", False)

        self.run_generate(Nameless(), n=1)
        self.assertIsNone(load_records(self.path)[0]["model"])


class SupportForTests(unittest.TestCase):
    def test_hand_values(self):
        p = Passage(1, "d", "Aspirin", "lowers PGE2 in cells")
        self.assertEqual(support_for("Aspirin lowers PGE2 [1].", [p]), 1.0)
        self.assertEqual(support_for("Aspirin lowers insulin in blood [1].", [p]), 0.5)
        self.assertEqual(support_for("Zebras gallop wildly", [p]), 0.0)
        self.assertIsNone(support_for("It is what it is [1].", [p]))
        self.assertEqual(support_for("Aspirin lowers insulin", []), 0.0)

    def test_several_passages_are_pooled(self):
        a, b = Passage(1, "a", "T", "aspirin"), Passage(2, "b", "T", "statins")
        self.assertEqual(support_for("Aspirin statins", [a, b]), 1.0)
        self.assertEqual(support_for("Aspirin statins", [a]), 0.5)

    def test_it_matches_the_checker_exactly(self):
        passages = [Passage(1, "d1", "Aspirin", "Aspirin lowers PGE2 in cells"),
                    Passage(2, "d2", "Statins", "Statins reduce cholesterol and 30 ng ml levels")]
        for text in ("Aspirin lowers PGE2 in cells [1].", "Statins reduce cholesterol daily [2].",
                     "Aspirin lowers PGE2 and statins reduce cholesterol [1][2].", "Zebras gallop wildly [1].",
                     "Levels above 30 ng ml [2]. Cells are lowered [1]."):
            for check in check_citations(text, passages, threshold=0).sentences:
                cited = [p for p in passages if p.number in check.cited]
                self.assertEqual(check.support, support_for(check.text, cited), check.text)


class BuildItemsTests(unittest.TestCase):
    def test_the_three_supports_and_the_counts(self):
        items, counts = build_items([record()], CORPUS)
        (item,) = items
        self.assertEqual((item.query_id, item.sentence, item.real, item.hard, item.random),
                         ("q1", "Aspirin lowers PGE2 in cells [1].", 1.0, 0.0, 0.0))
        self.assertEqual(counts, {"answers": 1, "refused": 0, "truncated": 0, "sentences": 1, "uncited": 0,
                                  "invalid": 0, "cited": 1})

    def test_refused_answers_only_count_as_refused(self):
        items, counts = build_items([record(refused=True, text="I can't answer this from the provided sources.")], CORPUS)
        self.assertEqual((items, counts["answers"], counts["refused"], counts["sentences"]), ([], 1, 1, 0))

    def test_uncited_invalid_and_truncated_are_counted_and_not_measured(self):
        text = "Statins reduce cholesterol. Aspirin lowers PGE2 in cells [9]. Aspirin lowers PGE2 in cells [1]."
        items, counts = build_items([record(text=text, truncated=True)], CORPUS)
        self.assertEqual(len(items), 1)
        self.assertEqual((counts["sentences"], counts["uncited"], counts["invalid"], counts["cited"], counts["truncated"]),
                         (3, 1, 1, 1, 1))

    def test_a_sentence_with_no_content_words_is_not_measured(self):
        items, counts = build_items([record(text="It is what it is [1].")], CORPUS)
        self.assertEqual((items, counts["cited"]), ([], 0))

    def test_hard_has_no_value_when_there_is_no_other_source(self):
        (one,), _ = build_items([record(doc_ids=("d1",))], CORPUS)
        self.assertIsNone(one.hard)
        (all_cited,), _ = build_items([record(text="Aspirin lowers PGE2 in cells [1][2].")], CORPUS)
        self.assertIsNone(all_cited.hard)
        self.assertEqual(all_cited.real, 1.0)

    def test_hard_uses_a_source_that_was_not_cited(self):
        (item,), _ = build_items([record(doc_ids=("d1", "d5"))], CORPUS)
        self.assertEqual(item.hard, 1.0)                    # d5 repeats the sentence's words and is the only other source
        seen = set()
        for seed in range(30):
            (item,), _ = build_items([record(doc_ids=("d1", "d2", "d5"))], CORPUS, seed=seed)
            seen.add(item.hard)
        self.assertEqual(seen, {0.0, 1.0})                  # d2 or d5, never d1 (that is the real citation)

    def test_random_never_uses_a_paper_of_the_answer(self):
        for seed in range(30):
            (item,), _ = build_items([record(doc_ids=("d1", "d2", "d3", "d4"))], CORPUS, seed=seed)
            self.assertEqual(item.random, 1.0)              # only d5 (which repeats the words) can be drawn

    def test_random_falls_back_to_the_whole_corpus_if_the_answer_used_every_paper(self):
        (item,), _ = build_items([record(doc_ids=tuple(CORPUS))], CORPUS)
        self.assertIn(item.random, (0.0, 1.0))

    def test_same_seed_same_items_and_file_order_does_not_matter(self):
        records = [record("q2"), record("q1", doc_ids=("d1", "d2", "d3", "d5"))]
        first, _ = build_items(records, CORPUS, seed=3)
        again, _ = build_items(list(reversed(records)), CORPUS, seed=3)
        self.assertEqual(first, again)
        self.assertEqual([i.query_id for i in first], ["q1", "q2"])

    def test_the_default_seed_is_the_fixed_one(self):
        records = [record("q1", doc_ids=("d1", "d2", "d3", "d5"))]
        self.assertEqual(build_items(records, CORPUS), build_items(records, CORPUS, seed=module.SEED))


class WilsonTests(unittest.TestCase):
    def test_known_values(self):
        self.assertEqual(wilson(0, 0), (0.0, 1.0))
        for (k, n), (low, high) in {(0, 10): (0.0, 0.2775), (5, 10): (0.2366, 0.7634), (10, 10): (0.7225, 1.0)}.items():
            got = wilson(k, n)
            self.assertAlmostEqual(got[0], low, places=3, msg=(k, n))
            self.assertAlmostEqual(got[1], high, places=3, msg=(k, n))


class RatesTests(unittest.TestCase):
    ITEMS = [Item("a", "s", 0.2, 0.1, 0.0), Item("b", "s", 0.5, None, 0.3), Item("c", "s", 0.9, 0.5, 0.6),
             Item("d", "s", 1.0, 0.9, 0.2)]

    def test_hand_values(self):
        r = rates(self.ITEMS, 0.5)
        self.assertEqual((r["n"], r["alert"], r["alert_rate"]), (4, 1, 0.25))              # only 0.2 is below 0.5
        self.assertEqual((r["n_hard"], r["hard"], r["hard_rate"]), (3, 1, 1 / 3))          # 0.1 only; 0.5 is not below 0.5
        self.assertEqual((r["random"], r["random_rate"]), (3, 0.75))                       # 0.0, 0.3, 0.2
        self.assertEqual(r["t"], 0.5)

    def test_extremes(self):
        low, high = rates(self.ITEMS, 0.0), rates(self.ITEMS, 1.01)
        self.assertEqual((low["alert"], low["hard"], low["random"]), (0, 0, 0))
        self.assertEqual((high["alert"], high["hard"], high["random"]), (4, 3, 4))

    def test_empty(self):
        r = rates([], 0.5)
        self.assertEqual((r["n"], r["alert_rate"], r["hard_rate"], r["random_rate"]), (0, 0.0, 0.0, 0.0))

    def test_no_hard_values_at_all(self):
        r = rates([Item("a", "s", 0.1, None, 0.1)], 0.5)
        self.assertEqual((r["n_hard"], r["hard"], r["hard_rate"]), (0, 0, 0.0))


class ChooseTests(unittest.TestCase):
    def test_the_largest_threshold_within_the_budget(self):
        rows = [{"t": 0.2, "alert_rate": 0.0}, {"t": 0.3, "alert_rate": 0.05}, {"t": 0.4, "alert_rate": 0.10},
                {"t": 0.5, "alert_rate": 0.11}, {"t": 0.6, "alert_rate": 0.4}]
        self.assertEqual(choose_threshold(rows), 0.4)             # exactly at the budget qualifies

    def test_none_when_even_the_smallest_is_too_noisy(self):
        self.assertIsNone(choose_threshold([{"t": 0.2, "alert_rate": 0.2}, {"t": 0.3, "alert_rate": 0.5}]))
        self.assertIsNone(choose_threshold([]))

    def test_all_within_budget_takes_the_last(self):
        self.assertEqual(choose_threshold([{"t": 0.2, "alert_rate": 0.0}, {"t": 0.3, "alert_rate": 0.0}]), 0.3)

    def test_the_budget_can_be_given(self):
        rows = [{"t": 0.2, "alert_rate": 0.0}, {"t": 0.3, "alert_rate": 0.3}]
        self.assertEqual(choose_threshold(rows, budget=0.5), 0.3)

    def test_the_fixed_values(self):
        self.assertEqual((module.ALERT_BUDGET, module.N_QUERIES, module.SEED), (0.10, 60, 0))
        self.assertEqual(GRID[0], 0.2)
        self.assertEqual(GRID[-1], 0.8)
        self.assertEqual(len(GRID), 13)
        self.assertEqual(list(GRID), sorted(set(GRID)))


class ReportTests(unittest.TestCase):
    COUNTS = {"answers": 10, "refused": 1, "truncated": 2, "sentences": 30, "uncited": 3, "invalid": 1, "cited": 26}

    def rows(self):
        items = [Item("a", "s", 0.2, 0.1, 0.0), Item("b", "s", 0.9, 0.5, 0.6)]
        return [rates(items, t) for t in GRID]

    def test_train_table(self):
        text = "\n".join(train_lines("train", self.COUNTS, self.rows(), 0.7, 10))
        self.assertIn("answers: 10 (refused: 1, cut off: 2); sentences in answered ones: 30", text)
        self.assertIn("with no citation: 3; with an invalid citation number: 1; cited and measured: 26", text)
        self.assertIn("| 0.20 | 0.0% (0/2) | 50.0% (1/2) | 50.0% (1/2) |", text)
        self.assertIn("| 0.50 | 50.0% (1/2) | 50.0% (1/2) | 50.0% (1/2) |", text)
        self.assertIn("RESULT: t = 0.70", text)
        self.assertIn("rule (fixed before looking at results)", text)
        self.assertIn("lower bound", text)

    def test_nothing_chosen_is_stated_plainly(self):
        text = "\n".join(train_lines("train", self.COUNTS, self.rows(), None, 10))
        self.assertIn("RESULT: no t in the grid", text)
        self.assertIn("final will refuse", text)
        self.assertNotIn("RESULT: t =", text)

    def test_the_record_round_trips_through_load_choice(self):
        record_ = train_record(self.COUNTS, self.rows(), 0.7, 10)
        self.assertEqual((record_["chosen_t"], record_["split"], record_["questions"]), (0.7, "train", 10))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "t.json"
            path.write_text(json.dumps(record_), encoding="utf-8")
            self.assertEqual(load_choice(path), 0.7)
        self.assertIsNone(train_record(self.COUNTS, self.rows(), None, 10)["chosen_t"])

    def test_final_report(self):
        items = [Item("a", "s", 0.2, 0.1, 0.0), Item("b", "s", 0.9, None, 0.6)]
        text = "\n".join(final_lines(self.COUNTS, rates(items, 0.5), 0.5, 10))
        self.assertIn("t = 0.50 was chosen on the train split", text)
        self.assertIn("The test split chose nothing.", text)
        self.assertIn("Alert rate on the LLM's real citations at t = 0.50: 50.0% (1/2, 95% interval", text)
        self.assertIn("(hard): 100.0% (1/1, 95% interval", text)
        self.assertIn("(easy): 50.0% (1/2, 95% interval", text)
        self.assertIn("CC BY-NC 2.0", text)
        self.assertIn("lower bound", text)

    def test_zero_sentences_are_not_a_division_by_zero(self):
        text = "\n".join(final_lines(self.COUNTS, rates([], 0.5), 0.5, 10))
        self.assertIn("n/a (0 sentences)", text)


def good_choice(**changes):
    record_ = {"split": "train", "rule": module.RULE, "grid": list(GRID), "alert_budget": 0.10, "seed": 0,
               "questions": 60, "chosen_t": 0.5, "counts": {}, "rows": []}
    record_.update(changes)
    return record_


class LoadChoiceTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / "t.json"

    def write(self, value):
        self.path.write_text(json.dumps(value), encoding="utf-8")

    def test_good_values(self):
        for t in GRID:
            self.write(good_choice(chosen_t=t))
            self.assertEqual(load_choice(self.path), t)

    def test_problems(self):
        with self.assertRaisesRegex(ChoiceError, "does not exist"):
            load_choice(self.path)
        self.path.write_text("{oops", encoding="utf-8")
        with self.assertRaisesRegex(ChoiceError, "cannot read"):
            load_choice(self.path)
        self.write([1])
        with self.assertRaisesRegex(ChoiceError, "not a train result"):
            load_choice(self.path)
        for key, value in {"split": "test", "grid": [0.5], "alert_budget": 0.2, "seed": 1}.items():
            self.write(good_choice(**{key: value}))
            with self.assertRaisesRegex(ChoiceError, key, msg=key):
                load_choice(self.path)
        self.write(good_choice(chosen_t=None))
        with self.assertRaisesRegex(ChoiceError, "nothing to test"):
            load_choice(self.path)
        for bad in (0.77, True, "0.5", [0.5], 0):
            self.write(good_choice(chosen_t=bad))
            with self.assertRaisesRegex(ChoiceError, "chosen_t", msg=repr(bad)):
                load_choice(self.path)


class CommandTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.data, self.model = make_world(self.root)
        self.results = self.root / "results"
        # cites all three tiny documents, so the real support is 1.0 whatever the search order
        self.llm = FakeLlm("Statins lower cholesterol football match [1][2][3].")

    def run_cli(self, *argv, llm=None):
        base = ["--dir", str(self.data), "--results-dir", str(self.results)]
        out, err = io.StringIO(), io.StringIO()
        command, rest = argv[0], list(argv[1:])
        if command == "generate":
            base += ["--model-dir", str(self.model), "--cache-dir", str(self.root / "cache"), "--pause", "0"]
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main([command, *base, *rest], llm=llm)
        return code, out.getvalue(), err.getvalue()

    def generate(self, split):
        code, out, err = self.run_cli("generate", "--split", split, "--n", "3", llm=self.llm)
        self.assertEqual(code, 0, err)
        return out

    def test_the_whole_flow(self):
        out = self.generate("train")
        self.assertIn("3 new answers saved", out)
        code, out, err = self.run_cli("choose")
        self.assertEqual(code, 0, err)
        self.assertIn("RESULT: t = 0.80", out)
        record_ = json.loads((self.results / "cite_train.json").read_text(encoding="utf-8"))
        self.assertEqual((record_["chosen_t"], record_["questions"]), (0.8, 3))
        self.assertIn("RESULT: t = 0.80", (self.results / "cite_train.md").read_text(encoding="utf-8"))
        self.assertFalse((self.results / "cite_test.md").exists())
        self.generate("test")
        code, out, err = self.run_cli("final")
        self.assertEqual(code, 0, err)
        text = (self.results / "cite_test.md").read_text(encoding="utf-8")
        self.assertIn("t = 0.80 was chosen on the train split", text)
        self.assertIn("0.0% (0/3", text)

    def test_generate_is_resumable_from_the_command_line(self):
        self.generate("train")
        self.assertIn("0 new answers saved", self.generate("train"))
        self.assertEqual(self.llm.calls, 3)

    def test_the_answer_files_are_named_by_split(self):
        self.generate("train")
        self.generate("test")
        self.assertTrue((self.results / "cite_answers_train.jsonl").is_file())
        self.assertTrue((self.results / "cite_answers_test.jsonl").is_file())

    def test_generate_uses_the_questions_of_the_split_asked_for(self):
        names = []
        real = module.load_split
        with mock.patch.object(module, "load_split", lambda d, name: names.append(name) or real(d, name)):
            self.generate("test")
        self.assertEqual(names, ["test"])

    def test_choose_and_final_read_the_right_answer_files(self):
        self.generate("train")
        self.generate("test")
        self.assertEqual(self.run_cli("choose")[0], 0)
        paths = []
        real = module.load_records
        with mock.patch.object(module, "load_records", lambda p: paths.append(Path(p).name) or real(p)):
            self.assertEqual(self.run_cli("final")[0], 0)
        self.assertEqual(paths, ["cite_answers_test.jsonl"])

    def test_final_never_chooses(self):
        self.generate("train")
        self.run_cli("choose")
        self.generate("test")
        with mock.patch.object(module, "choose_threshold", side_effect=AssertionError("must not choose on test")):
            code, _, err = self.run_cli("final")
        self.assertEqual(code, 0, err)

    def test_final_without_a_train_choice_refuses(self):
        self.generate("test")
        code, out, err = self.run_cli("final")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("does not exist", err)
        self.assertFalse((self.results / "cite_test.md").exists())

    def test_final_without_test_answers_says_so(self):
        self.generate("train")
        self.run_cli("choose")
        code, out, err = self.run_cli("final")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("generate --split test", err)

    def test_choose_without_answers_says_so(self):
        code, out, err = self.run_cli("choose")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("generate --split train", err)

    def test_when_nothing_stays_within_the_budget_it_says_so_and_final_refuses(self):
        self.generate("train")
        self.generate("test")
        zero = Item("q", "s", 0.0, 0.0, 0.0)
        with mock.patch.object(module, "build_items", lambda records, corpus, seed=0: ([zero] * 5, {
                "answers": 5, "refused": 0, "truncated": 0, "sentences": 5, "uncited": 0, "invalid": 0, "cited": 5})):
            code, out, _ = self.run_cli("choose")
        self.assertEqual(code, 1)
        self.assertIn("RESULT: no t in the grid", out)
        code, out, err = self.run_cli("final")
        self.assertEqual(code, 1)
        self.assertIn("nothing to test", err)

    def test_a_train_file_made_with_other_settings_is_refused(self):
        self.generate("train")
        self.generate("test")
        self.run_cli("choose")
        path = self.results / "cite_train.json"
        record_ = json.loads(path.read_text(encoding="utf-8"))
        record_["alert_budget"] = 0.5
        path.write_text(json.dumps(record_), encoding="utf-8")
        code, _, err = self.run_cli("final")
        self.assertEqual(code, 1)
        self.assertIn("run `choose` again", err)

    def test_an_llm_error_keeps_the_answers_and_says_to_continue(self):
        llm = FakeLlm(fail_at=2)
        code, out, err = self.run_cli("generate", "--split", "train", "--n", "3", llm=llm)
        self.assertEqual((code, out), (1, ""))
        self.assertIn("ERROR: quota used up", err)
        self.assertIn("Run the same command again", err)
        self.assertEqual(len(load_records(self.results / "cite_answers_train.jsonl")), 1)

    def test_a_missing_key_is_a_clean_error_before_anything_is_read(self):
        with mock.patch.object(module, "make_client", side_effect=MissingKeyError("GEMINI_API_KEY is not set")), \
                mock.patch.object(module, "load_split", side_effect=AssertionError("must not read the dataset")):
            code, out, err = self.run_cli("generate", "--split", "train")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("GEMINI_API_KEY is not set", err)

    def test_answers_without_any_citation_leave_nothing_to_measure(self):
        llm = FakeLlm("Statins lower cholesterol football match.")
        self.assertEqual(self.run_cli("generate", "--split", "train", "--n", "3", llm=llm)[0], 0)
        code, out, err = self.run_cli("choose")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("no cited sentences", err)
        self.assertFalse((self.results / "cite_train.json").exists())

    def test_a_bad_n_is_refused_before_any_work(self):
        with mock.patch.object(module, "load_split", side_effect=AssertionError("must not read the dataset")), \
                mock.patch.object(module, "make_client", side_effect=AssertionError("must not make a client")):
            code, out, err = self.run_cli("generate", "--split", "train", "--n", "0")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("whole number", err)

    def test_bad_options(self):
        code, out, err = self.run_cli("generate", "--split", "train", "--n", "0", llm=self.llm)
        self.assertEqual((code, out), (1, ""))
        self.assertIn("whole number", err)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(["generate", "--dir", str(self.data), "--results-dir", str(self.results), "--split", "train",
                         "--pause", "-1"], llm=self.llm)
        self.assertEqual(code, 1)
        self.assertIn("--pause cannot be negative", err.getvalue())
        self.assertEqual(self.llm.calls, 0)
        for argv in (["generate", "--split", "dev"], ["generate"], ["nothing"], [], ["choose", "--ef", "1"],
                     ["generate", "--split", "train", "--spl", "x"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit, msg=argv):
                main(argv, llm=self.llm)

    def test_a_missing_dataset_is_a_clean_error(self):
        code, out, err = self.run_cli("choose")
        self.assertEqual(code, 1)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(["choose", "--dir", str(self.root / "nowhere"), "--results-dir", str(self.results)])
        self.assertEqual((code, out.getvalue()), (1, ""))
        self.assertIn("ERROR", err.getvalue())

    def test_the_default_folders_are_inside_the_project(self):
        root = Path(module.__file__).resolve().parent.parent
        self.assertEqual((module.DEFAULT_RESULTS_DIR, module.DEFAULT_DIR), (root / "results", root / "data" / "scifact"))


if __name__ == "__main__":
    unittest.main()