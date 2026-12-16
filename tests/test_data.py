import json
import tempfile
import unittest
from pathlib import Path

from paper_search.data import (
    DatasetError,
    Document,
    load_corpus,
    load_qrels,
    load_queries,
    load_split,
)
from paper_search.inspect_dataset import check_sizes, summarize

CORPUS = [
    {"_id": "d1", "title": "Cats and dogs", "text": "Cats sleep a lot."},
    {"_id": "d2", "title": "", "text": "Dogs bark."},
    {"_id": 3, "title": "Naïve Bayes – résumé", "text": "Unicode text: 蛋白质"},
]
QUERIES = [
    {"_id": "q1", "text": "do cats sleep"},
    {"_id": "q2", "text": "do dogs bark"},
    {"_id": "q3", "text": "unjudged query"},
]
QRELS = "query-id\tcorpus-id\tscore\nq1\td1\t1\nq2\td2\t1\nq2\t3\t1\n"


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_text(path, text):
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


class DatasetFixture(unittest.TestCase):
    """Builds a tiny BEIR-format dataset in a temporary folder."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        (self.root / "qrels").mkdir()
        write_jsonl(self.root / "corpus.jsonl", CORPUS)
        write_jsonl(self.root / "queries.jsonl", QUERIES)
        write_text(self.root / "qrels" / "test.tsv", QRELS)


class LoadCorpusTests(DatasetFixture):
    def test_loads_documents(self):
        corpus = load_corpus(self.root / "corpus.jsonl")
        self.assertEqual(len(corpus), 3)
        self.assertEqual(corpus["d1"], Document("d1", "Cats and dogs", "Cats sleep a lot."))

    def test_integer_ids_become_strings(self):
        corpus = load_corpus(self.root / "corpus.jsonl")
        self.assertIn("3", corpus)

    def test_unicode_survives(self):
        corpus = load_corpus(self.root / "corpus.jsonl")
        self.assertEqual(corpus["3"].title, "Naïve Bayes – résumé")
        self.assertIn("蛋白质", corpus["3"].text)

    def test_missing_title_is_allowed_and_full_text_has_no_stray_space(self):
        corpus = load_corpus(self.root / "corpus.jsonl")
        self.assertEqual(corpus["d2"].title, "")
        self.assertEqual(corpus["d2"].full_text, "Dogs bark.")
        self.assertEqual(corpus["d1"].full_text, "Cats and dogs Cats sleep a lot.")

    def test_file_with_bom_is_read(self):
        path = self.root / "bom.jsonl"
        path.write_bytes(b"\xef\xbb\xbf" + json.dumps(CORPUS[0]).encode("utf-8") + b"\n")
        self.assertEqual(len(load_corpus(path)), 1)

    def test_duplicate_id_is_rejected(self):
        write_jsonl(self.root / "corpus.jsonl", [CORPUS[0], CORPUS[0]])
        with self.assertRaisesRegex(DatasetError, "duplicate document id 'd1'"):
            load_corpus(self.root / "corpus.jsonl")

    def test_missing_text_is_rejected(self):
        write_jsonl(self.root / "corpus.jsonl", [{"_id": "x", "title": "t"}])
        with self.assertRaisesRegex(DatasetError, "missing 'text'"):
            load_corpus(self.root / "corpus.jsonl")

    def test_empty_document_is_rejected(self):
        write_jsonl(self.root / "corpus.jsonl", [{"_id": "x", "title": " ", "text": " "}])
        with self.assertRaisesRegex(DatasetError, "no title and no text"):
            load_corpus(self.root / "corpus.jsonl")

    def test_missing_id_is_rejected(self):
        write_jsonl(self.root / "corpus.jsonl", [{"title": "t", "text": "x"}])
        with self.assertRaisesRegex(DatasetError, "'_id'"):
            load_corpus(self.root / "corpus.jsonl")

    def test_wrong_type_is_rejected(self):
        write_jsonl(self.root / "corpus.jsonl", [{"_id": "x", "text": 5}])
        with self.assertRaisesRegex(DatasetError, "'text' must be a string"):
            load_corpus(self.root / "corpus.jsonl")

    def test_bad_json_reports_line_number(self):
        write_text(self.root / "corpus.jsonl", json.dumps(CORPUS[0]) + "\n{not json}\n")
        with self.assertRaisesRegex(DatasetError, "line 2: invalid JSON"):
            load_corpus(self.root / "corpus.jsonl")

    def test_non_object_line_is_rejected(self):
        write_text(self.root / "corpus.jsonl", "[1, 2]\n")
        with self.assertRaisesRegex(DatasetError, "expected a JSON object"):
            load_corpus(self.root / "corpus.jsonl")

    def test_missing_file_is_rejected(self):
        with self.assertRaisesRegex(DatasetError, "missing file"):
            load_corpus(self.root / "nope.jsonl")

    def test_empty_file_is_rejected(self):
        write_text(self.root / "corpus.jsonl", "\n\n")
        with self.assertRaisesRegex(DatasetError, "no documents found"):
            load_corpus(self.root / "corpus.jsonl")


class LoadQueriesTests(DatasetFixture):
    def test_loads_queries(self):
        queries = load_queries(self.root / "queries.jsonl")
        self.assertEqual(queries["q1"], "do cats sleep")
        self.assertEqual(len(queries), 3)

    def test_duplicate_query_is_rejected(self):
        write_jsonl(self.root / "queries.jsonl", [QUERIES[0], QUERIES[0]])
        with self.assertRaisesRegex(DatasetError, "duplicate query id"):
            load_queries(self.root / "queries.jsonl")

    def test_blank_query_is_rejected(self):
        write_jsonl(self.root / "queries.jsonl", [{"_id": "q", "text": "  "}])
        with self.assertRaisesRegex(DatasetError, "is blank"):
            load_queries(self.root / "queries.jsonl")


class LoadQrelsTests(DatasetFixture):
    def setUp(self):
        super().setUp()
        self.corpus = load_corpus(self.root / "corpus.jsonl")
        self.queries = load_queries(self.root / "queries.jsonl")

    def load(self, text):
        write_text(self.root / "qrels" / "test.tsv", text)
        return load_qrels(self.root / "qrels" / "test.tsv", self.corpus, self.queries)

    def test_loads_judgments(self):
        qrels = self.load(QRELS)
        self.assertEqual(qrels, {"q1": {"d1": 1}, "q2": {"d2": 1, "3": 1}})

    def test_blank_lines_are_skipped(self):
        self.assertEqual(len(self.load(QRELS + "\n\n")), 2)

    def test_windows_line_endings_are_handled(self):
        self.assertEqual(len(self.load(QRELS.replace("\n", "\r\n"))), 2)

    def test_bad_header_is_rejected(self):
        with self.assertRaisesRegex(DatasetError, "expected header"):
            self.load("q\td\ts\nq1\td1\t1\n")

    def test_unknown_document_is_rejected(self):
        with self.assertRaisesRegex(DatasetError, "unknown document id 'zzz'"):
            self.load("query-id\tcorpus-id\tscore\nq1\tzzz\t1\n")

    def test_unknown_query_is_rejected(self):
        with self.assertRaisesRegex(DatasetError, "unknown query id 'zzz'"):
            self.load("query-id\tcorpus-id\tscore\nzzz\td1\t1\n")

    def test_non_integer_score_is_rejected(self):
        with self.assertRaisesRegex(DatasetError, "not an integer"):
            self.load("query-id\tcorpus-id\tscore\nq1\td1\tabc\n")

    def test_negative_score_is_rejected(self):
        with self.assertRaisesRegex(DatasetError, "negative"):
            self.load("query-id\tcorpus-id\tscore\nq1\td1\t-1\n")

    def test_duplicate_pair_is_rejected(self):
        with self.assertRaisesRegex(DatasetError, "duplicate judgment"):
            self.load("query-id\tcorpus-id\tscore\nq1\td1\t1\nq1\td1\t1\n")

    def test_wrong_column_count_is_rejected(self):
        with self.assertRaisesRegex(DatasetError, "expected 3 columns"):
            self.load("query-id\tcorpus-id\tscore\nq1\td1\n")

    def test_header_only_file_is_rejected(self):
        with self.assertRaisesRegex(DatasetError, "no judgments"):
            self.load("query-id\tcorpus-id\tscore\n")


class LoadSplitTests(DatasetFixture):
    def test_split_keeps_only_judged_queries(self):
        split = load_split(self.root, "test")
        self.assertEqual(set(split.queries), {"q1", "q2"})
        self.assertNotIn("q3", split.queries)
        self.assertEqual(len(split.corpus), 3)

    def test_bad_split_name_is_rejected(self):
        for name in ("../test", "te st", "", "test.tsv"):
            with self.assertRaises(DatasetError):
                load_split(self.root, name)

    def test_missing_split_file_is_rejected(self):
        with self.assertRaisesRegex(DatasetError, "missing file"):
            load_split(self.root, "train")


class InspectTests(DatasetFixture):
    def test_summary_mentions_the_counts(self):
        text = "\n".join(summarize(load_split(self.root, "test")))
        self.assertIn("documents:             3", text)
        self.assertIn("queries (judged):      2", text)
        self.assertIn("judgments:             3", text)
        self.assertIn("documents w/o title:   1", text)

    def test_size_check_reports_mismatches(self):
        split = load_split(self.root, "test")
        self.assertEqual(check_sizes(split, 3, 2), [])
        problems = check_sizes(split, 5183, 300)
        self.assertEqual(len(problems), 2)


if __name__ == "__main__":
    unittest.main()