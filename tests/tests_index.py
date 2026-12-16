import random
import unittest
from collections import Counter

from paper_search.data import Document
from paper_search.index import InvertedIndex
from paper_search.inspect_index import describe_term, summarize
from paper_search.tokenizer import tokenize


def make_corpus(texts):
    """{id: text} -> {id: Document}, with the whole text as the abstract and no title."""
    return {doc_id: Document(doc_id, "", text) for doc_id, text in texts.items()}


class SmallCorpusTests(unittest.TestCase):
    def setUp(self):
        # d3 is made only of stop words, so it has no tokens.
        self.index = InvertedIndex.build(
            make_corpus({"d1": "cell cell tissue", "d2": "tissue gene", "d3": "the of"})
        )

    def test_counts_and_lengths(self):
        self.assertEqual(self.index.num_docs, 3)
        self.assertEqual(self.index.doc_length("d1"), 3)
        self.assertEqual(self.index.doc_length("d2"), 2)
        self.assertEqual(self.index.doc_length("d3"), 0)
        self.assertAlmostEqual(self.index.avg_doc_length, 5 / 3)

    def test_postings_hold_document_and_term_frequency(self):
        self.assertEqual(self.index.postings("cell"), (("d1", 2),))
        self.assertEqual(self.index.postings("gene"), (("d2", 1),))

    def test_postings_follow_corpus_order(self):
        self.assertEqual(self.index.postings("tissue"), (("d1", 1), ("d2", 1)))

    def test_document_frequency(self):
        self.assertEqual(self.index.doc_freq("tissue"), 2)
        self.assertEqual(self.index.doc_freq("cell"), 1)

    def test_unknown_term_is_empty_not_an_error(self):
        self.assertEqual(self.index.postings("zebra"), ())
        self.assertEqual(self.index.doc_freq("zebra"), 0)

    def test_empty_document_is_counted_but_never_in_postings(self):
        for term in self.index.terms():
            self.assertNotIn("d3", [doc_id for doc_id, _ in self.index.postings(term)])

    def test_vocabulary(self):
        self.assertEqual(set(self.index.terms()), {"cell", "tissue", "gene"})
        self.assertEqual(self.index.vocabulary_size, 3)

    def test_postings_cannot_be_modified_by_callers(self):
        self.assertIsInstance(self.index.postings("tissue"), tuple)

    def test_unknown_document_length_is_an_error(self):
        with self.assertRaises(KeyError):
            self.index.doc_length("nope")


class BuildTests(unittest.TestCase):
    def test_empty_corpus_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "empty corpus"):
            InvertedIndex.build({})

    def test_title_and_abstract_are_both_indexed(self):
        corpus = {"d1": Document("d1", "Zebra", "stripes")}
        index = InvertedIndex.build(corpus)
        self.assertEqual(index.postings("zebra"), (("d1", 1),))
        self.assertEqual(index.postings("stripes"), (("d1", 1),))

    def test_a_different_tokenizer_can_be_used(self):
        corpus = make_corpus({"d1": "the cell"})
        index = InvertedIndex.build(corpus, tokenizer=lambda text: tokenize(text, remove_stopwords=False))
        self.assertEqual(index.postings("the"), (("d1", 1),))

    def test_matches_slow_counting_on_random_corpora(self):
        """Compare against the simplest possible method: count every word in every document."""
        rng = random.Random(7)
        vocabulary = [f"w{i}" for i in range(30)]
        for _ in range(100):
            texts = {
                f"d{i}": " ".join(rng.choice(vocabulary) for _ in range(rng.randint(0, 25)))
                for i in range(rng.randint(1, 12))
            }
            index = InvertedIndex.build(make_corpus(texts))
            counts = {doc_id: Counter(tokenize(text)) for doc_id, text in texts.items()}

            self.assertEqual(index.num_docs, len(texts))
            for doc_id, counter in counts.items():
                self.assertEqual(index.doc_length(doc_id), sum(counter.values()))
            for term in vocabulary:
                expected = tuple(
                    (doc_id, counter[term]) for doc_id, counter in counts.items() if counter[term] > 0
                )
                self.assertEqual(index.postings(term), expected)
                self.assertEqual(index.doc_freq(term), len(expected))
            total_tokens = sum(sum(c.values()) for c in counts.values())
            self.assertAlmostEqual(index.avg_doc_length, total_tokens / len(texts))
            # Every token is accounted for exactly once.
            all_in_postings = sum(frequency for term in index.terms() for _, frequency in index.postings(term))
            self.assertEqual(all_in_postings, total_tokens)


class InspectIndexTests(unittest.TestCase):
    def setUp(self):
        self.index = InvertedIndex.build(
            make_corpus({"d1": "cell cell tissue", "d2": "tissue gene", "d3": "the of"})
        )

    def test_summary(self):
        text = "\n".join(summarize(self.index))
        self.assertIn("documents:                 3", text)
        self.assertIn("vocabulary (distinct):     3", text)
        self.assertIn("postings entries (total):  4", text)  # cell:1 + tissue:2 + gene:1
        self.assertIn("terms in only 1 document:  2", text)  # cell, gene
        self.assertIn("tissue (2)", text)

    def test_describe_term(self):
        lines = describe_term(self.index, "tissue")
        self.assertEqual(lines[0], "term 'tissue': in 2 documents")
        self.assertIn("doc d1: appears 1 time(s), document length 3", lines[1])

    def test_describe_unknown_term(self):
        self.assertEqual(describe_term(self.index, "zebra"), ["term 'zebra': in 0 documents"])

    def test_describe_term_truncates_long_lists(self):
        corpus = make_corpus({f"d{i}": "cell" for i in range(8)})
        lines = describe_term(InvertedIndex.build(corpus), "cell", show=3)
        self.assertEqual(lines[-1], "  ... and 5 more")


if __name__ == "__main__":
    unittest.main()