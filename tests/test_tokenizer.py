import unittest

from paper_search.data import Document, Split
from paper_search.inspect_tokens import summarize
from paper_search.tokenizer import STOP_WORDS, tokenize


class TokenizeTests(unittest.TestCase):
    def test_lowercases_and_splits_on_spaces(self):
        self.assertEqual(tokenize("Gene Expression Changes"), ["gene", "expression", "changes"])

    def test_punctuation_separates_tokens(self):
        self.assertEqual(tokenize("cells, tissue; (organs)."), ["cells", "tissue", "organs"])

    def test_hyphens_and_underscores_separate_tokens(self):
        self.assertEqual(tokenize("IL-6 and TNF_alpha"), ["il", "6", "tnf", "alpha"])

    def test_letters_followed_by_digits_stay_together(self):
        self.assertEqual(tokenize("p53 mutations"), ["p53", "mutations"])

    def test_decimal_numbers_split_at_the_dot(self):
        self.assertEqual(tokenize("p < 0.05"), ["p", "0", "05"])

    def test_repeats_are_kept_in_order(self):
        self.assertEqual(tokenize("cell cell tissue cell"), ["cell", "cell", "tissue", "cell"])

    def test_unicode_letters_are_kept(self):
        self.assertEqual(tokenize("Müller β-catenin"), ["müller", "β", "catenin"])

    def test_unicode_look_alikes_are_normalised(self):
        # The "fi" ligature and full-width digits become plain characters.
        self.assertEqual(tokenize("ﬁbrosis ２０２０"), ["fibrosis", "2020"])

    def test_empty_and_symbol_only_text_give_no_tokens(self):
        self.assertEqual(tokenize(""), [])
        self.assertEqual(tokenize("   \n\t "), [])
        self.assertEqual(tokenize("!!! --- ???"), [])

    def test_does_not_mutate_or_depend_on_surrounding_whitespace(self):
        self.assertEqual(tokenize("  cell\n\ttissue  "), ["cell", "tissue"])

    def test_non_string_input_is_rejected(self):
        for bad in (None, 5, ["cell"], b"cell"):
            with self.assertRaises(TypeError):
                tokenize(bad)


class StopWordTests(unittest.TestCase):
    def test_common_words_are_removed_by_default(self):
        self.assertEqual(tokenize("The role of the gene in a cell"), ["role", "gene", "cell"])

    def test_stop_words_can_be_kept(self):
        self.assertEqual(
            tokenize("the role of the gene", remove_stopwords=False),
            ["the", "role", "of", "the", "gene"],
        )

    def test_negations_are_kept_on_purpose(self):
        for word in ("no", "not", "nor"):
            self.assertNotIn(word, STOP_WORDS)
        self.assertEqual(tokenize("Vitamin D does not reduce risk"), ["vitamin", "d", "not", "reduce", "risk"])

    def test_stop_word_list_is_lowercase_single_words(self):
        for word in STOP_WORDS:
            self.assertEqual(word, word.casefold())
            self.assertEqual(tokenize(word, remove_stopwords=False), [word])

    def test_stop_words_are_matched_after_lowercasing(self):
        self.assertEqual(tokenize("THE Cell"), ["cell"])

    def test_text_made_only_of_stop_words_gives_no_tokens(self):
        self.assertEqual(tokenize("the of and"), [])


class InspectTokensTests(unittest.TestCase):
    def test_summary_counts_are_correct(self):
        corpus = {
            "1": Document("1", "Cell biology", "The cell divides."),
            "2": Document("2", "Gene", "The gene and the cell."),
        }
        split = Split("test", corpus, {"q1": "Does the cell divide?"}, {"q1": {"1": 1}})
        lines = summarize(split)
        text = "\n".join(lines)
        # doc 1 tokens: cell, biology, cell, divides (4). doc 2: gene, gene, cell (3).
        self.assertIn("documents:               2", text)
        self.assertIn("total tokens:            7", text)
        self.assertIn("distinct tokens:         4", text)  # cell, biology, divides, gene
        self.assertIn("cell (3)", text)
        self.assertIn("['cell', 'divide']", text)  # "does" and "the" are stop words


if __name__ == "__main__":
    unittest.main()