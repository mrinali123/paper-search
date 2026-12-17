import unittest

from paper_search import citations as module
from paper_search.citations import (
    INVALID,
    SUPPORT_THRESHOLD,
    UNCITED,
    WEAK,
    CitationReport,
    SentenceCheck,
    check_citations,
    parse_citations,
    split_sentences,
)
from paper_search.rag_prompt import NO_ANSWER, Passage

ASPIRIN = Passage(1, "d1", "Aspirin", "Aspirin lowers PGE2 in cells")        # content words: aspirin lower pge2 cell
STATIN = Passage(2, "d2", "Statins", "Statins reduce cholesterol")           # content words: statin reduc cholesterol
PASSAGES = [ASPIRIN, STATIN]


def check(text, passages=PASSAGES, **kw):
    return check_citations(text, passages, **kw)


class ParseCitationsTests(unittest.TestCase):
    def test_the_understood_forms(self):
        cases = {
            "a [1]": {1}, "a [1][2]": {1, 2}, "a [1, 2]": {1, 2}, "a [ 3 ]": {3}, "a [1,2,3]": {1, 2, 3},
            "a [1] b [2].": {1, 2}, "a [10]": {10}, "a [01]": {1}, "none here": set(),
        }
        for text, expected in cases.items():
            self.assertEqual(parse_citations(text), expected, text)

    def test_things_that_are_not_citations(self):
        for text in ("a [1-3]", "a [abc]", "a []", "a [1.5]", "a (1)", "a [1 2]", "a [,1]", "a [-1]", "a 1"):
            self.assertEqual(parse_citations(text), set(), text)


class SplitSentencesTests(unittest.TestCase):
    def test_plain_sentences(self):
        self.assertEqual(split_sentences("One is here. Two is here! Three is here? Four"),
                         ["One is here.", "Two is here!", "Three is here?", "Four"])

    def test_a_citation_before_the_full_stop_stays_in_its_sentence(self):
        self.assertEqual(split_sentences("A is true [1]. B is true [2]."), ["A is true [1].", "B is true [2]."])

    def test_a_citation_after_the_full_stop_moves_back_to_its_sentence(self):
        self.assertEqual(split_sentences("A is true. [1] B is true. [2][3]"), ["A is true. [1]", "B is true. [2][3]"])
        self.assertEqual(split_sentences("A is true. [1, 2] B"), ["A is true. [1, 2]", "B"])

    def test_a_leading_citation_with_nothing_before_it_is_kept(self):
        self.assertEqual(split_sentences("[1] starts here."), ["[1] starts here."])

    def test_lines_and_bullets(self):
        text = "- First claim [1]\n* Second claim [2]\n\n3. Third claim [1]\n4) Fourth claim\n\u2022 Fifth claim"
        self.assertEqual(split_sentences(text), ["First claim [1]", "Second claim [2]", "Third claim [1]",
                                                 "Fourth claim", "Fifth claim"])

    def test_extra_whitespace_and_empty_text(self):
        self.assertEqual(split_sentences("  A  b.   C d.  "), ["A  b.", "C d."])
        self.assertEqual(split_sentences(""), [])
        self.assertEqual(split_sentences(" \n \n"), [])


class StructureTests(unittest.TestCase):
    def test_a_clean_answer(self):
        report = check("Aspirin lowers PGE2 in cells [1]. Statins reduce cholesterol [2].")
        self.assertTrue(report.ok and report.checked)
        self.assertEqual([s.cited for s in report.sentences], [(1,), (2,)])
        self.assertEqual(report.problems, [])
        self.assertEqual(report.threshold, SUPPORT_THRESHOLD)

    def test_an_uncited_claim_is_flagged(self):
        report = check("Aspirin lowers PGE2 in cells [1]. Statins reduce cholesterol.")
        self.assertFalse(report.ok)
        self.assertEqual(report.problems, [("Statins reduce cholesterol.", UNCITED)])
        self.assertEqual(report.sentences[1].support, None)

    def test_a_short_sentence_needs_no_citation(self):
        report = check("Yes. Aspirin lowers PGE2 in cells [1].")
        self.assertTrue(report.ok)
        self.assertEqual(report.sentences[0].problems, ())

    def test_the_length_that_needs_a_citation_is_three_content_words(self):
        self.assertEqual(module.MIN_CONTENT_TOKENS, 3)
        self.assertEqual(check("Aspirin works fine.").problems, [("Aspirin works fine.", UNCITED)])   # aspirin work fine
        self.assertEqual(check("Aspirin works.").problems, [])                                         # 2 words

    def test_a_citation_to_a_source_that_does_not_exist(self):
        report = check("Aspirin lowers PGE2 in cells [9].")
        self.assertEqual(report.problems, [("Aspirin lowers PGE2 in cells [9].", INVALID)])
        self.assertEqual((report.sentences[0].cited, report.sentences[0].invalid), ((), (9,)))
        self.assertIsNone(report.sentences[0].support)

    def test_zero_is_not_a_source(self):
        self.assertEqual([c for _, c in check("Aspirin lowers PGE2 in cells [0].").problems], [INVALID])

    def test_a_short_sentence_with_a_bad_number_is_still_flagged(self):
        self.assertEqual([c for _, c in check("It is great [9].").problems], [INVALID])

    def test_a_mix_of_good_and_bad_numbers_is_flagged_and_supported_by_the_good_one(self):
        report = check("Aspirin lowers PGE2 in cells [1][9].")
        self.assertEqual([c for _, c in report.problems], [INVALID])
        self.assertEqual(report.sentences[0].cited, (1,))
        self.assertEqual(report.sentences[0].support, 1.0)

    def test_numbers_are_reported_sorted(self):
        report = check("Aspirin statins [2][1][9][7].")
        self.assertEqual((report.sentences[0].cited, report.sentences[0].invalid), ((1, 2), (7, 9)))

    def test_valid_numbers_are_reported_sorted_even_when_cited_out_of_order(self):
        passages = [Passage(n, f"d{n}", "T", "aspirin") for n in (1, 9, 17)]
        report = check("Aspirin aspirin aspirin [17][9][1].", passages)
        self.assertEqual(report.sentences[0].cited, (1, 9, 17))

    def test_a_range_counts_as_uncited(self):
        self.assertEqual([c for _, c in check("Aspirin lowers PGE2 in cells [1-2].").problems], [UNCITED])

    def test_a_citation_after_the_full_stop_counts(self):
        self.assertTrue(check("Aspirin lowers PGE2 in cells. [1]").ok)

    def test_bullets_are_checked_one_by_one(self):
        report = check("- Aspirin lowers PGE2 in cells [1]\n- Statins reduce cholesterol")
        self.assertEqual([c for _, c in report.problems], [UNCITED])


class SupportTests(unittest.TestCase):
    def test_full_partial_and_no_support(self):
        report = check("Aspirin lowers PGE2 in cells [1]. Aspirin lowers insulin in blood glucose [1]. Zebras gallop wildly [1].")
        self.assertEqual(report.sentences[0].support, 1.0)
        self.assertEqual(report.sentences[1].support, 0.4)              # aspirin lower | insulin blood glucos
        self.assertEqual(report.sentences[2].support, 0.0)
        self.assertEqual([c for _, c in report.problems], [WEAK, WEAK])
        self.assertEqual(report.problems[0][0], "Aspirin lowers insulin in blood glucose [1].")

    def test_only_the_cited_sources_count(self):
        report = check("Statins reduce cholesterol [1].")                 # the words are in source 2, not 1
        self.assertEqual(report.sentences[0].support, 0.0)
        self.assertEqual([c for _, c in report.problems], [WEAK])
        self.assertTrue(check("Statins reduce cholesterol [2].").ok)

    def test_several_citations_pool_their_sources(self):
        report = check("Aspirin lowers PGE2 and statins reduce cholesterol [1][2].")
        self.assertEqual(report.sentences[0].support, 1.0)
        report = check("Aspirin lowers PGE2 and statins reduce cholesterol daily [1].")
        self.assertAlmostEqual(report.sentences[0].support, 3 / 7)      # aspirin lower pge2 | statin reduc cholesterol daili

    def test_citation_marks_are_not_counted_as_words(self):
        passage = Passage(1, "d", "T", "aspirin lowers pge2")
        self.assertEqual(check("Aspirin lowers PGE2 [1].", [passage]).sentences[0].support, 1.0)

    def test_the_title_counts_as_source_text(self):
        passage = Passage(1, "d", "Aspirin lowers PGE2", "nothing relevant")
        self.assertEqual(check("Aspirin lowers PGE2 [1].", [passage]).sentences[0].support, 1.0)

    def test_stemming_matches_word_forms(self):
        passage = Passage(1, "d", "T", "cell lowered statin levels")
        self.assertEqual(check("Cells lower statins levels [1].", [passage]).sentences[0].support, 1.0)

    def test_numbers_are_content_words(self):
        passage = Passage(1, "d", "T", "above 30 ng ml allows benefits")
        self.assertEqual(check("Above 30 allows benefits [1].", [passage]).sentences[0].support, 1.0)
        self.assertLess(check("Above 99 allows benefits [1].", [passage]).sentences[0].support, 1.0)

    def test_repeated_words_count_once(self):
        passage = Passage(1, "d", "T", "bone")
        self.assertEqual(check("Bone bone bone health [1].", [passage]).sentences[0].support, 0.5)

    def test_the_threshold_decides_and_the_boundary_passes(self):
        text = "Aspirin lowers insulin in blood glucose [1]."              # support 0.4
        self.assertEqual(check(text, threshold=0.4).problems, [])
        self.assertEqual([c for _, c in check(text, threshold=0.41).problems], [WEAK])
        self.assertEqual(check(text, threshold=0).problems, [])
        self.assertEqual([c for _, c in check(text, threshold=1).problems], [WEAK])
        self.assertEqual(check(text, threshold=0.4).threshold, 0.4)

    def test_a_short_cited_claim_is_checked_too(self):
        passage = Passage(1, "d", "Vitamin D", "bone health")
        report = check("It cures cancer [1].", [passage])
        self.assertEqual([c for _, c in report.problems], [WEAK])
        self.assertEqual(report.sentences[0].support, 0.0)

    def test_a_sentence_with_only_common_words_gets_no_support_score(self):
        report = check("It is what it is [1].")
        self.assertEqual((report.sentences[0].support, report.problems), (None, []))

    def test_a_source_that_says_the_opposite_is_not_caught(self):
        """Documents the known limit: the check is about words, not meaning."""
        passage = Passage(1, "d", "T", "Aspirin does not lower PGE2 in cells")
        self.assertTrue(check("Aspirin lowers PGE2 in cells [1].", [passage]).ok)

    def test_the_default_threshold_is_the_module_constant(self):
        self.assertEqual(SUPPORT_THRESHOLD, 0.8)


class RefusalAndInputTests(unittest.TestCase):
    def test_a_refusal_has_nothing_to_check(self):
        for text in (NO_ANSWER, NO_ANSWER.upper(), f'"{NO_ANSWER}"'):
            report = check(text)
            self.assertEqual((report.sentences, report.checked, report.ok, report.problems), ((), False, True, []))

    def test_a_refusal_with_no_sources_is_fine_but_an_answer_with_no_sources_is_all_invalid(self):
        self.assertTrue(check(NO_ANSWER, []).ok)
        report = check("Aspirin lowers PGE2 in cells [1].", [])
        self.assertEqual([c for _, c in report.problems], [INVALID])

    def test_an_answer_with_no_sources_and_no_citation_is_uncited(self):
        self.assertEqual([c for _, c in check("Aspirin lowers PGE2 in cells.", []).problems], [UNCITED])

    def test_bad_answers(self):
        for bad in ("", "   \n", None, 5, ["x"]):
            with self.assertRaises(ValueError, msg=repr(bad)):
                check(bad)

    def test_bad_thresholds(self):
        for bad in (-0.1, 1.1, True, "0.5", None):
            with self.assertRaisesRegex(ValueError, "threshold", msg=repr(bad)):
                check("Aspirin lowers PGE2 in cells [1].", threshold=bad)

    def test_two_sources_with_the_same_number(self):
        with self.assertRaisesRegex(ValueError, "numbered 1"):
            check("x", [ASPIRIN, Passage(1, "d9", "T", "x")])

    def test_the_same_input_gives_the_same_report(self):
        text = "Aspirin lowers PGE2 in cells [1]. Statins reduce cholesterol."
        self.assertEqual(check(text), check(text))

    def test_report_types(self):
        report = check("Aspirin lowers PGE2 in cells [1].")
        self.assertIsInstance(report, CitationReport)
        self.assertIsInstance(report.sentences[0], SentenceCheck)
        self.assertIsInstance(report.sentences, tuple)
        self.assertIsInstance(report.sentences[0].problems, tuple)

    def test_problems_are_listed_in_order_with_each_code(self):
        report = check("Zebras gallop wildly [9][1]. Statins reduce cholesterol.")
        self.assertEqual(report.problems, [("Zebras gallop wildly [9][1].", INVALID),
                                          ("Zebras gallop wildly [9][1].", WEAK),
                                          ("Statins reduce cholesterol.", UNCITED)])


if __name__ == "__main__":
    unittest.main()