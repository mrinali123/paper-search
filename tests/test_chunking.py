import time
import unittest

from paper_search.chunking import (MAX_CHARS, MAX_WORDS, OVERLAP_WORDS, chunk_key, chunk_text, dedupe)


def sentences(count, words_each=10, start=0):
    """count sentences of words_each distinct words each: 'w0 w1 ... w9.' 'w10 ... w19.'"""
    out = []
    for i in range(count):
        base = start + i * words_each
        out.append(" ".join(f"w{base + j}" for j in range(words_each)) + ".")
    return out


def words_of(text):
    return text.replace(".", " ").split()


class ChunkTextTests(unittest.TestCase):
    def test_empty_and_blank_texts_give_no_chunks(self):
        for text in ("", " ", "\n\n\t  \r\n", "---", "***\n\n___", "!!! ... ???"):
            self.assertEqual(chunk_text(text), [], repr(text))

    def test_a_short_text_is_one_chunk_with_spaces_flattened(self):
        self.assertEqual(chunk_text("Hello   world.\nSecond\tline here."), ["Hello world. Second line here."])

    def test_the_text_must_be_a_string(self):
        for bad in (None, 5, b"bytes", ["a"]):
            with self.assertRaises(TypeError):
                chunk_text(bad)

    def test_the_settings_are_checked(self):
        for kwargs in ({"max_words": 0}, {"max_words": -1}, {"max_words": 1.5}, {"max_words": "5"}, {"max_words": True},
                       {"max_chars": 0}, {"max_chars": None}, {"overlap_words": -1}, {"overlap_words": 180},
                       {"overlap_words": True}, {"max_words": 10, "overlap_words": 10}):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                chunk_text("some text.", **kwargs)
        chunk_text("some text.", max_words=2, overlap_words=1)
        chunk_text("some text.", max_words=1, overlap_words=0)

    def test_sentences_are_packed_up_to_the_word_limit(self):
        text = " ".join(sentences(6))                                  # 6 sentences of 10 words
        chunks = chunk_text(text, max_words=30, max_chars=10_000, overlap_words=0)
        self.assertEqual([len(c.split()) for c in chunks], [30, 30])
        chunks = chunk_text(text, max_words=25, max_chars=10_000, overlap_words=0)
        self.assertEqual([len(c.split()) for c in chunks], [20, 20, 20])

    def test_exactly_at_the_word_limit_fits_and_one_more_does_not(self):
        self.assertEqual(len(chunk_text(" ".join(sentences(2)), max_words=20, max_chars=10_000, overlap_words=0)), 1)
        self.assertEqual(len(chunk_text(" ".join(sentences(2)), max_words=19, max_chars=10_000, overlap_words=0)), 2)

    def test_the_character_limit_is_enforced_too(self):
        text = " ".join(["abcdefghij."] * 30)                           # 30 one-word sentences of 11 characters
        chunks = chunk_text(text, max_words=1000, max_chars=100, overlap_words=0)
        self.assertTrue(all(len(c) <= 100 for c in chunks))
        self.assertEqual([len(c.split()) for c in chunks], [8] * 3 + [6])    # 8 * 11 + 7 spaces = 95 <= 100 < 107

    def test_exactly_at_the_character_limit_fits(self):
        self.assertEqual(len(chunk_text("aaaaa. bbbbb.", max_chars=13, max_words=100, overlap_words=0)), 1)
        self.assertEqual(len(chunk_text("aaaaa. bbbbb.", max_chars=12, max_words=100, overlap_words=0)), 2)

    def test_overlap_repeats_the_last_sentence_in_the_next_chunk(self):
        text = " ".join(sentences(6))
        chunks = chunk_text(text, max_words=30, max_chars=10_000, overlap_words=10)
        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[0].split()[-10:], chunks[1].split()[:10])     # w20..w29 is repeated
        self.assertEqual(len(chunks[1].split()), 30)

    def test_overlap_is_whole_sentences_only(self):
        text = " ".join(sentences(6))
        chunks = chunk_text(text, max_words=30, max_chars=10_000, overlap_words=19)    # only one 10-word sentence fits in 19
        self.assertEqual(chunks[1].split()[:10], chunks[0].split()[-10:])
        self.assertNotEqual(chunks[1].split()[:20], chunks[0].split()[-20:])

    def test_overlap_that_leaves_no_room_is_dropped(self):
        small, big = sentences(1)[0], " ".join(f"b{i}" for i in range(175)) + "."
        chunks = chunk_text(small + " " + big, max_words=180, max_chars=100_000, overlap_words=30)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(len(chunks[1].split()), 175)
        self.assertTrue(all(len(c.split()) <= 180 for c in chunks))

    def test_nothing_is_lost_and_order_is_kept(self):
        text = " ".join(sentences(200, words_each=7))
        chunks = chunk_text(text, max_words=40, max_chars=10_000, overlap_words=10)
        self.assertGreater(len(chunks), 10)
        covered = []
        for chunk in chunks:
            covered += [w for w in words_of(chunk) if w not in set(covered[-60:])]
        self.assertEqual(covered, words_of(text))

    def test_every_chunk_obeys_both_limits_on_messy_input(self):
        pieces = ["word " * 500, "x" * 5000, " ".join(sentences(50)), "\n\n\n", "A. B. C. D.", "u" * 1399, "u" * 1400, "u" * 1401]
        text = "\n\n".join(pieces)
        chunks = chunk_text(text)
        self.assertTrue(chunks)
        for chunk in chunks:
            self.assertLessEqual(len(chunk.split()), MAX_WORDS)
            self.assertLessEqual(len(chunk), MAX_CHARS)
            self.assertEqual(chunk, " ".join(chunk.split()))

    def test_a_long_sentence_without_punctuation_is_split_by_words(self):
        text = " ".join(f"t{i}" for i in range(500))
        chunks = chunk_text(text, max_words=100, max_chars=10_000, overlap_words=0)
        self.assertEqual([len(c.split()) for c in chunks], [100] * 5)
        self.assertEqual(" ".join(chunks), text)

    def test_one_huge_word_is_cut_by_characters(self):
        chunks = chunk_text("q" * 3500, max_chars=1000, overlap_words=0)
        self.assertEqual([len(c) for c in chunks], [1000, 1000, 1000, 500])
        self.assertEqual("".join(chunks), "q" * 3500)

    def test_a_huge_word_between_normal_words(self):
        chunks = chunk_text("start " + "z" * 2000 + " end", max_chars=1000, overlap_words=0)
        self.assertTrue(all(len(c) <= 1000 for c in chunks))
        self.assertIn("start", chunks[0])
        self.assertIn("end", chunks[-1])
        self.assertEqual(sum(c.count("z") for c in chunks), 2000)

    def test_blank_lines_end_a_sentence(self):
        chunks = chunk_text("Title without a dot\n\nBody starts here", max_words=3, max_chars=10_000, overlap_words=0)
        self.assertEqual(" ".join(chunks).split(), "Title without a dot Body starts here".split())
        one = chunk_text("Title without a dot\n\nBody starts here", max_words=4, max_chars=10_000, overlap_words=0)
        self.assertEqual(one, ["Title without a dot", "Body starts here"])

    def test_windows_and_mac_line_endings(self):
        self.assertEqual(chunk_text("one two.\r\n\r\nthree four.\r\nfive"), ["one two. three four. five"])
        self.assertEqual(chunk_text("one\rtwo"), ["one two"])

    def test_unicode_text(self):
        text = "Ünïcödé café 日本語のテキスト. Ещё предложение здесь. 😀 emoji here."
        chunks = chunk_text(text)
        self.assertEqual(len(chunks), 1)
        self.assertIn("日本語のテキスト", chunks[0])
        self.assertIn("😀", chunks[0])

    def test_chunks_with_no_letters_or_digits_are_dropped(self):
        text = "Real words here.\n\n-------------\n\n=====\n\nMore real words."
        self.assertEqual(chunk_text(text), ["Real words here. ------------- ===== More real words."])
        self.assertEqual(chunk_text("- - - - -", max_words=2, overlap_words=0), [])

    def test_a_blank_line_is_a_border_even_without_punctuation(self):
        chunks = chunk_text("one two three\n\nfour five six", max_words=4, max_chars=10_000, overlap_words=0)
        self.assertEqual(chunks, ["one two three", "four five six"])

    def test_the_character_limit_when_splitting_a_long_sentence_is_exact(self):
        words = " ".join(["aaaa"] * 4)                                   # no punctuation: split by words
        self.assertEqual(chunk_text(words, max_words=100, max_chars=14, overlap_words=0), ["aaaa aaaa aaaa", "aaaa"])
        self.assertEqual(chunk_text(words, max_words=100, max_chars=13, overlap_words=0), ["aaaa aaaa", "aaaa aaaa"])
        eight = " ".join(["aaaa"] * 8)
        self.assertEqual([len(c.split()) for c in chunk_text(eight, max_words=100, max_chars=14, overlap_words=0)], [3, 3, 2])

    def test_the_character_limit_is_exact_for_a_chunk_that_starts_with_overlap(self):
        text = "aaaaa. bbbbb. ccccc. ddddd. eeeee. fffff. ggggg."
        chunks = chunk_text(text, max_words=100, max_chars=20, overlap_words=1)
        self.assertEqual(chunks, ["aaaaa. bbbbb. ccccc.", "ccccc. ddddd. eeeee.", "eeeee. fffff. ggggg."])

    def test_the_word_limit_is_exact_for_a_chunk_that_starts_with_overlap(self):
        chunks = chunk_text("a. b. c. d e.", max_words=3, max_chars=10_000, overlap_words=1)
        self.assertEqual(chunks, ["a. b. c.", "c. d e."])

    def test_when_the_overlap_must_shrink_the_oldest_sentence_goes_first(self):
        chunks = chunk_text("p. q. r. s t u v.", max_words=5, max_chars=10_000, overlap_words=2)
        self.assertEqual(chunks, ["p. q. r.", "r. s t u v."])

    def test_overlap_keeps_its_sentences_in_order(self):
        text = " ".join(sentences(6))
        chunks = chunk_text(text, max_words=30, max_chars=10_000, overlap_words=20)
        self.assertEqual(chunks[1].split()[:20], chunks[0].split()[-20:])

    def test_word_counts_of_split_pieces_are_exact(self):
        long_sentence = " ".join(f"t{i}" for i in range(198)) + "."
        chunks = chunk_text(long_sentence + " x y.", max_words=100, max_chars=10_000, overlap_words=0)
        self.assertEqual([len(c.split()) for c in chunks], [100, 100])

    def test_the_type_error_says_what_is_wrong(self):
        with self.assertRaisesRegex(TypeError, "must be a string"):
            chunk_text(5)

    def test_the_default_settings(self):
        self.assertEqual((MAX_WORDS, MAX_CHARS, OVERLAP_WORDS), (180, 1400, 30))
        chunks = chunk_text(" ".join(sentences(100)))
        self.assertEqual([len(c.split()) for c in chunks][:3], [180, 180, 180])

    def test_it_is_deterministic(self):
        text = " ".join(sentences(300, words_each=9))
        self.assertEqual(chunk_text(text), chunk_text(text))

    def test_it_stays_fast_on_a_big_text(self):
        text = " ".join(sentences(100_000, words_each=10))          # about 7 MB
        start = time.perf_counter()
        chunks = chunk_text(text)
        self.assertLess(time.perf_counter() - start, 15)
        self.assertGreater(len(chunks), 5000)

    def test_it_stays_fast_on_one_giant_word(self):
        start = time.perf_counter()
        chunks = chunk_text("a" * 5_000_000)
        self.assertLess(time.perf_counter() - start, 10)
        self.assertEqual(len(chunks), 5_000_000 // MAX_CHARS + 1)


class DedupeTests(unittest.TestCase):
    def test_exact_repeats_are_dropped_keeping_the_first(self):
        kept, dropped = dedupe(["alpha beta", "gamma", "alpha beta", "delta", "gamma"])
        self.assertEqual((kept, dropped), (["alpha beta", "gamma", "delta"], 2))

    def test_case_punctuation_and_spacing_do_not_matter(self):
        kept, dropped = dedupe(["Page 1 of the Report.", "page 1 OF the report", "  Page   1\nof the report!!! "])
        self.assertEqual((kept, dropped), (["Page 1 of the Report."], 2))

    def test_one_different_word_is_a_different_chunk(self):
        kept, dropped = dedupe(["page 1 of the report", "page 2 of the report"])
        self.assertEqual((len(kept), dropped), (2, 0))

    def test_word_order_matters(self):
        self.assertEqual(dedupe(["a b", "b a"])[1], 0)

    def test_words_that_only_look_joined_are_different(self):
        self.assertEqual(dedupe(["ab c", "a bc"])[1], 0)

    def test_look_alike_unicode_is_the_same(self):
        self.assertEqual(dedupe(["ﬁnal ｒeport", "final report"])[1], 1)

    def test_underscores_and_hyphens_separate_words(self):
        self.assertEqual(dedupe(["il-6 level", "il 6 level", "IL_6 LEVEL"])[1], 2)

    def test_empty_inputs(self):
        self.assertEqual(dedupe([]), ([], 0))
        self.assertEqual(dedupe(["x"]), (["x"], 0))

    def test_items_can_be_objects_with_a_text_function(self):
        items = [("a.txt", "same words"), ("b.txt", "Same words!"), ("c.txt", "other")]
        kept, dropped = dedupe(items, text=lambda item: item[1])
        self.assertEqual((kept, dropped), ([("a.txt", "same words"), ("c.txt", "other")], 1))

    def test_the_order_of_what_is_kept_is_the_input_order(self):
        kept, _ = dedupe(["c", "a", "b", "a", "c"])
        self.assertEqual(kept, ["c", "a", "b"])

    def test_keys(self):
        self.assertEqual(chunk_key("A b."), chunk_key("a   B"))
        self.assertNotEqual(chunk_key("a b"), chunk_key("a c"))
        self.assertIsInstance(chunk_key("x"), bytes)
        self.assertEqual(len(chunk_key("x")), 32)

    def test_a_whole_repeated_chunk_is_removed_but_a_repeat_glued_to_other_text_is_not(self):
        header = "Annual Report 2026"
        glued = [chunk_text(f"{header}\n\n{' '.join(sentences(5, start=100 * page))}", max_words=60, overlap_words=0)
                 for page in range(4)]
        self.assertEqual([len(c) for c in glued], [1, 1, 1, 1])       # the header shares a chunk with its page
        self.assertEqual(dedupe([c[0] for c in glued])[1], 0)         # so these four are different chunks (a known limit)
        alone = chunk_text("\n\n".join(f"{header}\n\n{' '.join(sentences(5, start=100 * page))}" for page in range(4)),
                           max_words=3, overlap_words=0)
        self.assertEqual(dedupe(alone)[0].count(header), 1)           # chunks that are the header alone are deduped


if __name__ == "__main__":
    unittest.main()