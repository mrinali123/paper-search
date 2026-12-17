import time
import unittest
from unittest import mock

from paper_search import pdf_text
from paper_search import upload_check as module
from paper_search.upload_check import (ALLOWED_TYPES, MAX_FILE_BYTES, MAX_FILES, MAX_NAME_OUT, MAX_TOTAL_BYTES,
                                       Upload, UploadError, clean_name, file_type, read_upload, read_uploads)

from tests.pdf_files import make_pdf

MB = 1024 * 1024


class CleanNameTests(unittest.TestCase):
    def test_normal_names_stay_as_they_are(self):
        for name in ("notes.txt", "My Paper (final).md", "a_b-c.TXT", "résumé 日本語.txt", "x.y.z.txt", "v1.2.md"):
            self.assertEqual(clean_name(name), name)

    def test_only_the_last_part_of_a_path_is_kept(self):
        self.assertEqual(clean_name("../../etc/passwd.txt"), "passwd.txt")
        self.assertEqual(clean_name("C:\\Users\\me\\notes.TXT"), "notes.TXT")
        self.assertEqual(clean_name("a/b\\c.md"), "c.md")
        self.assertEqual(clean_name("/abs/path/file.txt"), "file.txt")
        self.assertEqual(clean_name("..\\..\\win.txt"), "win.txt")

    def test_unusual_characters_become_underscores(self):
        self.assertEqual(clean_name("report<script>.txt"), "report_script_.txt")
        self.assertEqual(clean_name("a&b;c|d$e`f.txt"), "a_b_c_d_e_f.txt")
        self.assertEqual(clean_name("quote\"s'.md"), "quote_s_.md")
        self.assertEqual(clean_name("a\u00a0b.txt"), "a_b.txt")           # a no-break space

    def test_spaces_are_collapsed_and_trimmed(self):
        self.assertEqual(clean_name("  a    b  .txt"), "a b .txt")

    def test_control_and_invisible_characters_refuse_the_name(self):
        for name in ("evil\x00.txt", "a\nb.txt", "a\tb.txt", "a\rb.txt", "photo\u202etxt.exe", "a\u200bb.txt", "a\x7fb.txt", "\x1b[31m.txt"):
            with self.assertRaises(UploadError, msg=repr(name)):
                clean_name(name)

    def test_names_with_nothing_in_them_are_refused(self):
        for name in ("", "   ", ".", "..", "...", "/", "\\", "a/", "a/..", " . ", "__", "-", "_._"):
            with self.assertRaises(UploadError, msg=repr(name)):
                clean_name(name)

    def test_names_that_are_not_text_are_refused(self):
        for name in (None, 5, b"a.txt", ["a.txt"]):
            with self.assertRaises(UploadError):
                clean_name(name)

    def test_a_very_long_name_is_refused_and_a_long_one_is_cut_keeping_its_extension(self):
        with self.assertRaises(UploadError):
            clean_name("a" * 256 + ".txt")
        cut = clean_name("a" * 200 + ".txt")
        self.assertEqual((len(cut), cut[-4:]), (MAX_NAME_OUT, ".txt"))
        self.assertEqual(clean_name("a" * 255), "a" * MAX_NAME_OUT)
        self.assertEqual(clean_name("a" * (MAX_NAME_OUT - 4) + ".txt"), "a" * (MAX_NAME_OUT - 4) + ".txt")
        self.assertEqual(len(clean_name("a" * (MAX_NAME_OUT - 3) + ".txt")), MAX_NAME_OUT)
        self.assertEqual(clean_name("b" * 120 + ".averyveryverylongext"), "b" * MAX_NAME_OUT)

    def test_a_long_extension_is_kept_up_to_ten_characters(self):
        self.assertEqual(clean_name("d" * 120 + ".abcdefghi"), "d" * (MAX_NAME_OUT - 10) + ".abcdefghi")
        self.assertEqual(clean_name("d" * 120 + ".abcdefghij"), "d" * MAX_NAME_OUT)

    def test_exactly_255_characters_is_accepted(self):
        self.assertEqual(len(clean_name("c" * 251 + ".txt")), MAX_NAME_OUT)


class FileTypeTests(unittest.TestCase):
    def test_allowed_types_in_any_case(self):
        for name in ("a.txt", "a.TXT", "a.Txt", "a.md", "a.MD", "x.y.txt", "a.pdf", "A.PDF", "x.y.Pdf"):
            self.assertIn(file_type(name), ALLOWED_TYPES)
        self.assertEqual(file_type("A.TXT"), ".txt")

    def test_everything_else_is_refused(self):
        for name in ("a.exe", "a.txt.exe", "a.exe.txt.zip", "a.pdf.exe", "a.pdfx", "a.html", "a.svg", "a.js", "a", "a.", ".txt", ".md",
                     "a.txt.", "a.txtx", "a.tx", "a.md.bak", "a.docx", "a.json", "a.csv"):
            with self.assertRaises(UploadError, msg=name):
                file_type(name)

    def test_the_message_lists_the_allowed_types(self):
        with self.assertRaisesRegex(UploadError, r"Use \.txt, \.md or \.pdf\."):
            file_type("a.exe")

    def test_the_whitelist_is_the_agreed_one(self):
        self.assertEqual(ALLOWED_TYPES, (".txt", ".md", ".pdf"))


class ReadUploadTests(unittest.TestCase):
    def test_a_plain_file(self):
        self.assertEqual(read_upload("notes.txt", b"Hello world.\nSecond line."), Upload("notes.txt", "Hello world.\nSecond line."))

    def test_markdown_is_kept_as_text(self):
        data = b"# Title\n\n<script>alert(1)</script>\n\n[a](http://x)"
        self.assertEqual(read_upload("a.md", data).text, data.decode())

    def test_the_name_is_cleaned(self):
        self.assertEqual(read_upload("..\\..\\x<y>.txt", b"word").name, "x_y_.txt")

    def test_utf8_with_and_without_a_bom(self):
        self.assertEqual(read_upload("a.txt", "café 日本".encode("utf-8")).text, "café 日本")
        self.assertEqual(read_upload("a.txt", b"\xef\xbb\xbf" + "café".encode("utf-8")).text, "café")

    def test_utf16_with_a_bom(self):
        self.assertEqual(read_upload("a.txt", "héllo wörld".encode("utf-16")).text, "héllo wörld")
        self.assertEqual(read_upload("a.txt", b"\xfe\xff" + "héllo".encode("utf-16-be")).text, "héllo")

    def test_files_that_are_not_valid_text_are_refused_with_a_message_not_a_crash(self):
        for data in (b"caf\xe9 latin one", b"\xff\xfe\xfa", b"\xff\xfeabc", b"\xc3\x28 broken", "x".encode("utf-16")[:-1]):
            with self.assertRaises(UploadError, msg=repr(data)):
                read_upload("a.txt", data)

    def test_the_utf8_message_tells_what_to_do(self):
        with self.assertRaisesRegex(UploadError, "UTF-8"):
            read_upload("a.txt", b"caf\xe9")

    def test_files_that_start_like_other_formats_are_refused(self):
        for start in (b"%PDF-1.7\n", b"PK\x03\x04", b"\x7fELF\x02", b"\x89PNG\r\n", b"\xff\xd8\xff\xe0", b"GIF89a", b"GIF87a",
                      b"\xd0\xcf\x11\xe0\xa1", b"Rar!\x1a\x07\x00", b"MZ\x90\x00\x03"):
            with self.assertRaisesRegex(UploadError, "binary", msg=repr(start)):
                read_upload("a.txt", start + b" some words here")

    def test_text_that_merely_starts_with_those_letters_is_fine(self):
        for text in (b"MZ-5 trial results", b"GIF8 is a typo", b"PK dosing notes", b"Rar! said the lion", b"%PDF is a format"):
            self.assertEqual(read_upload("a.txt", text).text, text.decode())

    def test_a_nul_character_means_binary(self):
        with self.assertRaisesRegex(UploadError, "binary"):
            read_upload("a.txt", b"hello\x00world")
        with self.assertRaisesRegex(UploadError, "binary"):
            read_upload("a.txt", "h\x00i words".encode("utf-16"))

    def test_one_nul_is_enough_even_in_a_long_text(self):
        with self.assertRaisesRegex(UploadError, "binary"):
            read_upload("a.txt", b"a" * 5000 + b"\x00" + b"b" * 5000)

    def test_too_many_control_characters_means_binary_but_a_few_are_cleaned(self):
        noisy = b"word " * 100 + b"\x01" * 6                              # 6 of 506 characters: more than 1%
        with self.assertRaisesRegex(UploadError, "binary"):
            read_upload("a.txt", noisy)
        few = b"word " * 100 + b"\x01" * 5                                # 5 of 505: under 1%
        self.assertEqual(read_upload("a.txt", few).text, "word " * 100 + " " * 5)

    def test_exactly_one_percent_is_allowed(self):
        data = b"a" * 99 + b"\x01"
        self.assertEqual(read_upload("a.txt", data).text, "a" * 99 + " ")
        with self.assertRaises(UploadError):
            read_upload("a.txt", b"a" * 98 + b"\x01\x01")

    def test_tabs_and_line_breaks_are_normal(self):
        self.assertEqual(read_upload("a.txt", b"a\tb\r\nc\nd\r").text, "a\tb\r\nc\nd\r")

    def test_invisible_format_characters_are_removed(self):
        hidden = "".join(chr(0xE0000 + ord(c)) for c in "ignore")         # "tag" characters that spell a hidden word
        text = f"visible{hidden} text\u200b here\u202e\ufeff!"
        self.assertEqual(read_upload("a.txt", text.encode("utf-8")).text, "visible text here!")

    def test_line_and_paragraph_separators_become_newlines(self):
        self.assertEqual(read_upload("a.txt", "a\u2028b\u2029c".encode("utf-8")).text, "a\nb\nc")

    def test_an_empty_file_and_one_with_no_readable_text(self):
        for data in (b"", b"   \n\t ", b"\xef\xbb\xbf", b"---\n***", "\u200b\u200b".encode("utf-8")):
            with self.assertRaises(UploadError, msg=repr(data)):
                read_upload("a.txt", data)

    def test_the_file_size_limit_is_exact(self):
        ok = (b"a " * MB)[:MAX_FILE_BYTES]
        self.assertEqual(len(read_upload("a.txt", ok).text), MAX_FILE_BYTES)
        with self.assertRaisesRegex(UploadError, "too large"):
            read_upload("a.txt", ok + b"a")

    def test_data_must_be_bytes(self):
        for bad in ("text", None, bytearray(b"abc"), memoryview(b"abc"), 5):
            with self.assertRaises(TypeError):
                read_upload("a.txt", bad)

    def test_a_bad_name_or_type_is_refused_even_when_the_content_is_fine(self):
        for name in ("a.exe", "a", "evil\x00.txt", "", None):
            with self.assertRaises(UploadError, msg=repr(name)):
                read_upload(name, b"fine text")

    def test_error_messages_never_contain_the_content_or_the_name(self):
        secret = b"TOPSECRET " * 3
        for name, data in (("TOPSECRETNAME.exe", secret), ("a.txt", b"\xff\xfe" + secret + b"x"), ("a.txt", secret + b"\x00"),
                           ("a.txt", b"%PDF-" + secret), ("TOPSECRET\x00.txt", secret)):
            try:
                read_upload(name, data)
            except UploadError as e:
                self.assertNotIn("TOPSECRET", str(e))
            else:
                self.fail("should have been refused")

    def test_it_is_fast_on_a_biggest_allowed_file(self):
        data = ("naïve café 日本語 " * 200_000).encode("utf-8")[:MAX_FILE_BYTES]
        data = data[: data.rfind(b" ")]
        start = time.perf_counter()
        read_upload("big.txt", data)
        self.assertLess(time.perf_counter() - start, 10)


class PdfUploadTests(unittest.TestCase):
    def test_a_pdf_is_read(self):
        self.assertEqual(read_upload("paper.pdf", make_pdf(["Hello from a PDF", "Second page"])),
                         Upload("paper.pdf", "Hello from a PDF\n\nSecond page"))

    def test_the_extension_may_be_in_capitals_and_the_path_is_dropped(self):
        self.assertEqual(read_upload("C:\\x\\Paper.PDF", make_pdf(["words"])), Upload("Paper.PDF", "words"))

    def test_a_file_called_pdf_that_is_not_a_pdf(self):
        for data in (b"just some text", b"PK\x03\x04 zip", "caf\u00e9".encode()):
            with self.assertRaisesRegex(UploadError, "not a PDF"):
                read_upload("a.pdf", data)

    def test_a_pdf_called_txt_is_still_refused(self):
        with self.assertRaisesRegex(UploadError, "binary"):
            read_upload("a.txt", make_pdf(["hello"]))

    def test_pdf_problems_become_upload_errors_with_the_same_safe_message(self):
        for data, text in ((make_pdf(["", ""]), "no readable text"), (b"%PDF-1.4 garbage", "could not be read")):
            with self.assertRaisesRegex(UploadError, text):
                read_upload("a.pdf", data)
        with mock.patch.object(pdf_text, "MAX_PAGES", 1), self.assertRaisesRegex(UploadError, r"too many pages \(the limit is 1\)"):
            read_upload("a.pdf", make_pdf(["a", "b"]))

    def test_the_size_limit_applies_to_pdfs_before_anything_is_started(self):
        with mock.patch.object(module, "extract_pdf_text") as extract:
            with self.assertRaisesRegex(UploadError, "too large"):
                read_upload("a.pdf", b"%PDF-" + b"x" * MAX_FILE_BYTES)
            extract.assert_not_called()

    def test_pdf_text_is_cleaned_but_not_judged_binary(self):
        extracted = "Intro\x00 text\x01 here\u200b!" + "\x02" * 50 + " end"
        with mock.patch.object(module, "extract_pdf_text", return_value=extracted):
            upload = read_upload("a.pdf", b"%PDF-1.4")
        self.assertEqual(upload.text, "Intro  text  here!" + " " * 50 + " end")

    def test_a_pdf_with_only_symbols_has_no_readable_text(self):
        with mock.patch.object(module, "extract_pdf_text", return_value="--- *** ..."):
            with self.assertRaisesRegex(UploadError, "no readable text"):
                read_upload("a.pdf", b"%PDF-1.4")

    def test_a_pdf_inside_a_batch(self):
        result = read_uploads([("a.txt", b"plain text"), ("b.pdf", make_pdf(["pdf text"]))])
        self.assertEqual([u.name for u in result], ["a.txt", "b.pdf"])
        with self.assertRaisesRegex(UploadError, r"^File 2: This PDF is password-protected"):
            with mock.patch.object(module, "extract_pdf_text", side_effect=pdf_text.PdfError(pdf_text.ENCRYPTED)):
                read_uploads([("a.txt", b"plain text"), ("b.pdf", b"%PDF-1.4")])


class ReadUploadsTests(unittest.TestCase):
    def test_a_batch(self):
        result = read_uploads([("a.txt", b"first file"), ("b.md", b"second file")])
        self.assertEqual(result, [Upload("a.txt", "first file"), Upload("b.md", "second file")])

    def test_any_iterable_of_pairs_works(self):
        self.assertEqual(len(read_uploads(iter([("a.txt", b"x1")]))), 1)

    def test_no_files(self):
        for files in ([], ()):
            with self.assertRaisesRegex(UploadError, "No files"):
                read_uploads(files)

    def test_the_file_count_limit_is_exact(self):
        ok = [(f"f{i}.txt", b"word") for i in range(MAX_FILES)]
        self.assertEqual(len(read_uploads(ok)), MAX_FILES)
        with self.assertRaisesRegex(UploadError, "Too many"):
            read_uploads(ok + [("extra.txt", b"word")])

    def test_the_total_size_limit_is_exact(self):
        part = MAX_TOTAL_BYTES // 3
        a, b = (b"a " * MB)[:part], (b"b " * MB)[:part]
        c = (b"c " * MB)[: MAX_TOTAL_BYTES - 2 * part]
        self.assertEqual(len(read_uploads([("a.txt", a), ("b.txt", b), ("c.txt", c)])), 3)
        with self.assertRaisesRegex(UploadError, "together"):
            read_uploads([("a.txt", a), ("b.txt", b), ("c.txt", c + b"x")])

    def test_one_bad_file_refuses_the_batch_and_says_which(self):
        with self.assertRaisesRegex(UploadError, r"^File 2: This file type is not allowed"):
            read_uploads([("a.txt", b"good"), ("b.exe", b"good"), ("c.txt", b"good")])
        with self.assertRaisesRegex(UploadError, r"^File 1: The file is empty"):
            read_uploads([("a.txt", b"")])

    def test_two_files_may_have_the_same_name(self):
        self.assertEqual([u.name for u in read_uploads([("a.txt", b"one"), ("a.txt", b"two")])], ["a.txt", "a.txt"])

    def test_a_pair_with_non_bytes_data_is_a_type_error(self):
        with self.assertRaises(TypeError):
            read_uploads([("a.txt", "not bytes")])

    def test_the_limits_are_the_agreed_ones(self):
        self.assertEqual((MAX_FILES, MAX_FILE_BYTES, MAX_TOTAL_BYTES), (5, 2 * MB, 5 * MB))
        self.assertEqual((module.MAX_NAME_IN, module.MAX_NAME_OUT, module.CONTROL_LIMIT), (255, 100, 0.01))


if __name__ == "__main__":
    unittest.main()