import io
import os
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from pypdf import PdfWriter

from paper_search import pdf_text as module
from paper_search import pdf_worker
from paper_search.pdf_text import PdfError, extract_pdf_text
from tests.pdf_files import make_pdf


class FakeWorker:
    """A tiny script used in place of the real worker, to test how the parent copes with a misbehaving one."""

    def __init__(self, test, source):
        self.directory = tempfile.TemporaryDirectory()
        test.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "fake_worker.py"
        self.path.write_text(source, encoding="utf-8")

    def use(self):
        return mock.patch.object(module, "WORKER", self.path)


def refused(test, data, **kwargs):
    with test.assertRaises(PdfError) as caught:
        extract_pdf_text(data, **kwargs)
    return str(caught.exception)


class ReadingTests(unittest.TestCase):
    def test_one_page(self):
        self.assertEqual(extract_pdf_text(make_pdf(["Hello world"])), "Hello world")

    def test_pages_are_joined_by_blank_lines_in_order(self):
        self.assertEqual(extract_pdf_text(make_pdf(["First page", "Second page", "Third page"])),
                         "First page\n\nSecond page\n\nThird page")

    def test_parentheses_and_other_characters(self):
        self.assertEqual(extract_pdf_text(make_pdf(["Dose (mg) of a\\b: 5.2%"])), "Dose (mg) of a\\b: 5.2%")

    def test_a_page_without_text_between_pages_is_fine(self):
        self.assertEqual(extract_pdf_text(make_pdf(["one", "", "three"])), "one\n\n\n\nthree")

    def test_the_data_must_be_bytes(self):
        for bad in ("%PDF-1.4", None, bytearray(b"%PDF-"), 5):
            with self.assertRaises(TypeError):
                extract_pdf_text(bad)


class RefusalTests(unittest.TestCase):
    def test_a_file_that_is_not_a_pdf(self):
        for data in (b"", b"hello world", b" %PDF-1.4", b"PK\x03\x04", b"%pdf-1.4", b"%PDF"):
            self.assertEqual(refused(self, data), module.NOT_A_PDF, repr(data))

    def test_a_damaged_pdf(self):
        for data in (b"%PDF-1.4\ngarbage garbage", b"%PDF-" + b"\x00" * 100, make_pdf(["hello"])[:60]):
            self.assertEqual(refused(self, data), module.UNREADABLE, repr(data[:20]))

    def test_a_cut_off_pdf_never_crashes(self):
        whole = make_pdf(["Some words on a page", "More words"])
        for cut in range(5, len(whole), 40):
            try:
                result = extract_pdf_text(whole[:cut])
            except PdfError:
                continue
            self.assertIsInstance(result, str)

    def test_a_pdf_with_no_text_is_refused_as_a_scan(self):
        self.assertEqual(refused(self, make_pdf(["", ""])), module.NO_TEXT)
        self.assertEqual(refused(self, make_pdf(["--- ... ---"])), module.NO_TEXT)

    def test_an_encrypted_pdf_is_refused_not_decrypted(self):
        writer = PdfWriter()
        writer.add_blank_page(200, 200)
        writer.encrypt("secret", algorithm="RC4-128")
        buffer = io.BytesIO()
        writer.write(buffer)
        self.assertEqual(refused(self, buffer.getvalue()), module.ENCRYPTED)

    def test_too_many_pages(self):
        pdf = make_pdf(["page"] * 4)
        with mock.patch.object(module, "MAX_PAGES", 3):
            self.assertEqual(refused(self, pdf), "This PDF has too many pages (the limit is 3).")
        with mock.patch.object(module, "MAX_PAGES", 4):
            self.assertEqual(extract_pdf_text(pdf).count("page"), 4)

    def test_too_much_text(self):
        pdf = make_pdf(["a" * 10, "b" * 10])
        with mock.patch.object(module, "MAX_CHARS", 19):
            self.assertEqual(refused(self, pdf), module.TOO_LONG)
        with mock.patch.object(module, "MAX_CHARS", 20):
            self.assertEqual(len(extract_pdf_text(pdf)), 22)

    def test_no_message_contains_text_from_the_file(self):
        secret = make_pdf(["TOPSECRET words here"] * 3)
        with mock.patch.object(module, "MAX_PAGES", 2):
            self.assertNotIn("TOPSECRET", refused(self, secret))
        with mock.patch.object(module, "MAX_CHARS", 5):
            self.assertNotIn("TOPSECRET", refused(self, secret))
        self.assertNotIn("TOPSECRET", refused(self, b"%PDF-1.4 TOPSECRET broken"))


class MisbehavingWorkerTests(unittest.TestCase):
    PDF = b"%PDF-1.4 not really, the fake worker does not look"

    def test_a_worker_that_hangs_is_killed(self):
        worker = FakeWorker(self, "import time\ntime.sleep(60)\n")
        with worker.use():
            start = time.perf_counter()
            self.assertEqual(refused(self, self.PDF, timeout=1), module.TOO_SLOW)
        self.assertLess(time.perf_counter() - start, 15)

    def test_a_worker_that_crashes_or_exits_with_an_unknown_code(self):
        for source in ("import sys\nsys.exit(7)\n", "raise RuntimeError('TOPSECRET')\n", "import os\nos._exit(1)\n"):
            with FakeWorker(self, source).use():
                message = refused(self, self.PDF)
            self.assertEqual(message, module.UNREADABLE)

    def test_the_exit_codes_have_their_own_messages(self):
        expected = {3: module.ENCRYPTED, 4: "This PDF has too many pages (the limit is 100).", 5: module.TOO_LONG, 2: module.UNREADABLE}
        for code, message in expected.items():
            with FakeWorker(self, f"import sys\nsys.exit({code})\n").use():
                self.assertEqual(refused(self, self.PDF), message, code)

    def test_a_worker_that_floods_the_output_is_refused(self):
        source = f"import sys\nsys.stdout.write('a' * {module.MAX_OUTPUT_BYTES + 1})\n"
        with FakeWorker(self, source).use():
            self.assertEqual(refused(self, self.PDF), module.TOO_LONG)

    def test_output_exactly_at_the_cap_is_accepted(self):
        source = f"import sys\nsys.stdout.write('a' * {module.MAX_OUTPUT_BYTES})\n"
        with FakeWorker(self, source).use():
            self.assertEqual(len(extract_pdf_text(self.PDF)), module.MAX_OUTPUT_BYTES)

    def test_output_that_is_not_valid_utf8_does_not_crash(self):
        source = "import sys\nsys.stdout.buffer.write(b'word \\xff\\xfe word')\n"
        with FakeWorker(self, source).use():
            self.assertEqual(extract_pdf_text(self.PDF), "word \ufffd\ufffd word")

    def test_a_worker_that_prints_nothing_means_no_text(self):
        with FakeWorker(self, "pass\n").use():
            self.assertEqual(refused(self, self.PDF), module.NO_TEXT)

    def test_the_worker_gets_no_secrets_from_our_environment(self):
        source = "import os\nprint('ENV:', sorted(os.environ))\n"
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "TOPSECRET-KEY", "PATH": os.environ.get("PATH", "")}):
            with FakeWorker(self, source).use():
                text = extract_pdf_text(self.PDF)
        self.assertNotIn("TOPSECRET", text)
        self.assertNotIn("GEMINI", text)
        self.assertNotIn("PATH", text)
        self.assertTrue(text.startswith("ENV:"))

    def test_the_worker_runs_in_isolated_mode_with_the_two_limits(self):
        source = "import sys\nprint('isolated', sys.flags.isolated, 'args', *sys.argv[1:])\n"
        with FakeWorker(self, source).use():
            self.assertEqual(extract_pdf_text(self.PDF).split(), ["isolated", "1", "args", "100", "2000000"])

    def test_the_pdf_bytes_arrive_on_standard_input(self):
        source = "import sys\ndata = sys.stdin.buffer.read()\nprint('got', len(data))\n"
        with FakeWorker(self, source).use():
            self.assertEqual(extract_pdf_text(self.PDF).split(), ["got", str(len(self.PDF))])

    def test_a_worker_that_cannot_be_started(self):
        with mock.patch.object(module.subprocess, "Popen", side_effect=FileNotFoundError("TOPSECRET")):
            self.assertEqual(refused(self, self.PDF), module.UNAVAILABLE)
        with mock.patch.object(module.sys, "executable", ""):
            self.assertEqual(refused(self, self.PDF), module.UNAVAILABLE)

    def test_no_shell_is_used_and_the_time_limit_is_passed_on(self):
        process = mock.Mock()
        process.communicate.return_value = (b"words", b"")
        process.returncode = 0
        with mock.patch.object(module.subprocess, "Popen", return_value=process) as popen:
            extract_pdf_text(self.PDF)
        self.assertIs(popen.call_args.kwargs["shell"], False)
        self.assertEqual(popen.call_args.kwargs["env"], module._worker_environment())
        for stream in ("stdin", "stdout", "stderr"):
            self.assertEqual(popen.call_args.kwargs[stream], module.subprocess.PIPE)
        self.assertIsInstance(popen.call_args.args[0], list)
        self.assertEqual(popen.call_args.args[0][1], "-I")
        process.communicate.assert_called_once_with(self.PDF, timeout=module.TIMEOUT_SECONDS)

    def test_on_windows_the_whole_process_tree_is_killed_on_a_timeout(self):
        worker = FakeWorker(self, "import time\ntime.sleep(60)\n")
        with worker.use(), mock.patch.object(module, "_WINDOWS", True), \
             mock.patch.object(module.subprocess, "run") as taskkill:
            start = time.perf_counter()
            self.assertEqual(refused(self, self.PDF, timeout=1), module.TOO_SLOW)
        self.assertLess(time.perf_counter() - start, 15)
        command = taskkill.call_args.args[0]
        self.assertEqual(command[:4], ["taskkill", "/F", "/T", "/PID"])
        self.assertTrue(command[4].isdigit())

    def test_a_failing_taskkill_does_not_matter(self):
        worker = FakeWorker(self, "import time\ntime.sleep(60)\n")
        with worker.use(), mock.patch.object(module, "_WINDOWS", True), \
             mock.patch.object(module.subprocess, "run", side_effect=FileNotFoundError):
            self.assertEqual(refused(self, self.PDF, timeout=1), module.TOO_SLOW)

    def test_a_taskkill_that_itself_times_out_does_not_matter(self):
        worker = FakeWorker(self, "import time\ntime.sleep(60)\n")
        with worker.use(), mock.patch.object(module, "_WINDOWS", True), \
             mock.patch.object(module.subprocess, "run", side_effect=module.subprocess.TimeoutExpired("taskkill", 5)):
            self.assertEqual(refused(self, self.PDF, timeout=1), module.TOO_SLOW)

    def test_taskkill_is_only_used_on_windows(self):
        worker = FakeWorker(self, "import time\ntime.sleep(60)\n")
        with worker.use(), mock.patch.object(module, "_WINDOWS", False), mock.patch.object(module.subprocess, "run") as run:
            self.assertEqual(refused(self, self.PDF, timeout=1), module.TOO_SLOW)
        run.assert_not_called()

    def test_a_dead_worker_whose_pipes_stay_open_is_not_waited_for_forever(self):
        process = mock.Mock()
        process.pid = 1234
        process.communicate.side_effect = [module.subprocess.TimeoutExpired("w", 1), module.subprocess.TimeoutExpired("w", 5)]
        with mock.patch.object(module.subprocess, "Popen", return_value=process), mock.patch.object(module.subprocess, "run"):
            start = time.perf_counter()
            self.assertEqual(refused(self, self.PDF, timeout=1), module.TOO_SLOW)
        process.kill.assert_called_once()
        self.assertEqual(process.communicate.call_args_list[1], mock.call(timeout=5))     # the wait for the dead worker is limited
        self.assertLess(time.perf_counter() - start, 5)

    def test_an_interrupt_while_waiting_still_stops_the_worker(self):
        process = mock.Mock()
        process.communicate.side_effect = [KeyboardInterrupt(), (b"", b"")]
        with mock.patch.object(module.subprocess, "Popen", return_value=process), mock.patch.object(module.subprocess, "run"):
            with self.assertRaises(KeyboardInterrupt):
                extract_pdf_text(self.PDF)
        process.kill.assert_called_once()


def run_worker(args, data=b""):
    return subprocess.run([sys.executable, "-I", str(module.WORKER), *args], input=data, capture_output=True, timeout=60)


class WorkerProgramTests(unittest.TestCase):
    def test_it_reads_a_pdf_from_standard_input(self):
        done = run_worker(["10", "1000"], make_pdf(["Hello", "World"]))
        self.assertEqual((done.returncode, done.stdout), (0, b"Hello\n\nWorld"))

    def test_bad_arguments_fail_cleanly(self):
        for args in ([], ["10"], ["x", "10"], ["10", "y"], ["", ""]):
            self.assertEqual(run_worker(args, make_pdf(["Hello"])).returncode, 2, args)

    def test_garbage_input_fails_cleanly_and_says_nothing(self):
        done = run_worker(["10", "1000"], b"%PDF-1.4 TOPSECRET garbage")
        self.assertEqual((done.returncode, done.stdout), (2, b""))
        self.assertNotIn(b"TOPSECRET", done.stderr)

    def test_the_exit_codes(self):
        self.assertEqual(run_worker(["1", "1000"], make_pdf(["a", "b"])).returncode, 4)
        self.assertEqual(run_worker(["2", "1000"], make_pdf(["a", "b"])).returncode, 0)
        self.assertEqual(run_worker(["10", "1"], make_pdf(["ab"])).returncode, 5)
        self.assertEqual(run_worker(["10", "2"], make_pdf(["ab"])).returncode, 0)

    def test_it_caps_its_own_memory_where_the_system_allows(self):
        try:
            import resource  # noqa: F401
        except ImportError:
            self.skipTest("no resource module on this system (Windows)")
        code = ("import sys; sys.path.insert(0, %r); import pdf_worker, resource; pdf_worker._limit_memory(); "
                "print(resource.getrlimit(resource.RLIMIT_AS)[0])" % str(module.WORKER.parent))
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
        self.assertEqual(done.stdout.strip(), str(1024 * 1024 * 1024), done.stderr)


class FakePage:
    def __init__(self, text):
        self.text = text

    def extract_text(self):
        return self.text


class FakeReader:
    pages = []
    is_encrypted = False

    def __init__(self, stream):
        self.stream = stream


def run_fake(test, pages, encrypted=False):
    """Run pdf_worker.main in this process with a fake PdfReader. Returns (exit code, bytes written, memory-cap calls)."""
    reader = type("Reader", (FakeReader,), {"pages": [FakePage(t) for t in pages], "is_encrypted": encrypted})
    out = io.BytesIO()
    stdin = types.SimpleNamespace(buffer=io.BytesIO(b"%PDF-1.4"))
    stdout = types.SimpleNamespace(buffer=out)
    with mock.patch("pypdf.PdfReader", reader), mock.patch.object(pdf_worker.sys, "stdin", stdin), \
         mock.patch.object(pdf_worker.sys, "stdout", stdout), mock.patch.object(pdf_worker, "_limit_memory") as limit:
        code = pdf_worker.main(["worker", "10", "1000"])
    return code, out.getvalue(), limit.call_count


class WorkerInProcessTests(unittest.TestCase):
    def test_pages_without_text_count_as_empty(self):
        self.assertEqual(run_fake(self, ["one", None, "three"]), (0, b"one\n\n\n\nthree", 1))

    def test_text_that_cannot_be_encoded_is_replaced_not_fatal(self):
        code, output, _ = run_fake(self, ["bad \ud800 text"])
        self.assertEqual((code, output), (0, "bad ? text".encode()))

    def test_the_memory_cap_is_set_before_the_pdf_is_read(self):
        order = []
        reader = type("Reader", (FakeReader,), {"pages": [FakePage("x")]})
        stdin = types.SimpleNamespace(buffer=io.BytesIO(b"%PDF-"))
        with mock.patch("pypdf.PdfReader", reader), mock.patch.object(pdf_worker.sys, "stdin", stdin), \
             mock.patch.object(pdf_worker.sys, "stdout", types.SimpleNamespace(buffer=io.BytesIO())), \
             mock.patch.object(pdf_worker, "_limit_memory", side_effect=lambda: order.append(stdin.buffer.tell())):
            pdf_worker.main(["worker", "10", "1000"])
        self.assertEqual(order, [0])                       # nothing had been read from the input yet

    def test_encrypted_comes_before_everything_else(self):
        self.assertEqual(run_fake(self, ["x"] * 50, encrypted=True)[0], 3)


class SettingsTests(unittest.TestCase):
    def test_the_agreed_limits(self):
        self.assertEqual((module.MAX_PAGES, module.MAX_CHARS, module.TIMEOUT_SECONDS), (100, 2_000_000, 20))
        self.assertEqual(module.MAX_OUTPUT_BYTES, 8_001_024)
        self.assertTrue(module.WORKER.is_file())

    def test_the_environment_only_keeps_what_windows_needs(self):
        with mock.patch.dict(os.environ, {"SYSTEMROOT": "C:\\Windows", "SYSTEMDRIVE": "C:", "GEMINI_API_KEY": "x", "HOME": "h"}, clear=True):
            self.assertEqual(module._worker_environment(), {"SYSTEMROOT": "C:\\Windows", "SYSTEMDRIVE": "C:"})
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "x"}, clear=True):
            self.assertEqual(module._worker_environment(), {})


if __name__ == "__main__":
    unittest.main()