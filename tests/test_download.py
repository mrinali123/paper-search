import contextlib
import hashlib
import http.server
import io
import ssl
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from unittest import mock

from paper_search import download_scifact as module
from paper_search.download_scifact import (
    ChecksumError,
    UnsafeArchiveError,
    download,
    file_md5,
    is_complete,
    safe_extract,
    verify_md5,
)

FAKE_DATASET = {
    "scifact/corpus.jsonl": '{"_id": "1", "title": "t", "text": "x"}\n',
    "scifact/queries.jsonl": '{"_id": "1", "text": "q"}\n',
    "scifact/qrels/test.tsv": "query-id\tcorpus-id\tscore\n1\t1\t1\n",
}


def make_zip(path, entries):
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in entries.items():
            archive.writestr(name, content)


class TempDirTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)


class ChecksumTests(TempDirTestCase):
    def test_md5_matches_hashlib(self):
        path = self.tmp / "f.bin"
        path.write_bytes(b"hello world" * 1000)
        self.assertEqual(file_md5(path), hashlib.md5(b"hello world" * 1000).hexdigest())

    def test_verify_accepts_correct_checksum(self):
        path = self.tmp / "f.bin"
        path.write_bytes(b"abc")
        verify_md5(path, "900150983cd24fb0d6963f7d28e17f72")

    def test_verify_rejects_wrong_checksum(self):
        path = self.tmp / "f.bin"
        path.write_bytes(b"abc")
        with self.assertRaisesRegex(ChecksumError, "checksum mismatch"):
            verify_md5(path, "0" * 32)


class SafeExtractTests(TempDirTestCase):
    def test_extracts_normal_archive(self):
        archive = self.tmp / "ok.zip"
        make_zip(archive, {"scifact/corpus.jsonl": "x", "scifact/qrels/test.tsv": "y"})
        out = self.tmp / "out"
        out.mkdir()
        safe_extract(archive, out)
        self.assertEqual((out / "scifact" / "corpus.jsonl").read_text(), "x")

    def test_rejects_path_traversal(self):
        archive = self.tmp / "evil.zip"
        make_zip(archive, {"scifact/ok.txt": "fine", "../escaped.txt": "bad"})
        out = self.tmp / "out"
        out.mkdir()
        with self.assertRaises(UnsafeArchiveError):
            safe_extract(archive, out)
        self.assertFalse((self.tmp / "escaped.txt").exists())
        # Nothing at all is extracted when any entry is unsafe.
        self.assertFalse((out / "scifact" / "ok.txt").exists())

    def test_rejects_absolute_path(self):
        archive = self.tmp / "abs.zip"
        target = self.tmp / "absolute.txt"
        make_zip(archive, {str(target): "bad"})
        out = self.tmp / "out"
        out.mkdir()
        with self.assertRaises(UnsafeArchiveError):
            safe_extract(archive, out)
        self.assertFalse(target.exists())


class CompletenessTests(TempDirTestCase):
    def test_incomplete_folder_is_detected(self):
        folder = self.tmp / "scifact"
        (folder / "qrels").mkdir(parents=True)
        (folder / "corpus.jsonl").write_text("x")
        self.assertFalse(is_complete(folder))

    def test_complete_folder_is_detected(self):
        folder = self.tmp / "scifact"
        (folder / "qrels").mkdir(parents=True)
        for name in ("corpus.jsonl", "queries.jsonl", "qrels/test.tsv"):
            (folder / name).write_text("x")
        self.assertTrue(is_complete(folder))


class DownloadTests(TempDirTestCase):
    """Runs download() against a throwaway web server on this computer."""

    def setUp(self):
        super().setUp()
        self.payload = b"payload-bytes" * 50000
        payload = self.payload

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        self.server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        # Cleanups run last-in, first-out: stop the loop first, wait for the
        # thread to finish, and only then close the socket.
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.thread.join)
        self.addCleanup(self.server.shutdown)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/file"
        # An opener that ignores proxy settings, so the test stays on this computer.
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def test_download_saves_exact_bytes(self):
        dest = self.tmp / "file.bin"
        with contextlib.redirect_stdout(io.StringIO()):
            download(self.url, dest, opener=self.opener)
        self.assertEqual(dest.read_bytes(), self.payload)
        verify_md5(dest, hashlib.md5(self.payload).hexdigest())

    def test_download_to_unreachable_server_fails_cleanly(self):
        dest = self.tmp / "file.bin"
        with self.assertRaises(OSError):
            download("http://127.0.0.1:1/nothing", dest, opener=self.opener, timeout=2)


class MainTests(TempDirTestCase):
    """Runs the command-line entry point with the data folder redirected."""

    def setUp(self):
        super().setUp()
        self.data_dir = self.tmp / "data"
        patcher = mock.patch.object(module, "DATA_DIR", self.data_dir)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.zip_path = self.tmp / "scifact.zip"
        make_zip(self.zip_path, FAKE_DATASET)
        self.good_md5 = hashlib.md5(self.zip_path.read_bytes()).hexdigest()

    def run_main(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = module.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_install_from_local_file(self):
        with mock.patch.object(module, "EXPECTED_MD5", self.good_md5):
            code, out, _ = self.run_main(["--file", str(self.zip_path)])
        self.assertEqual(code, 0)
        self.assertIn("Checksum OK", out)
        self.assertTrue(is_complete(self.data_dir / "scifact"))

    def test_local_file_with_wrong_checksum_unpacks_nothing(self):
        with mock.patch.object(module, "EXPECTED_MD5", "0" * 32):
            code, _, err = self.run_main(["--file", str(self.zip_path)])
        self.assertEqual(code, 1)
        self.assertIn("checksum mismatch", err)
        self.assertFalse((self.data_dir / "scifact").exists())

    def test_missing_local_file_is_reported(self):
        code, _, err = self.run_main(["--file", str(self.tmp / "nope.zip")])
        self.assertEqual(code, 1)
        self.assertIn("file not found", err)

    def test_certificate_failure_gives_safe_instructions(self):
        failure = urllib.error.URLError(ssl.SSLCertVerificationError(1, "certificate verify failed"))
        with mock.patch.object(module, "download", side_effect=failure):
            code, _, err = self.run_main([])
        self.assertEqual(code, 1)
        self.assertIn("Do NOT switch certificate checking off", err)
        self.assertIn("--file", err)
        self.assertFalse((self.data_dir / "scifact").exists())

    def test_other_network_failure_also_gives_instructions(self):
        failure = urllib.error.URLError("connection refused")
        with mock.patch.object(module, "download", side_effect=failure):
            code, _, err = self.run_main([])
        self.assertEqual(code, 1)
        self.assertIn("could not download", err)
        self.assertNotIn("certificate", err)

    def test_already_downloaded_skips_the_network(self):
        with mock.patch.object(module, "EXPECTED_MD5", self.good_md5):
            self.run_main(["--file", str(self.zip_path)])
        with mock.patch.object(module, "download", side_effect=AssertionError("must not download")):
            code, out, _ = self.run_main([])
        self.assertEqual(code, 0)
        self.assertIn("Already downloaded", out)


if __name__ == "__main__":
    unittest.main()