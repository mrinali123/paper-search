import contextlib
import hashlib
import io
import tempfile
import unittest
import urllib.error
from pathlib import Path

from paper_search.download_model import (
    FILES,
    ModelFile,
    ModelFileError,
    REVISION,
    fetch_all,
    file_url,
    fingerprint,
    is_verified,
    verify_file,
)

DATA = b"pretend this is a neural network" * 100


def sha256_file(data):
    return ModelFile("m.onnx", "onnx/model.onnx", len(data), "sha256", hashlib.sha256(data).hexdigest())


class FakeResponse(io.BytesIO):
    def __init__(self, data):
        super().__init__(data)
        self.headers = {"Content-Length": str(len(data))}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeOpener:
    def __init__(self, files=None, error=None):
        self.files = files or {}
        self.error = error
        self.urls = []

    def open(self, request, timeout=None):
        self.urls.append(request.full_url)
        if self.error:
            raise self.error
        return FakeResponse(self.files[request.full_url.rsplit("/", 1)[-1]])


class TempDirTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def quiet(self, function, *args, **kwargs):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            result = function(*args, **kwargs)
        return result, out.getvalue(), err.getvalue()


class SpecTests(unittest.TestCase):
    def test_pinned_to_an_exact_commit_not_a_branch(self):
        self.assertRegex(REVISION, r"^[0-9a-f]{40}$")
        url = file_url(FILES[0])
        self.assertIn(REVISION, url)
        self.assertNotIn("/main/", url)
        self.assertTrue(url.startswith("https://"))

    def test_spec_has_both_files_with_well_formed_fingerprints(self):
        self.assertEqual({f.name for f in FILES}, {"model.onnx", "tokenizer.json"})
        for model_file in FILES:
            self.assertGreater(model_file.size, 0)
            expected_length = {"sha256": 64, "git-sha1": 40}[model_file.kind]
            self.assertRegex(model_file.digest, "^[0-9a-f]{%d}$" % expected_length)


class FingerprintTests(TempDirTestCase):
    def test_sha256_matches_hashlib(self):
        path = self.tmp / "f"
        path.write_bytes(DATA)
        self.assertEqual(fingerprint(path, "sha256"), hashlib.sha256(DATA).hexdigest())

    def test_git_sha1_matches_git(self):
        # `printf 'hello\n' | git hash-object --stdin` prints ce013625030ba8dba906f756967f9e9ca394464a
        path = self.tmp / "f"
        path.write_bytes(b"hello\n")
        self.assertEqual(fingerprint(path, "git-sha1"), "ce013625030ba8dba906f756967f9e9ca394464a")

    def test_unknown_kind_is_rejected(self):
        path = self.tmp / "f"
        path.write_bytes(DATA)
        with self.assertRaises(ValueError):
            fingerprint(path, "md5")

    def test_verify_accepts_the_right_file(self):
        path = self.tmp / "f"
        path.write_bytes(DATA)
        verify_file(path, sha256_file(DATA))

    def test_verify_rejects_wrong_size(self):
        path = self.tmp / "f"
        path.write_bytes(DATA + b"x")
        with self.assertRaisesRegex(ModelFileError, "bytes"):
            verify_file(path, sha256_file(DATA))

    def test_verify_rejects_same_size_different_content(self):
        path = self.tmp / "f"
        path.write_bytes(b"X" + DATA[1:])
        with self.assertRaisesRegex(ModelFileError, "fingerprint"):
            verify_file(path, sha256_file(DATA))

    def test_is_verified_is_false_for_missing_or_bad(self):
        spec = sha256_file(DATA)
        self.assertFalse(is_verified(self.tmp / "missing", spec))
        (self.tmp / "bad").write_bytes(b"nope")
        self.assertFalse(is_verified(self.tmp / "bad", spec))


class FetchAllTests(TempDirTestCase):
    def setUp(self):
        super().setUp()
        self.model_data = DATA
        self.tok_data = b'{"pretend": "tokenizer"}'
        self.specs = (
            ModelFile("model.onnx", "onnx/model.onnx", len(self.model_data), "sha256", hashlib.sha256(self.model_data).hexdigest()),
            ModelFile("tokenizer.json", "tokenizer.json", len(self.tok_data), "git-sha1",
                      hashlib.sha1(b"blob %d\0" % len(self.tok_data) + self.tok_data).hexdigest()),
        )
        self.dir = self.tmp / "models"

    def opener(self):
        return FakeOpener({"model.onnx": self.model_data, "tokenizer.json": self.tok_data})

    def test_downloads_and_verifies_both_files(self):
        opener = self.opener()
        code, out, _ = self.quiet(fetch_all, self.dir, self.specs, "https://example.test", opener)
        self.assertEqual(code, 0)
        self.assertEqual((self.dir / "model.onnx").read_bytes(), self.model_data)
        self.assertEqual((self.dir / "tokenizer.json").read_bytes(), self.tok_data)
        self.assertEqual(len(opener.urls), 2)
        self.assertTrue(all(REVISION in url for url in opener.urls))
        self.assertEqual(list(self.dir.glob("*.part")), [])

    def test_second_run_downloads_nothing(self):
        self.quiet(fetch_all, self.dir, self.specs, "https://example.test", self.opener())
        opener = self.opener()
        code, out, _ = self.quiet(fetch_all, self.dir, self.specs, "https://example.test", opener)
        self.assertEqual(code, 0)
        self.assertEqual(opener.urls, [])
        self.assertIn("already here", out)

    def test_corrupted_download_is_thrown_away(self):
        opener = FakeOpener({"model.onnx": b"Z" * len(self.model_data), "tokenizer.json": self.tok_data})
        code, _, err = self.quiet(fetch_all, self.dir, self.specs, "https://example.test", opener)
        self.assertEqual(code, 1)
        self.assertIn("fingerprint", err)
        self.assertFalse((self.dir / "model.onnx").exists())
        self.assertEqual(list(self.dir.glob("*.part")), [])

    def test_wrong_size_download_is_thrown_away(self):
        opener = FakeOpener({"model.onnx": self.model_data[:-1], "tokenizer.json": self.tok_data})
        code, _, err = self.quiet(fetch_all, self.dir, self.specs, "https://example.test", opener)
        self.assertEqual(code, 1)
        self.assertFalse((self.dir / "model.onnx").exists())

    def test_a_bad_file_already_on_disk_is_replaced(self):
        self.dir.mkdir()
        (self.dir / "model.onnx").write_bytes(b"old and wrong")
        code, _, _ = self.quiet(fetch_all, self.dir, self.specs, "https://example.test", self.opener())
        self.assertEqual(code, 0)
        self.assertEqual((self.dir / "model.onnx").read_bytes(), self.model_data)

    def test_network_failure_prints_the_browser_workaround(self):
        opener = FakeOpener(error=urllib.error.URLError("no network"))
        code, _, err = self.quiet(fetch_all, self.dir, self.specs, "https://example.test", opener)
        self.assertEqual(code, 1)
        self.assertIn("https://example.test/BAAI/bge-small-en-v1.5/resolve/", err)
        self.assertIn("save it as", err)
        self.assertIn("model.onnx", err)

    def test_certificate_failure_says_not_to_disable_checking(self):
        import ssl

        error = urllib.error.URLError(ssl.SSLCertVerificationError("bad certificate"))
        code, _, err = self.quiet(fetch_all, self.dir, self.specs, "https://example.test", FakeOpener(error=error))
        self.assertEqual(code, 1)
        self.assertIn("NOT switch certificate checking off", err)

    def test_files_saved_by_hand_are_accepted_after_a_failed_download(self):
        self.quiet(fetch_all, self.dir, self.specs, "https://example.test", FakeOpener(error=urllib.error.URLError("x")))
        (self.dir / "model.onnx").write_bytes(self.model_data)
        (self.dir / "tokenizer.json").write_bytes(self.tok_data)
        opener = self.opener()
        code, _, _ = self.quiet(fetch_all, self.dir, self.specs, "https://example.test", opener)
        self.assertEqual(code, 0)
        self.assertEqual(opener.urls, [])


if __name__ == "__main__":
    unittest.main()