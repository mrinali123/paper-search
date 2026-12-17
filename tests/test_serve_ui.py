import contextlib
import io
import unittest
from unittest import mock

from fastapi.testclient import TestClient

from paper_search import serve
from paper_search.ui import UiError
from tests.fake_embedder import FakeEmbedder
from tests.test_serve_uploads import FakeEngine, FakeLlm, FakeSplit, Runner


def start(argv=(), patch_pages=None):
    runner, out, err = Runner(), io.StringIO(), io.StringIO()
    with mock.patch.object(serve, "load_split", return_value=FakeSplit()) as load_split, \
         mock.patch.object(serve, "build_engine", return_value=FakeEngine()), \
         mock.patch.object(serve, "make_client", return_value=FakeLlm()), \
         mock.patch.object(serve.Embedder, "from_directory", return_value=FakeEmbedder()), \
         mock.patch.object(serve, "start_reaper", mock.Mock(return_value=(mock.Mock(), mock.Mock()))), \
         contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        if patch_pages is not None:
            with mock.patch.object(serve, "load_pages", side_effect=patch_pages):
                code = serve.main(list(argv), run=runner)
        else:
            code = serve.main(list(argv), run=runner)
    return code, runner, out.getvalue(), err.getvalue(), load_split


class WebPageOnTests(unittest.TestCase):
    def test_the_page_is_served_by_default_and_its_address_is_printed(self):
        code, runner, out, err, _ = start()
        self.assertEqual(code, 0)
        self.assertIn("Web page: http://127.0.0.1:8000/", out)
        client = TestClient(runner.calls[0][0])
        page = client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn("text/html", page.headers["content-type"])
        self.assertIn("script-src 'self'", page.headers["content-security-policy"])
        self.assertEqual(client.get("/app.js").status_code, 200)
        self.assertEqual(client.get("/app.css").status_code, 200)
        self.assertEqual(err, "")

    def test_the_printed_address_follows_the_port(self):
        _, _, out, _, _ = start(["--port", "9000"])
        self.assertIn("Web page: http://127.0.0.1:9000/", out)

    def test_the_api_still_works_next_to_the_page(self):
        _, runner, _, _, _ = start()
        client = TestClient(runner.calls[0][0])
        self.assertEqual(client.get("/health").json(), {"status": "ok", "documents": 1})
        self.assertEqual(client.post("/search", json={"query": "aspirin"}).json()["results"][0]["doc_id"], "d1")
        self.assertEqual(client.get("/docs").status_code, 404)

    def test_with_uploads_the_page_and_the_session_routes_both_work(self):
        _, runner, out, _, _ = start(["--uploads"])
        client = TestClient(runner.calls[0][0])
        self.assertEqual(client.get("/").status_code, 200)
        self.assertEqual(client.get("/health").json(), {"status": "ok", "documents": 1, "uploads": True})
        self.assertEqual(client.post("/session").status_code, 201)
        self.assertIn("Web page:", out)

    def test_without_uploads_the_page_is_served_but_the_session_routes_are_not(self):
        _, runner, _, _, _ = start()
        client = TestClient(runner.calls[0][0])
        self.assertEqual(client.get("/").status_code, 200)
        self.assertEqual(client.post("/session").status_code, 404)


class WebPageOffTests(unittest.TestCase):
    def test_no_ui_serves_no_page_and_says_nothing_about_one(self):
        code, runner, out, _, _ = start(["--no-ui"])
        self.assertEqual(code, 0)
        self.assertNotIn("Web page", out)
        client = TestClient(runner.calls[0][0])
        for path in ("/", "/app.js", "/app.css"):
            self.assertEqual(client.get(path).status_code, 404, path)
        self.assertEqual(client.get("/health").json(), {"status": "ok", "documents": 1})

    def test_no_ui_does_not_even_look_at_the_page_files(self):
        def boom():
            raise UiError("broken")

        code, _, _, err, _ = start(["--no-ui"], patch_pages=boom)
        self.assertEqual(code, 0)
        self.assertEqual(err, "")


class BrokenPageTests(unittest.TestCase):
    def test_a_broken_page_file_is_a_clean_error_before_the_slow_loading(self):
        def boom():
            raise UiError("web/app.js is missing")

        code, runner, out, err, load_split = start(patch_pages=boom)
        self.assertEqual(code, 1)
        self.assertIn("ERROR: web/app.js is missing", err)
        self.assertEqual(runner.calls, [])
        load_split.assert_not_called()
        self.assertNotIn("Ready", out)


if __name__ == "__main__":
    unittest.main()