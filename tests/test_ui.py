import tempfile
import unittest
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from paper_search import ui
from paper_search.api import create_app
from paper_search.data import Document
from paper_search.llm import LlmReply
from paper_search.ui import CSP, HEADERS, MAX_PAGE_BYTES, PAGES, UiError, add_ui_routes, load_pages

FILES = {"index.html": "<!doctype html><title>t</title>\u00e9", "app.css": "body{color:red}", "app.js": "console.log(1)"}


def make_dir(files=None):
    folder = tempfile.TemporaryDirectory()
    for name, text in (files or FILES).items():
        (Path(folder.name) / name).write_bytes(text.encode("utf-8") if isinstance(text, str) else text)
    return folder


class Base(unittest.TestCase):
    def setUp(self):
        self.folder = make_dir()
        self.addCleanup(self.folder.cleanup)

    def client(self, web_dir=None):
        app = FastAPI()
        add_ui_routes(app, web_dir or self.folder.name)
        return TestClient(app)


class ServingTests(Base):
    def test_the_three_addresses_serve_their_files(self):
        client = self.client()
        for address, (name, media_type) in PAGES.items():
            response = client.get(address)
            self.assertEqual(response.status_code, 200, address)
            self.assertEqual(response.content, FILES[name].encode("utf-8"))
            self.assertEqual(response.headers["content-type"], media_type)

    def test_the_content_types_are_the_agreed_ones(self):
        self.assertEqual({a: m for a, (_, m) in PAGES.items()},
                         {"/": "text/html; charset=utf-8", "/app.css": "text/css; charset=utf-8",
                          "/app.js": "text/javascript; charset=utf-8"})

    def test_every_answer_has_every_security_header(self):
        client = self.client()
        for address in PAGES:
            response = client.get(address)
            for name, value in HEADERS.items():
                self.assertEqual(response.headers[name], value, (address, name))
        self.assertEqual(set(HEADERS), {"Content-Security-Policy", "X-Content-Type-Options", "Referrer-Policy",
                                        "Permissions-Policy", "Cross-Origin-Opener-Policy", "Cache-Control"})

    def test_the_policy_is_strict(self):
        for forbidden in ("unsafe-inline", "unsafe-eval", "*", "http:", "https:", "blob:"):
            self.assertNotIn(forbidden, CSP)
        for needed in ("default-src 'none'", "script-src 'self'", "style-src 'self'", "connect-src 'self'",
                       "frame-ancestors 'none'", "base-uri 'none'", "form-action 'none'"):
            self.assertIn(needed, CSP)
        self.assertEqual(HEADERS["X-Content-Type-Options"], "nosniff")
        self.assertEqual(HEADERS["Referrer-Policy"], "no-referrer")
        self.assertEqual(HEADERS["Cache-Control"], "no-cache")

    def test_head_works_and_has_the_headers(self):
        client = self.client()
        response = client.head("/")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, b"")
        self.assertEqual(response.headers["content-security-policy"], CSP)

    def test_other_methods_are_refused(self):
        client = self.client()
        for method in ("post", "put", "delete", "patch"):
            self.assertEqual(getattr(client, method)("/").status_code, 405, method)

    def test_nothing_else_is_served(self):
        client = self.client()
        for address in ("/index.html", "/app.js/x", "/../index.html", "/%2e%2e/index.html", "/web/app.js",
                        "/APP.JS", "/favicon.ico", "/app.css%00", "/.env", "/paper_search/ui.py"):
            self.assertEqual(client.get(address).status_code, 404, address)

    def test_a_trailing_slash_can_only_lead_to_the_same_file(self):
        response = self.client().get("/app.css/", follow_redirects=False)
        self.assertIn(response.status_code, (307, 308, 404))
        if response.status_code != 404:
            self.assertEqual(response.headers["location"].split("?")[0].rstrip("/").rsplit("/", 1)[-1], "app.css")

    def test_the_query_string_does_not_choose_a_file(self):
        response = self.client().get("/?file=app.js&name=../x")
        self.assertEqual(response.content, FILES["index.html"].encode("utf-8"))

    def test_files_are_read_once_at_start_up(self):
        client = self.client()
        (Path(self.folder.name) / "app.js").write_text("changed")
        self.assertEqual(client.get("/app.js").content, b"console.log(1)")

    def test_the_routes_are_not_in_the_public_schema(self):
        app = FastAPI()
        add_ui_routes(app, self.folder.name)
        self.assertEqual(app.openapi()["paths"], {})


class LoadingTests(Base):
    def test_a_missing_file_is_named(self):
        for name in FILES:
            folder = make_dir({k: v for k, v in FILES.items() if k != name})
            self.addCleanup(folder.cleanup)
            with self.assertRaisesRegex(UiError, name.replace(".", r"\.") + " could not be read"):
                load_pages(folder.name)

    def test_an_empty_or_blank_file_is_refused(self):
        for blank in ("", "  \n\t "):
            folder = make_dir({**FILES, "app.css": blank})
            self.addCleanup(folder.cleanup)
            with self.assertRaisesRegex(UiError, r"app\.css is empty"):
                load_pages(folder.name)

    def test_a_big_file_is_refused_but_the_limit_itself_is_fine(self):
        big = make_dir({**FILES, "app.js": "x" * (MAX_PAGE_BYTES + 1)})
        self.addCleanup(big.cleanup)
        with self.assertRaisesRegex(UiError, r"app\.js is larger than 256 KB"):
            load_pages(big.name)
        edge = make_dir({**FILES, "app.js": "x" * MAX_PAGE_BYTES})
        self.addCleanup(edge.cleanup)
        self.assertEqual(len(load_pages(edge.name)["/app.js"][0]), MAX_PAGE_BYTES)

    def test_a_file_that_is_not_utf8_is_refused(self):
        folder = make_dir({**FILES, "index.html": b"\xff\xfe\x00bad"})
        self.addCleanup(folder.cleanup)
        with self.assertRaisesRegex(UiError, r"index\.html is not valid UTF-8"):
            load_pages(folder.name)

    def test_a_missing_folder_is_a_clear_error(self):
        with self.assertRaisesRegex(UiError, "could not be read"):
            load_pages(Path(self.folder.name) / "nope")

    def test_a_bad_file_adds_no_routes(self):
        folder = make_dir({**FILES, "app.js": ""})
        self.addCleanup(folder.cleanup)
        app = FastAPI()
        with self.assertRaises(UiError):
            add_ui_routes(app, folder.name)
        self.assertEqual(TestClient(app).get("/").status_code, 404)

    def test_the_default_folder_is_next_to_this_code(self):
        self.assertEqual(ui.WEB_DIR, Path(ui.__file__).resolve().parent / "web")

    def test_the_error_does_not_show_file_contents(self):
        folder = make_dir({**FILES, "index.html": b"SECRET\xff"})
        self.addCleanup(folder.cleanup)
        with self.assertRaises(UiError) as caught:
            load_pages(folder.name)
        self.assertNotIn("SECRET", str(caught.exception))


class WithTheApiTests(Base):
    def test_the_page_does_not_hide_the_api(self):
        class Engine:
            def search(self, query, top_k):
                return [("d1", 1.0)]

        class Llm:
            def generate(self, prompt):
                return LlmReply("Aspirin [1].", False)

        app = create_app(Engine(), {"d1": Document("d1", "Aspirin", "Aspirin works.")}, Llm())
        add_ui_routes(app, self.folder.name)
        client = TestClient(app)
        self.assertEqual(client.get("/health").json(), {"status": "ok", "documents": 1})
        self.assertEqual(client.post("/search", json={"query": "aspirin"}).status_code, 200)
        self.assertEqual(client.post("/ask", json={"question": "aspirin?"}).status_code, 200)
        self.assertEqual(client.get("/").status_code, 200)
        self.assertNotIn("content-security-policy", client.get("/health").headers)       # only the page gets them
        self.assertEqual(client.get("/docs").status_code, 404)


if __name__ == "__main__":
    unittest.main()