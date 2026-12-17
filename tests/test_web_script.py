"""Checks on app.js (piece 3 of step 31) that need no browser: what it must never contain, and that every
name it uses (page ids, CSS classes, server addresses, limits) really exists on the other side."""
import re
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from paper_search.api import MAX_RESULTS, UploadSupport, create_app
from paper_search.citations import INVALID, UNCITED, WEAK
from paper_search.rag_prompt import MAX_QUESTION_CHARS, NO_ANSWER
from paper_search.sessions import IDLE_SECONDS, MAX_AGE_SECONDS, SessionStore
from paper_search.upload_check import ALLOWED_TYPES, MAX_FILE_BYTES, MAX_FILES, MAX_TOTAL_BYTES
from tests.fake_embedder import FakeEmbedder
from tests.test_web_page import CSS, HTML, JS_IDS

JS = (Path(__file__).resolve().parent.parent / "paper_search" / "web" / "app.js").read_text(encoding="utf-8")
CODE = re.sub(r"/\*.*?\*/", "", JS, flags=re.S)         # without the big comment at the top
MB = 1024 * 1024


class NeverContainTests(unittest.TestCase):
    def test_text_is_never_put_on_the_page_as_html_and_nothing_is_evaluated(self):
        for banned in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "createContextualFragment",
                       "DOMParser", "eval(", "new Function", "setTimeout(\"", "setTimeout('", "setInterval(\"",
                       "srcdoc", "javascript:", ".html("):
            self.assertFalse(banned in CODE, banned)

    def test_the_session_token_is_never_stored_or_sent_anywhere_but_the_header(self):
        for banned in ("localStorage", "sessionStorage", "document.cookie", "indexedDB", "caches.", "history.",
                       "location.", "sendBeacon", "postMessage", "BroadcastChannel", "?token", "&token", "console."):
            self.assertFalse(banned in CODE, banned)
        self.assertEqual(len(re.findall(r"Authorization", CODE)), 2)          # the normal call and the page-leaving delete

    def test_it_only_talks_to_its_own_server(self):
        for banned in ("http://", "https://", "XMLHttpRequest", "WebSocket", "EventSource", "import ", "require(",
                       "importScripts", "window.open", "<script", "<iframe"):
            self.assertFalse(banned in CODE, banned)
        calls = re.findall(r"""call\("[A-Z]+", ("|')([^"']*)""", CODE)
        self.assertTrue(calls)
        for _, path in calls:
            self.assertTrue(path.startswith("/"), path)
            self.assertFalse(path.startswith("//"), path)
        self.assertEqual(CODE.count("fetch("), 2)                              # call() and the page-leaving delete
        self.assertIn('"use strict"', JS)

    def test_the_credentials_and_referrer_are_not_sent_along(self):
        self.assertEqual(CODE.count('credentials: "omit"'), 2)
        self.assertEqual(CODE.count('referrerPolicy: "no-referrer"'), 2)
        self.assertIn('cache: "no-store"', CODE)


class NamesExistTests(unittest.TestCase):
    def test_every_id_the_script_asks_for_is_in_the_page_and_the_other_way_round(self):
        used = set(re.findall(r"\$\(\"([\w-]+)\"\)", CODE))
        html_ids = set(re.findall(r'\bid="([\w-]+)"', HTML))
        self.assertEqual(sorted(used - html_ids), [])
        self.assertEqual(sorted(set(JS_IDS) - used - {"files-notice", "files-label", "files-rules", "papers-note",
                                                       "panel-papers", "panel-files"}), [])
        self.assertEqual(sorted(i for i in JS_IDS if i not in html_ids), [])

    def test_every_css_class_the_script_creates_is_styled(self):
        styled = set(re.findall(r"\.([A-Za-z][\w-]*)", CSS))
        names = set()
        for argument in re.findall(r'make\("\w+", "([^"]*)"', CODE):
            names.update(argument.split())
        names.update(re.findall(r'classList\.(?:add|remove)\("([\w-]+)"', CODE))
        names.update(re.findall(r'"status" \+ \(kind \? " " \+ kind : ""\)', CODE) and ["working", "problem"])
        if '"stamp r" +' in CODE:
            names.discard("r")                   # "stamp r" is the start of r0 / r1 / r2, which are added next
            names.update(["r0", "r1", "r2"])
        self.assertTrue({"slip", "slips", "typed", "stamp", "verdict", "flags", "hit", "working", "problem"} <= names)
        for name in ("results", "ok"):
            names.discard(name)                  # these two only label the element
        self.assertEqual(sorted(names - styled), [])

    def test_the_addresses_it_calls_are_real_routes_with_the_right_method(self):
        app = create_app(object(), {}, object(), uploads=UploadSupport(SessionStore(), FakeEmbedder()))
        routes = {(method, route.path) for route in app.routes if hasattr(route, "methods") for method in route.methods}
        calls = {(method, path.split("?")[0]) for method, path in re.findall(r'call\("([A-Z]+)", "(/[^"]*)', CODE)}
        self.assertEqual(calls, {("GET", "/health"), ("POST", "/ask"), ("POST", "/search"), ("POST", "/session"),
                                 ("PUT", "/session/files"), ("POST", "/session/index"), ("POST", "/session/ask"),
                                 ("DELETE", "/session")})
        self.assertEqual(sorted(calls - routes), [])
        self.assertIn('method: "DELETE"', CODE)                                 # the page-leaving delete

    def test_the_request_bodies_use_the_field_names_the_server_expects(self):
        self.assertIn("json: { question: question }", CODE)
        self.assertEqual(CODE.count("json: { question: question }"), 2)        # /ask and /session/ask
        self.assertIn("json: { query: question, top_k: RESULTS_SHOWN }", CODE)
        client = TestClient(create_app(type("E", (), {"search": lambda s, q, k: []})(), {}, object()))
        self.assertEqual(client.post("/search", json={"query": "x", "top_k": 8}).status_code, 200)
        self.assertEqual(client.post("/search", json={"question": "x"}).status_code, 422)

    def test_the_answer_fields_it_reads_are_the_ones_the_api_sends(self):
        for field in ("answer", "sources", "citation_check", "truncated", "sent_to", "number", "title", "doc_id",
                      "checked", "ok", "threshold", "problems", "sentence", "code", "rank", "snippet", "results"):
            self.assertRegex(CODE, rf"\b{field}\b", field)
        sample = TestClient(create_app(type("E", (), {"search": lambda s, q, k: []})(), {}, object()))
        self.assertEqual(sample.post("/search", json={"query": "x"}).json(), {"query": "x", "results": []})

    def test_the_reasons_it_can_show_cover_every_problem_the_checker_can_report(self):
        found = set(re.findall(r"^\s+(\w+): \"", CODE[CODE.index("const PROBLEM_WORDS"):CODE.index("function checkView")], re.M))
        self.assertEqual(found, {UNCITED, INVALID, WEAK})


class LimitsMatchTests(unittest.TestCase):
    def test_the_client_side_limits_are_the_servers(self):
        self.assertIn(f"maxFiles: {MAX_FILES}", CODE)
        self.assertIn(f"maxFile: {MAX_FILE_BYTES // MB} * MB", CODE)
        self.assertIn(f"maxTotal: {MAX_TOTAL_BYTES // MB} * MB", CODE)
        extensions = re.search(r"const EXTENSIONS = \[(.*?)\]", CODE).group(1)
        self.assertEqual(sorted(re.findall(r'"([^"]+)"', extensions)), sorted(ALLOWED_TYPES))

    def test_the_fallback_times_are_the_servers(self):
        self.assertIn(f"idle > 0 ? idle : {IDLE_SECONDS * 1000}", CODE)
        self.assertIn(f"maxAge > 0 ? maxAge : {MAX_AGE_SECONDS * 1000}", CODE)
        self.assertIn(f"{IDLE_SECONDS // 60} minutes without use", CODE)

    def test_the_number_of_papers_asked_for_is_allowed(self):
        shown = int(re.search(r"const RESULTS_SHOWN = (\d+);", CODE).group(1))
        self.assertTrue(1 <= shown <= MAX_RESULTS)

    def test_the_question_limit_is_the_servers(self):
        self.assertEqual(MAX_QUESTION_CHARS, 1000)                              # the page's maxlength is checked in test_web_page
        self.assertNotIn("maxlength", CODE)                                      # the script never sets its own limit


class WordsTests(unittest.TestCase):
    def test_the_texts_that_promise_something_are_true_to_the_server(self):
        self.assertIn("Nothing was sent to Google", CODE)
        self.assertIn("Written by \" + data.sent_to", CODE)
        self.assertIn("cannot prove a claim is true", CODE)
        self.assertFalse(NO_ANSWER in CODE)           # the refusal sentence is shown as the server wrote it, never re-typed here

    def test_the_search_button_is_the_only_one_that_stays_on_the_server(self):
        self.assertIn('event.submitter && event.submitter.value === "ask"', CODE)
        self.assertIn('/ask", { json', CODE)


if __name__ == "__main__":
    unittest.main()