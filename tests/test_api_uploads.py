import logging
import threading
import unittest
from unittest import mock

from fastapi.testclient import TestClient

from paper_search import api as module
from paper_search import upload_index
from paper_search.api import UploadSupport, create_app
from paper_search.data import Document
from paper_search.llm import LlmError, LlmReply
from paper_search.sessions import IDLE_SECONDS, MAX_SESSIONS, SessionStore
from paper_search.upload_check import MAX_FILE_BYTES, MAX_FILES
from tests.fake_embedder import FakeEmbedder
from tests.pdf_files import make_pdf

COOKING = "Boil the pasta in salted water for ten minutes. Drain it and add tomato sauce."
SPACE = "The telescope observed a distant galaxy. Its light took billions of years to arrive."
SECRET = "TOPSECRET-PLAN: the vault code is hidden under the blue stapler."


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class FakeEngine:
    def search(self, query, top_k):
        return [("d1", 1.0)]


class FakeLlm:
    def __init__(self, text="Boil the pasta in salted water for ten minutes [1].", error=None):
        self.text, self.error, self.prompts = text, error, []

    def generate(self, prompt):
        self.prompts.append(prompt)
        if self.error:
            raise self.error
        return LlmReply(self.text, False)


class Base(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.store = SessionStore(clock=self.clock)
        self.embedder = FakeEmbedder()
        self.llm = FakeLlm()
        app = create_app(FakeEngine(), {"d1": Document("d1", "T", "x")}, self.llm,
                         uploads=UploadSupport(self.store, self.embedder))
        self.client = TestClient(app, raise_server_exceptions=False)

    def start(self):
        response = self.client.post("/session")
        self.assertEqual(response.status_code, 201)
        return response.json()["token"]

    def put(self, token, name, data, **kw):
        headers = {"Authorization": f"Bearer {token}"} if token is not None else {}
        return self.client.put("/session/files", params={"name": name}, content=data, headers=headers, **kw)

    def post(self, path, token, **kw):
        headers = {"Authorization": f"Bearer {token}"} if token is not None else {}
        return self.client.post(path, headers=headers, **kw)

    def ready(self, files=(("cooking.txt", COOKING),)):
        token = self.start()
        for name, text in files:
            self.assertEqual(self.put(token, name, text.encode()).status_code, 200)
        self.assertEqual(self.post("/session/index", token).status_code, 200)
        return token


class SwitchTests(unittest.TestCase):
    def test_uploads_are_off_unless_asked_for(self):
        client = TestClient(create_app(FakeEngine(), {"d1": Document("d1", "T", "x")}, FakeLlm()))
        for method, path in (("post", "/session"), ("put", "/session/files"), ("post", "/session/index"),
                             ("post", "/session/ask"), ("delete", "/session")):
            self.assertEqual(getattr(client, method)(path).status_code, 404, path)
        self.assertEqual(client.get("/health").json(), {"status": "ok", "documents": 1})

    def test_health_says_when_uploads_are_on(self):
        app = create_app(FakeEngine(), {"d1": Document("d1", "T", "x")}, FakeLlm(),
                         uploads=UploadSupport(SessionStore(), FakeEmbedder()))
        self.assertEqual(TestClient(app).get("/health").json(), {"status": "ok", "documents": 1, "uploads": True})


class FlowTests(Base):
    def test_the_whole_flow(self):
        token = self.start()
        first = self.put(token, "cooking.txt", COOKING.encode())
        self.assertEqual((first.status_code, first.json()), (200, {"file_number": 1, "name": "cooking.txt"}))
        second = self.put(token, "space.pdf", make_pdf([SPACE]))
        self.assertEqual(second.json(), {"file_number": 2, "name": "space.pdf"})
        indexed = self.post("/session/index", token)
        self.assertEqual((indexed.status_code, indexed.json()),
                         (200, {"files": 2, "passages": 2, "duplicates": 0, "names": ["cooking.txt", "space.pdf"]}))
        answer = self.post("/session/ask", token, json={"question": "How long to boil pasta?"})
        body = answer.json()
        self.assertEqual(answer.status_code, 200)
        self.assertEqual(body["answer"], "Boil the pasta in salted water for ten minutes [1].")
        self.assertEqual(body["sources"][0], {"number": 1, "doc_id": "1.1", "title": "cooking.txt"})
        self.assertEqual((body["sent_to"], body["citation_check"]["ok"]), ("Google Gemini", True))
        self.assertEqual(self.client.delete("/session", headers={"Authorization": f"Bearer {token}"}).status_code, 204)
        self.assertEqual(self.post("/session/ask", token, json={"question": "again?"}).status_code, 401)
        self.assertEqual(self.store.count(), 0)

    def test_the_session_answer_describes_the_limits(self):
        body = self.client.post("/session").json()
        self.assertEqual((body["idle_seconds"], body["max_age_seconds"], body["max_files"], body["max_file_bytes"]),
                         (IDLE_SECONDS, 3600, MAX_FILES, MAX_FILE_BYTES))
        self.assertGreaterEqual(len(body["token"]), 43)

    def test_the_index_is_guarded_by_its_own_lock(self):
        token = self.ready()
        self.assertIsInstance(self.store.get_index(token).engine, module._OneAtATime)

    def test_every_session_answer_is_marked_not_cacheable(self):
        token = self.start()
        responses = [self.client.post("/session"), self.put(token, "a.txt", COOKING.encode()), self.put(token, "b.exe", b"x"),
                     self.post("/session/index", token), self.post("/session/ask", token, json={"question": "pasta?"}),
                     self.post("/session/ask", token, json={"question": "pasta?"}), self.post("/session/index", "nope"),
                     self.client.delete("/session", headers={"Authorization": f"Bearer {token}"})]
        for response in responses:
            self.assertEqual(response.headers["cache-control"], "no-store", response.request.url)

    def test_duplicates_are_reported(self):
        token = self.start()
        self.put(token, "a.txt", COOKING.encode())
        self.put(token, "b.txt", COOKING.encode())
        self.assertEqual(self.post("/session/index", token).json()["duplicates"], 1)


class TokenTests(Base):
    def calls(self, token):
        headers = {"Authorization": token.encode("utf-8")} if token is not None else {}      # bytes: may hold non-ASCII
        return [self.client.put("/session/files", params={"name": "a.txt"}, content=b"words", headers=headers),
                self.client.post("/session/index", headers=headers),
                self.client.post("/session/ask", json={"question": "pasta?"}, headers=headers),
                self.client.delete("/session", headers=headers)]

    def test_a_missing_or_wrong_token_gets_the_same_401_everywhere(self):
        good = self.start()
        self.client.delete("/session", headers={"Authorization": f"Bearer {good}"})
        for header in (None, "", "Bearer", "Bearer ", "Bearer nonsense", "Basic abc", f"Token {good}", good, f"Bearer {good}",
                       "Bearer " + "x" * 500, "Bearer \u00e9\u00e9"):
            for response in self.calls(header):
                self.assertEqual((response.status_code, response.json()), (401, {"error": module.NO_SESSION}), header)

    def test_the_scheme_name_is_not_case_sensitive(self):
        token = self.start()
        response = self.client.put("/session/files", params={"name": "a.txt"}, content=b"words",
                                   headers={"Authorization": f"bearer {token}"})
        self.assertEqual(response.status_code, 200)

    def test_the_token_must_be_in_the_header_not_the_address(self):
        token = self.start()
        response = self.client.post(f"/session/index?token={token}")
        self.assertEqual(response.status_code, 401)

    def test_an_expired_session_is_a_401(self):
        token = self.ready()
        self.clock.now += IDLE_SECONDS + 1
        self.assertEqual(self.post("/session/ask", token, json={"question": "pasta?"}).status_code, 401)
        self.assertEqual(self.store.count(), 0)

    def test_the_session_limit_is_a_503(self):
        for _ in range(MAX_SESSIONS):
            self.start()
        response = self.client.post("/session")
        self.assertEqual((response.status_code, response.json()), (503, {"error": module.BUSY}))
        self.clock.now += IDLE_SECONDS + 1
        self.assertEqual(self.client.post("/session").status_code, 201)


class IsolationTests(Base):
    def test_one_visitor_never_sees_another_visitors_files(self):
        alice = self.ready([("alice.txt", COOKING)])
        bob = self.ready([("bob.txt", SECRET)])
        self.llm.text = "Something [1]."
        answer = self.post("/session/ask", alice, json={"question": "What is the vault code hidden under?"})
        self.assertEqual(answer.status_code, 200)
        self.assertEqual([s["title"] for s in answer.json()["sources"]], ["alice.txt"])
        self.assertTrue(self.llm.prompts)
        self.assertTrue(all("TOPSECRET" not in prompt and "stapler" not in prompt for prompt in self.llm.prompts))
        self.assertNotIn("TOPSECRET", answer.text)
        bobs = self.post("/session/ask", bob, json={"question": "What is the vault code hidden under?"})
        self.assertEqual([s["title"] for s in bobs.json()["sources"]], ["bob.txt"])
        self.assertIn("stapler", self.llm.prompts[-1])
        self.assertNotIn("Boil the pasta", self.llm.prompts[-1])

    def test_ending_one_session_leaves_the_other_working(self):
        alice, bob = self.ready(), self.ready([("b.txt", SPACE)])
        self.client.delete("/session", headers={"Authorization": f"Bearer {alice}"})
        self.assertEqual(self.post("/session/ask", alice, json={"question": "pasta?"}).status_code, 401)
        self.assertEqual(self.post("/session/ask", bob, json={"question": "galaxy?"}).status_code, 200)

    def test_the_regular_ask_never_sees_uploads(self):
        self.ready([("bob.txt", SECRET)])
        self.client.post("/ask", json={"question": "vault code?"})
        self.assertTrue(all("TOPSECRET" not in prompt for prompt in self.llm.prompts))


class UploadRefusalTests(Base):
    def test_bad_files_are_422_with_a_safe_message(self):
        token = self.start()
        for name, data, text in (("a.exe", b"words", "not allowed"), ("a.txt", b"", "empty"), ("a.txt", b"x\x00y", "binary"),
                                 ("a.pdf", b"just text", "not a PDF"), ("a.txt", b"---", "no readable text"),
                                 ("../../x.exe", SECRET.encode(), "not allowed"), ("a.txt", b"%PDF-" + SECRET.encode(), "binary")):
            response = self.put(token, name, data)
            self.assertEqual(response.status_code, 422, name)
            self.assertIn(text, response.json()["error"])
            self.assertNotIn("TOPSECRET", response.text)
        self.assertEqual(self.put(token, "ok.txt", COOKING.encode()).json()["file_number"], 1)      # nothing bad was kept

    def test_a_missing_or_too_long_name_is_422(self):
        token = self.start()
        headers = {"Authorization": f"Bearer {token}"}
        self.assertEqual(self.client.put("/session/files", content=b"words", headers=headers).status_code, 422)
        self.assertEqual(self.put(token, "a" * 300 + ".txt", b"words").status_code, 422)

    def test_the_422_for_a_missing_name_repeats_nothing(self):
        token = self.start()
        response = self.client.put("/session/files", content=SECRET.encode(), headers={"Authorization": f"Bearer {token}"})
        self.assertNotIn("TOPSECRET", response.text)

    def test_the_file_size_limit_for_uploads_only(self):
        token = self.start()
        ok = (b"word " * MAX_FILE_BYTES)[:MAX_FILE_BYTES]
        self.assertEqual(self.put(token, "big.txt", ok).status_code, 200)
        too_big = self.put(token, "big2.txt", ok + b"x")
        self.assertEqual(too_big.status_code, 413)
        big_question = self.post("/session/ask", token, content=b"x" * (module.MAX_BODY_BYTES + 1))
        self.assertEqual(big_question.status_code, 413)
        for path in ("/search", "/ask", "/session", "/session/index"):
            self.assertEqual(self.client.post(path, content=b"x" * (module.MAX_BODY_BYTES + 1)).status_code, 413, path)

    def test_the_session_limits_are_422(self):
        token = self.start()
        for i in range(MAX_FILES):
            self.assertEqual(self.put(token, f"f{i}.txt", COOKING.encode()).status_code, 200)
        response = self.put(token, "extra.txt", COOKING.encode())
        self.assertEqual(response.status_code, 422)
        self.assertIn("Too many files", response.json()["error"])

    def test_the_total_size_limit(self):
        token = self.start()
        chunk = (b"word " * MAX_FILE_BYTES)[:MAX_FILE_BYTES]
        self.assertEqual(self.put(token, "a.txt", chunk).status_code, 200)
        self.assertEqual(self.put(token, "b.txt", chunk).status_code, 200)
        response = self.put(token, "c.txt", chunk)
        self.assertEqual(response.status_code, 422)
        self.assertIn("too large together", response.json()["error"])

    def test_a_closed_session_refuses_files_before_reading_them(self):
        token = self.ready()
        with mock.patch.object(module, "read_upload") as read:
            response = self.put(token, "late.pdf", make_pdf(["late"]))
        self.assertEqual(response.status_code, 409)
        read.assert_not_called()

    def test_the_slow_file_reading_runs_off_the_event_loop(self):
        token = self.start()
        real = module.run_in_threadpool
        calls = []

        async def spy(function, *args, **kwargs):
            calls.append(function)
            return await real(function, *args, **kwargs)

        with mock.patch.object(module, "run_in_threadpool", spy):
            self.assertEqual(self.put(token, "a.txt", COOKING.encode()).status_code, 200)
        self.assertEqual(calls, [module.read_upload])

    def test_a_bad_token_is_refused_before_any_pdf_work(self):
        with mock.patch.object(module, "read_upload") as read:
            self.assertEqual(self.put("nope", "a.pdf", make_pdf(["x"])).status_code, 401)
        read.assert_not_called()

    def test_a_pdf_that_fails_is_422_not_500(self):
        token = self.start()
        for data, text in ((make_pdf([""]), "no readable text"), (b"%PDF-1.4 garbage", "could not be read")):
            response = self.put(token, "a.pdf", data)
            self.assertEqual(response.status_code, 422)
            self.assertIn(text, response.json()["error"])


class StateTests(Base):
    def test_index_needs_a_file_and_can_run_once(self):
        token = self.start()
        self.assertEqual(self.post("/session/index", token).status_code, 409)
        self.put(token, "a.txt", COOKING.encode())
        self.assertEqual(self.post("/session/index", token).status_code, 200)
        again = self.post("/session/index", token)
        self.assertEqual(again.status_code, 409)
        self.assertIn("already indexed", again.json()["error"])

    def test_asking_before_indexing_is_409(self):
        token = self.start()
        self.put(token, "a.txt", COOKING.encode())
        response = self.post("/session/ask", token, json={"question": "pasta?"})
        self.assertEqual((response.status_code, response.json()), (409, {"error": "The files are not indexed yet."}))

    def test_files_cannot_be_added_after_indexing(self):
        token = self.ready()
        response = self.put(token, "more.txt", SPACE.encode())
        self.assertEqual(response.status_code, 409)

    def test_ask_is_validated_like_the_regular_ask(self):
        token = self.ready()
        for body in ({"question": ""}, {"question": "x" * 1001}, {"question": "ok", "top_k": 0}, {"question": "ok", "top_k": 9},
                     {"question": "ok", "extra": 1}, {"question": "ok", "top_k": "3"}, {}):
            self.assertEqual(self.post("/session/ask", token, json=body).status_code, 422, body)
        self.assertEqual(self.llm.prompts, [])

    def test_an_llm_failure_is_a_502_with_a_fixed_sentence(self):
        token = self.ready()
        self.llm.error = LlmError("secret key sk-123 failed")
        response = self.post("/session/ask", token, json={"question": "pasta?"})
        self.assertEqual((response.status_code, response.json()), (502, {"error": module.LLM_FAILED}))
        self.assertNotIn("sk-123", response.text)
        self.llm.error = None
        self.assertEqual(self.post("/session/ask", token, json={"question": "pasta?"}).status_code, 200)      # session survives


class IndexFailureTests(Base):
    def test_too_many_passages_is_422_and_the_session_is_deleted(self):
        token = self.start()
        self.put(token, "a.txt", COOKING.encode())
        with mock.patch.object(upload_index, "MAX_CHUNKS", 0):
            response = self.post("/session/index", token)
        self.assertEqual(response.status_code, 422)
        self.assertIn("too many passages", response.json()["error"])
        self.assertEqual(self.post("/session/ask", token, json={"question": "pasta?"}).status_code, 401)

    def test_a_crash_while_indexing_is_a_fixed_500_and_nothing_leaks(self):
        token = self.start()
        self.put(token, "TOPSECRETNAME.txt", COOKING.encode())
        self.embedder.on_call = lambda: (_ for _ in ()).throw(RuntimeError("TOPSECRET " + token))
        with self.assertLogs("paper_search.api", level="ERROR") as logs:
            response = self.post("/session/index", token)
        self.assertEqual((response.status_code, response.json()), (500, {"error": module.INDEX_FAILED}))
        self.assertNotIn("TOPSECRET", response.text + "".join(logs.output))
        self.assertNotIn(token, "".join(logs.output))
        self.assertEqual(self.store.count(), 0)

    def test_a_session_that_ends_while_indexing_gets_a_401_and_keeps_nothing(self):
        token = self.start()
        self.put(token, "a.txt", COOKING.encode())
        self.embedder.on_call = lambda: setattr(self.clock, "now", self.clock.now + IDLE_SECONDS + 1)
        response = self.post("/session/index", token)
        self.assertEqual(response.status_code, 401)
        self.assertEqual(self.store.count(), 0)

    def test_a_second_indexing_run_at_the_same_time_is_a_429(self):
        first = self.start()
        self.put(first, "a.txt", COOKING.encode())
        second = self.start()
        self.put(second, "b.txt", SPACE.encode())
        inside, release = threading.Event(), threading.Event()

        def block():
            inside.set()
            release.wait(10)

        self.embedder.on_call = block
        results = []
        worker = threading.Thread(target=lambda: results.append(self.post("/session/index", first)))
        worker.start()
        self.assertTrue(inside.wait(10))
        busy = self.post("/session/index", second)
        self.assertEqual((busy.status_code, busy.json()), (429, {"error": module.INDEXING_BUSY}))
        self.embedder.on_call = None
        release.set()
        worker.join(10)
        self.assertEqual(results[0].status_code, 200)
        self.assertEqual(self.post("/session/index", second).status_code, 200)      # the busy one was not harmed

    def test_the_slot_is_freed_after_a_failure(self):
        token = self.start()
        self.put(token, "a.txt", COOKING.encode())
        self.embedder.on_call = lambda: (_ for _ in ()).throw(RuntimeError("x"))
        self.assertEqual(self.post("/session/index", token).status_code, 500)
        self.embedder.on_call = None
        again = self.ready()
        self.assertIsNotNone(again)


class LoggingTests(Base):
    def test_nothing_private_is_logged(self):
        package_log = logging.getLogger("paper_search")
        self.addCleanup(package_log.setLevel, package_log.level)
        package_log.setLevel(logging.DEBUG)
        with self.assertLogs("paper_search", level="DEBUG") as logs:
            logging.getLogger("paper_search.api").debug("start")
            token = self.ready([("TOPSECRETNAME.txt", SECRET)])
            self.llm.error = LlmError("TOPSECRET failure")
            self.post("/session/ask", token, json={"question": "TOPSECRET question?"})
            self.client.delete("/session", headers={"Authorization": f"Bearer {token}"})
        output = "".join(logs.output)
        for private in ("TOPSECRET", "stapler", token):
            self.assertNotIn(private, output)


if __name__ == "__main__":
    unittest.main()