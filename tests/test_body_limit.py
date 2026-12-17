import asyncio
import json
import unittest

from fastapi.testclient import TestClient

from paper_search.api import MAX_BODY_BYTES, create_app
from paper_search.body_limit import BAD_LENGTH, TOO_LARGE, BodyLimitMiddleware
from paper_search.data import Document
from paper_search.llm import LlmReply

LIMIT = 100


def run(coro):
    return asyncio.run(coro)


async def call(app, headers=(), chunks=(b"",), scope_type="http", limit=LIMIT):
    """Send a request through the middleware. Returns (sent messages, how many times receive was called)."""
    middleware = BodyLimitMiddleware(app, limit)
    queue = list(chunks)
    calls = []

    async def receive():
        calls.append(1)
        if not queue:
            return {"type": "http.disconnect"}
        body = queue.pop(0)
        return {"type": "http.request", "body": body, "more_body": bool(queue)}

    sent = []

    async def send(message):
        sent.append(message)

    scope = {"type": scope_type, "headers": [(k.encode(), v.encode()) for k, v in headers]}
    await middleware(scope, receive, send)
    return sent, len(calls)


class ReadingApp:
    """Reads the whole body, then answers 200 with the size. Like FastAPI, it turns a client that left into a 400."""

    def __init__(self):
        self.calls = 0

    async def __call__(self, scope, receive, send):
        self.calls += 1
        size = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                await send({"type": "http.response.start", "status": 400, "headers": []})
                await send({"type": "http.response.body", "body": b"app saw a disconnect"})
                return
            size += len(message["body"])
            if not message.get("more_body"):
                break
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": str(size).encode()})


def status(sent):
    return sent[0]["status"]


def body(sent):
    return b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")


class MiddlewareTests(unittest.TestCase):
    def test_a_small_body_passes_through(self):
        app = ReadingApp()
        sent, _ = run(call(app, [("content-length", "5")], [b"hello"]))
        self.assertEqual((status(sent), body(sent), app.calls), (200, b"5", 1))

    def test_exactly_the_limit_passes_and_one_more_does_not(self):
        sent, _ = run(call(ReadingApp(), [("content-length", str(LIMIT))], [b"x" * LIMIT]))
        self.assertEqual((status(sent), body(sent)), (200, str(LIMIT).encode()))
        sent, _ = run(call(ReadingApp(), [("content-length", str(LIMIT + 1))], [b"x" * (LIMIT + 1)]))
        self.assertEqual(status(sent), 413)

    def test_a_body_with_no_length_header_is_counted_at_the_limit(self):
        sent, _ = run(call(ReadingApp(), [], [b"x" * 60, b"x" * 40]))
        self.assertEqual((status(sent), body(sent)), (200, b"100"))
        sent, _ = run(call(ReadingApp(), [], [b"x" * 60, b"x" * 41]))
        self.assertEqual(status(sent), 413)

    def test_a_declared_size_over_the_limit_is_refused_without_calling_the_app_or_reading(self):
        app = ReadingApp()
        sent, receives = run(call(app, [("content-length", "999999")], [b"x" * 10]))
        self.assertEqual(status(sent), 413)
        self.assertEqual((app.calls, receives), (0, 0))

    def test_a_header_that_lies_is_caught_while_counting(self):
        sent, _ = run(call(ReadingApp(), [("content-length", "5")], [b"x" * 60, b"x" * 60]))
        self.assertEqual(status(sent), 413)

    def test_chunks_stop_being_read_after_the_limit_and_the_apps_own_answer_is_dropped(self):
        chunks = [b"x" * 40] * 10
        sent, receives = run(call(ReadingApp(), [], chunks))
        self.assertEqual([m["type"] for m in sent], ["http.response.start", "http.response.body"])
        self.assertEqual(status(sent), 413)
        self.assertNotIn(b"disconnect", body(sent))
        self.assertEqual(receives, 3)                    # 40, 80, 120 -> over; the other 7 chunks are never taken

    def test_an_app_that_keeps_reading_after_the_limit_never_reaches_the_real_receive_again(self):
        class Greedy:
            async def __call__(self, scope, receive, send):
                for _ in range(5):
                    await receive()

        sent, receives = run(call(Greedy(), [], [b"x" * 60, b"x" * 60, b"x" * 60]))
        self.assertEqual(status(sent), 413)
        self.assertEqual(receives, 2)

    def test_the_app_never_receives_the_chunk_that_goes_over_the_limit(self):
        seen = []

        class Recording:
            async def __call__(self, scope, receive, send):
                while True:
                    message = await receive()
                    if message["type"] == "http.disconnect":
                        return
                    seen.append(len(message["body"]))
                    if not message.get("more_body"):
                        return

        sent, _ = run(call(Recording(), [], [b"x" * 60, b"x" * 60]))
        self.assertEqual(status(sent), 413)
        self.assertEqual(seen, [60])

    def test_an_app_that_never_reads_the_body_is_not_blamed(self):
        class Ignoring:
            async def __call__(self, scope, receive, send):
                await send({"type": "http.response.start", "status": 200, "headers": []})
                await send({"type": "http.response.body", "body": b"ok"})

        sent, _ = run(call(Ignoring(), [], [b"x" * 500]))
        self.assertEqual((status(sent), body(sent)), (200, b"ok"))

    def test_bad_content_length_headers_are_400_and_never_reach_the_app(self):
        for value in ("abc", "-5", "", "5.5", " 5", "1e3", "0x10"):
            app = ReadingApp()
            sent, _ = run(call(app, [("content-length", value)], [b"hi"]))
            self.assertEqual(status(sent), 400, value)
            self.assertEqual(json.loads(body(sent)), {"error": BAD_LENGTH})
            self.assertEqual(app.calls, 0)

    def test_two_content_length_headers_are_400(self):
        app = ReadingApp()
        sent, _ = run(call(app, [("content-length", "5"), ("content-length", "5")], [b"hello"]))
        self.assertEqual((status(sent), app.calls), (400, 0))

    def test_header_names_are_matched_exactly(self):
        sent, _ = run(call(ReadingApp(), [("x-content-length", "999999")], [b"hi"]))
        self.assertEqual(status(sent), 200)

    def test_an_empty_body_passes(self):
        sent, _ = run(call(ReadingApp(), [("content-length", "0")], [b""]))
        self.assertEqual((status(sent), body(sent)), (200, b"0"))

    def test_the_413_is_fixed_json_that_repeats_nothing(self):
        sent, _ = run(call(ReadingApp(), [], [b"SECRET" * 100]))
        self.assertEqual(status(sent), 413)
        self.assertEqual(json.loads(body(sent)), {"error": TOO_LARGE})
        self.assertNotIn(b"SECRET", body(sent))
        headers = dict(sent[0]["headers"])
        self.assertEqual(headers[b"content-type"], b"application/json")
        self.assertEqual(int(headers[b"content-length"]), len(body(sent)))

    def test_other_scope_types_pass_straight_through(self):
        for kind in ("lifespan", "websocket"):
            seen = []

            async def app(scope, receive, send, seen=seen):
                seen.append(scope["type"])

            run(call(app, [("content-length", "999999")], scope_type=kind))
            self.assertEqual(seen, [kind])

    def test_the_limit_must_be_a_positive_whole_number(self):
        for bad in (0, -1, 1.5, "100", None, True):
            with self.assertRaises(ValueError, msg=repr(bad)):
                BodyLimitMiddleware(ReadingApp(), bad)
        BodyLimitMiddleware(ReadingApp(), 1)


CORPUS = {"d1": Document("d1", "Aspirin", "Aspirin lowers PGE2 in cells.")}


class Engine:
    def __init__(self):
        self.calls = []

    def search(self, query, top_k):
        self.calls.append(query)
        return [("d1", 0.9)]


class Llm:
    def generate(self, prompt):
        return LlmReply("Aspirin lowers PGE2 in cells [1].", False)


class InTheAppTests(unittest.TestCase):
    def setUp(self):
        self.engine = Engine()
        self.client = TestClient(create_app(self.engine, CORPUS, Llm(), max_body_bytes=200), raise_server_exceptions=False)

    def test_the_default_limit(self):
        self.assertEqual(MAX_BODY_BYTES, 16 * 1024)

    def test_a_big_body_is_413_on_both_endpoints_and_nothing_runs(self):
        for path, field in (("/search", "query"), ("/ask", "question")):
            response = self.client.post(path, json={field: "SECRET " * 100})
            self.assertEqual(response.status_code, 413, path)
            self.assertEqual(response.json(), {"error": TOO_LARGE})
            self.assertNotIn("SECRET", response.text)
        self.assertEqual(self.engine.calls, [])

    def test_a_big_body_with_no_length_header_is_413_too(self):
        def chunks():
            for _ in range(10):
                yield b'{"query": "' + b"x" * 40 + b'"}'

        response = self.client.post("/search", content=chunks(), headers={"content-type": "application/json"})
        self.assertEqual(response.status_code, 413)
        self.assertEqual(self.engine.calls, [])

    def test_a_small_body_still_works(self):
        self.assertEqual(self.client.post("/search", json={"query": "aspirin"}).status_code, 200)
        self.assertEqual(self.client.post("/ask", json={"question": "aspirin?"}).status_code, 200)
        self.assertEqual(self.client.get("/health").status_code, 200)

    def test_the_real_default_limit_still_lets_a_too_long_question_get_its_own_422(self):
        client = TestClient(create_app(Engine(), CORPUS, Llm()), raise_server_exceptions=False)
        self.assertEqual(client.post("/ask", json={"question": "x" * 1001}).status_code, 422)
        self.assertEqual(client.post("/ask", json={"question": "x" * MAX_BODY_BYTES}).status_code, 413)


if __name__ == "__main__":
    unittest.main()