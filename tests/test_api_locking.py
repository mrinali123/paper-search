import threading
import time
import unittest

from fastapi.testclient import TestClient

from paper_search.api import create_app
from paper_search.data import Document
from paper_search.llm import LlmReply

CORPUS = {"d1": Document("d1", "Aspirin", "Aspirin lowers PGE2 in cells.")}


class CountingEngine:
    """Records how many searches were running at the same moment."""

    def __init__(self):
        self.running = 0
        self.most = 0
        self.total = 0
        self.guard = threading.Lock()

    def search(self, query, top_k):
        with self.guard:
            self.running += 1
            self.most = max(self.most, self.running)
            self.total += 1
        time.sleep(0.03)
        with self.guard:
            self.running -= 1
        return [("d1", 0.9)]


class SlowLlm:
    def __init__(self, barrier=None):
        self.barrier = barrier

    def generate(self, prompt):
        if self.barrier is not None:
            self.barrier.wait(timeout=5)     # raises if the other callers never arrive
        return LlmReply("Aspirin lowers PGE2 in cells [1].", False)


def hammer(app, path, body, count):
    codes = []

    def one():
        codes.append(TestClient(app, raise_server_exceptions=False).post(path, json=body).status_code)

    threads = [threading.Thread(target=one) for _ in range(count)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=20)
    return codes


class LockTests(unittest.TestCase):
    def test_searches_never_overlap(self):
        engine = CountingEngine()
        app = create_app(engine, CORPUS, SlowLlm())
        codes = hammer(app, "/search", {"query": "aspirin"}, 8) + hammer(app, "/ask", {"question": "aspirin?"}, 8)
        self.assertEqual(codes, [200] * 16)
        self.assertEqual((engine.total, engine.most), (16, 1))

    def test_a_failing_search_does_not_leave_the_lock_held(self):
        class Flaky:
            calls = 0

            def search(self, query, top_k):
                Flaky.calls += 1
                if Flaky.calls == 1:
                    raise RuntimeError("boom")
                return [("d1", 0.9)]

        client = TestClient(create_app(Flaky(), CORPUS, SlowLlm()), raise_server_exceptions=False)
        with self.assertLogs("paper_search.api", level="ERROR"):
            self.assertEqual(client.post("/search", json={"query": "q"}).status_code, 500)
        self.assertEqual(client.post("/search", json={"query": "q"}).status_code, 200)

    def test_the_llm_calls_are_not_locked_so_slow_answers_do_not_queue(self):
        barrier = threading.Barrier(3)
        app = create_app(CountingEngine(), CORPUS, SlowLlm(barrier))
        codes = hammer(app, "/ask", {"question": "aspirin?"}, 3)
        self.assertEqual(codes, [200, 200, 200])

    def test_the_arguments_reach_the_real_engine(self):
        seen = []

        class Engine:
            def search(self, query, top_k):
                seen.append((query, top_k))
                return []

        TestClient(create_app(Engine(), CORPUS, SlowLlm())).post("/search", json={"query": "zebra", "top_k": 7})
        self.assertEqual(seen, [("zebra", 7)])


if __name__ == "__main__":
    unittest.main()