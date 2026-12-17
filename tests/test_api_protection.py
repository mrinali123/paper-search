import unittest

from fastapi.testclient import TestClient

from paper_search.answer_cache import AnswerCache
from paper_search.api import UploadSupport, create_app
from paper_search.data import Document
from paper_search.limits import Limits, RateLimiter, Rule
from paper_search.llm import LlmError, LlmReply
from paper_search.sessions import SessionStore
from tests.fake_embedder import FakeEmbedder

CORPUS = {"d1": Document("d1", "Aspirin", "Aspirin lowers PGE2 in cells.")}
ROOMY = Rule(1000, 1.0)          # a rule that never gets in the way


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class Engine:
    def __init__(self, hits=(("d1", 0.9),)):
        self.hits = list(hits)

    def search(self, query, top_k):
        return self.hits


class Llm:
    """Counts the calls it gets; `reply` is what it answers, or an Exception to raise."""

    def __init__(self, reply=None):
        self.calls = 0
        self.reply = reply or LlmReply("Aspirin lowers PGE2 in cells [1].", False)

    def generate(self, prompt):
        self.calls += 1
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def limits(**changes):
    values = {"general": ROOMY, "search": ROOMY, "ask": ROOMY, "new_session": ROOMY, "index": ROOMY,
              "llm_minute": ROOMY, "llm_day": ROOMY}
    values.update(changes)
    return Limits(**values)


def make(llm=None, engine=None, uploads=False, cache=True, clock=None, **rules):
    llm = llm or Llm()
    support = UploadSupport(SessionStore(), FakeEmbedder()) if uploads else None
    cache = AnswerCache() if cache is True else cache
    app = create_app(engine or Engine(), CORPUS, llm, uploads=support, limits=limits(**rules),
                     limiter=RateLimiter(clock=clock or Clock()), cache=cache or None)
    return TestClient(app), llm


def session_with_a_file(client, text=b"Boil the pasta in salted water for ten minutes."):
    token = client.post("/session").json()["token"]
    headers = {"Authorization": f"Bearer {token}"}
    client.put("/session/files", params={"name": "a.txt"}, content=text, headers=headers)
    client.post("/session/index", headers=headers)
    return headers


class OffByDefaultTests(unittest.TestCase):
    def test_a_plain_app_has_no_limits_and_no_cache(self):
        llm = Llm()
        client = TestClient(create_app(Engine(), CORPUS, llm))
        codes = {client.post("/ask", json={"question": "aspirin?"}).status_code for _ in range(30)}
        self.assertEqual(codes, {200})
        self.assertEqual(llm.calls, 30)
        self.assertNotIn("x-cache", client.post("/ask", json={"question": "aspirin?"}).headers)

    def test_a_limiter_without_limits_is_a_mistake(self):
        with self.assertRaises(ValueError):
            create_app(Engine(), CORPUS, Llm(), limiter=RateLimiter())

    def test_limits_without_a_limiter_get_one(self):
        app = create_app(Engine(), CORPUS, Llm(), limits=limits(general=Rule(1, 3600.0)))
        client = TestClient(app)
        self.assertEqual([client.get("/health").status_code for _ in range(2)], [200, 429])


class GeneralLimitTests(unittest.TestCase):
    def test_every_route_counts_and_a_refusal_says_when_to_come_back(self):
        client, _ = make(general=Rule(3, 60.0))
        self.assertEqual([client.get("/health").status_code for _ in range(3)], [200, 200, 200])
        response = client.get("/health")
        self.assertEqual(response.status_code, 429)
        self.assertEqual(response.headers["retry-after"], "60")
        self.assertEqual(response.headers["cache-control"], "no-store")

    def test_search_has_its_own_limit(self):
        client, _ = make(search=Rule(2, 60.0))
        codes = [client.post("/search", json={"query": "aspirin"}).status_code for _ in range(3)]
        self.assertEqual(codes, [200, 200, 429])
        self.assertEqual(client.get("/health").status_code, 200)

    def test_a_refused_request_is_refused_before_its_body_is_looked_at(self):
        client, _ = make(general=Rule(1, 3600.0))
        client.get("/health")
        response = client.post("/ask", content=b"not json at all", headers={"Content-Type": "application/json"})
        self.assertEqual(response.status_code, 429)

    def test_the_limit_comes_back_with_time(self):
        clock = Clock()
        client, _ = make(clock=clock, general=Rule(1, 10.0))
        client.get("/health")
        self.assertEqual(client.get("/health").status_code, 429)
        clock.now += 10
        self.assertEqual(client.get("/health").status_code, 200)

    def test_visitors_behind_a_proxy_are_counted_apart(self):
        app = create_app(Engine(), CORPUS, Llm(), limits=limits(general=Rule(1, 3600.0), trusted_proxy_hops=1))
        client = TestClient(app)
        self.assertEqual(client.get("/health", headers={"X-Forwarded-For": "198.51.100.1"}).status_code, 200)
        self.assertEqual(client.get("/health", headers={"X-Forwarded-For": "198.51.100.1"}).status_code, 429)
        self.assertEqual(client.get("/health", headers={"X-Forwarded-For": "198.51.100.2"}).status_code, 200)


class AskLimitTests(unittest.TestCase):
    def test_a_visitor_asking_too_fast_is_stopped_before_gemini_is_called(self):
        client, llm = make(cache=False, ask=Rule(2, 60.0))
        codes = [client.post("/ask", json={"question": f"q{n}?"}).status_code for n in range(4)]
        self.assertEqual(codes, [200, 200, 429, 429])
        self.assertEqual(llm.calls, 2)
        refused = client.post("/ask", json={"question": "q9?"})
        self.assertIn("You are asking too quickly. Try again in", refused.json()["error"])
        self.assertEqual(refused.headers["retry-after"], "60")

    def test_when_the_whole_site_is_out_of_allowance_it_is_503(self):
        client, llm = make(cache=False, llm_day=Rule(2, 3600.0))
        codes = [client.post("/ask", json={"question": f"q{n}?"}).status_code for n in range(3)]
        self.assertEqual(codes, [200, 200, 503])
        self.assertEqual(llm.calls, 2)
        self.assertIn("Searching still works", client.post("/ask", json={"question": "q?"}).json()["error"])

    def test_searching_still_works_when_the_answers_are_used_up(self):
        client, _ = make(cache=False, llm_day=Rule(1, 3600.0))
        client.post("/ask", json={"question": "a?"})
        self.assertEqual(client.post("/ask", json={"question": "b?"}).status_code, 503)
        self.assertEqual(client.post("/search", json={"query": "aspirin"}).status_code, 200)

    def test_a_bad_question_uses_up_nothing(self):
        client, llm = make(cache=False, ask=Rule(1, 3600.0))
        self.assertEqual(client.post("/ask", json={"question": ""}).status_code, 422)
        self.assertEqual(client.post("/ask", json={"question": "fine?"}).status_code, 200)

    def test_a_failed_gemini_call_is_still_a_502_not_a_limit_message(self):
        client, _ = make(llm=Llm(LlmError("down")), cache=False)
        self.assertEqual(client.post("/ask", json={"question": "q?"}).status_code, 502)


class CacheTests(unittest.TestCase):
    def test_the_second_visitor_gets_the_saved_answer_without_a_gemini_call(self):
        client, llm = make()
        first = client.post("/ask", json={"question": "Does aspirin work?"})
        second = client.post("/ask", json={"question": "does  ASPIRIN work?"})
        self.assertEqual((first.headers["x-cache"], second.headers["x-cache"]), ("miss", "hit"))
        self.assertEqual(llm.calls, 1)
        self.assertEqual(second.json()["answer"], first.json()["answer"])
        self.assertEqual(second.json()["question"], "does ASPIRIN work?")        # the asker's own words

    def test_the_saved_answer_is_the_whole_answer_with_sources_and_the_check(self):
        client, _ = make()
        first = client.post("/ask", json={"question": "q?"}).json()
        second = client.post("/ask", json={"question": "q?"}).json()
        self.assertEqual(first, second)
        self.assertEqual(second["sources"][0]["doc_id"], "d1")
        self.assertEqual(second["sent_to"], "Google Gemini")
        self.assertTrue(second["citation_check"]["ok"])

    def test_a_different_number_of_passages_is_a_different_question(self):
        client, llm = make()
        client.post("/ask", json={"question": "q?", "top_k": 3})
        client.post("/ask", json={"question": "q?", "top_k": 4})
        self.assertEqual(llm.calls, 2)

    def test_a_saved_answer_uses_none_of_the_allowance(self):
        client, llm = make(ask=Rule(1, 3600.0), llm_day=Rule(1, 3600.0))
        codes = [client.post("/ask", json={"question": "same?"}).status_code for _ in range(6)]
        self.assertEqual(codes, [200] * 6)
        self.assertEqual(llm.calls, 1)

    def test_only_complete_answers_from_gemini_are_saved(self):
        cases = {
            "nothing matched": dict(engine=Engine(hits=())),
            "cut off": dict(llm=Llm(LlmReply("Aspirin lowers PGE2 [1].", True))),
            "gemini failed": dict(llm=Llm(LlmError("down"))),
        }
        for name, options in cases.items():
            client, llm = make(**options)
            client.post("/ask", json={"question": "q?"})
            again = client.post("/ask", json={"question": "q?"})
            self.assertNotEqual(again.headers.get("x-cache"), "hit", name)
            self.assertEqual(client.app.state.cache.stats()["entries"], 0, name)

    def test_a_refused_request_is_not_saved_either(self):
        client, _ = make(ask=Rule(1, 3600.0))
        client.post("/ask", json={"question": "a?"})
        client.post("/ask", json={"question": "b?"})                    # 429
        self.assertEqual(client.app.state.cache.stats()["entries"], 1)

    def test_one_visitor_cannot_change_what_another_gets(self):
        client, _ = make()
        client.post("/ask", json={"question": "q?"})
        mine = client.post("/ask", json={"question": "q?"}).json()
        mine["answer"] = "tampered"
        self.assertNotEqual(client.post("/ask", json={"question": "q?"}).json()["answer"], "tampered")


class PrivateAnswerTests(unittest.TestCase):
    def test_answers_about_a_visitors_own_files_are_never_saved(self):
        client, llm = make(uploads=True)
        headers = session_with_a_file(client)
        for _ in range(3):
            response = client.post("/session/ask", json={"question": "pasta?"}, headers=headers)
            self.assertEqual(response.status_code, 200)
            self.assertNotIn("x-cache", response.headers)
        self.assertEqual(llm.calls, 3)
        self.assertEqual(client.app.state.cache.stats(), {"entries": 0, "hits": 0, "misses": 0})

    def test_a_private_question_is_not_answered_from_the_public_cache_either(self):
        client, llm = make(uploads=True)
        client.post("/ask", json={"question": "pasta?"})                # saved in the public cache
        headers = session_with_a_file(client)
        client.post("/session/ask", json={"question": "pasta?"}, headers=headers)
        self.assertEqual(llm.calls, 2)

    def test_a_visitors_own_questions_are_limited_like_the_others(self):
        client, llm = make(uploads=True, ask=Rule(2, 60.0))
        headers = session_with_a_file(client)
        codes = [client.post("/session/ask", json={"question": "pasta?"}, headers=headers).status_code for _ in range(3)]
        self.assertEqual(codes, [200, 200, 429])
        self.assertEqual(llm.calls, 2)

    def test_a_wrong_token_is_a_401_and_uses_up_none_of_the_allowance(self):
        client, llm = make(uploads=True, ask=Rule(1, 3600.0))
        headers = session_with_a_file(client)
        for _ in range(5):
            wrong = client.post("/session/ask", json={"question": "pasta?"}, headers={"Authorization": "Bearer wrong"})
            self.assertEqual(wrong.status_code, 401)
        self.assertEqual(client.post("/session/ask", json={"question": "pasta?"}, headers=headers).status_code, 200)

    def test_starting_too_many_sessions_is_stopped_before_the_slots_run_out(self):
        client, _ = make(uploads=True, new_session=Rule(3, 3600.0))
        codes = [client.post("/session").status_code for _ in range(5)]
        self.assertEqual(codes, [201, 201, 201, 429, 429])

    def test_indexing_over_and_over_is_limited(self):
        client, _ = make(uploads=True, index=Rule(1, 3600.0))
        headers = session_with_a_file(client)
        self.assertEqual(client.post("/session/index", headers=headers).status_code, 429)


if __name__ == "__main__":
    unittest.main()