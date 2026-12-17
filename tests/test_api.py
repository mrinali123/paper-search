import logging
import unittest
from unittest import mock

from fastapi.testclient import TestClient

from paper_search import api as module
from paper_search.api import MAX_RESULTS, SNIPPET_CHARS, create_app
from paper_search.data import Document
from paper_search.llm import LlmError, LlmReply
from paper_search.rag_prompt import MAX_PASSAGES, MAX_QUESTION_CHARS, NO_ANSWER

CORPUS = {
    "d1": Document("d1", "Aspirin", "Aspirin lowers PGE2 in cells."),
    "d2": Document("d2", "Statins", "Statins reduce cholesterol in blood."),
    "d3": Document("d3", "Long", "word  " * 200),
}
RESULTS = [("d1", 0.9), ("d2", 0.5), ("d3", 0.1)]


class FakeEngine:
    def __init__(self, results=RESULTS, error=None):
        self.results, self.error, self.calls = results, error, []

    def search(self, query, top_k):
        self.calls.append((query, top_k))
        if self.error:
            raise self.error
        return self.results[:top_k]


class FakeLlm:
    def __init__(self, text="Aspirin lowers PGE2 in cells [1].", truncated=False, error=None):
        self.text, self.truncated, self.error, self.prompts = text, truncated, error, []

    def generate(self, prompt):
        self.prompts.append(prompt)
        if self.error:
            raise self.error
        return LlmReply(self.text, self.truncated)


def make(engine=None, llm=None, **kw):
    engine, llm = engine or FakeEngine(), llm or FakeLlm()
    client = TestClient(create_app(engine, CORPUS, llm, **kw), raise_server_exceptions=False)
    return client, engine, llm


class HealthTests(unittest.TestCase):
    def test_health(self):
        client, _, _ = make()
        response = client.get("/health")
        self.assertEqual((response.status_code, response.json()), (200, {"status": "ok", "documents": 3}))

    def test_unknown_paths_and_wrong_methods(self):
        client, _, _ = make()
        self.assertEqual(client.get("/nothing").status_code, 404)
        self.assertEqual(client.get("/search").status_code, 405)
        self.assertEqual(client.post("/health").status_code, 405)
        self.assertEqual(client.delete("/ask").status_code, 405)


class SearchTests(unittest.TestCase):
    def test_a_search(self):
        client, engine, _ = make()
        response = client.post("/search", json={"query": "  aspirin\n effects ", "top_k": 2})
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(engine.calls, [("aspirin effects", 2)])
        self.assertEqual(body["query"], "aspirin effects")
        self.assertEqual(body["results"], [
            {"rank": 1, "doc_id": "d1", "title": "Aspirin", "snippet": "Aspirin lowers PGE2 in cells.", "score": 0.9},
            {"rank": 2, "doc_id": "d2", "title": "Statins", "snippet": "Statins reduce cholesterol in blood.", "score": 0.5}])

    def test_top_k_defaults_to_five_and_accepts_the_limits(self):
        client, engine, _ = make()
        self.assertEqual(client.post("/search", json={"query": "q"}).status_code, 200)
        self.assertEqual(client.post("/search", json={"query": "q", "top_k": 1}).status_code, 200)
        self.assertEqual(client.post("/search", json={"query": "q", "top_k": MAX_RESULTS}).status_code, 200)
        self.assertEqual([k for _, k in engine.calls], [5, 1, MAX_RESULTS])

    def test_long_snippets_are_cut_and_flattened(self):
        client, _, _ = make()
        snippet = client.post("/search", json={"query": "q", "top_k": 3}).json()["results"][2]["snippet"]
        self.assertLessEqual(len(snippet), SNIPPET_CHARS + len(" ..."))
        self.assertGreater(len(snippet), SNIPPET_CHARS - 10)
        self.assertTrue(snippet.endswith("word ..."))          # the cut never leaves a space before the dots
        self.assertNotIn("  ", snippet)

    def test_an_engine_that_returns_too_many_is_cut_to_top_k(self):
        engine = FakeEngine()
        engine.search = lambda query, top_k: RESULTS
        client = TestClient(create_app(engine, CORPUS, FakeLlm()), raise_server_exceptions=False)
        self.assertEqual(len(client.post("/search", json={"query": "q", "top_k": 1}).json()["results"]), 1)

    def test_no_results_is_an_empty_list_not_an_error(self):
        client, _, _ = make(FakeEngine([]))
        response = client.post("/search", json={"query": "zebra"})
        self.assertEqual((response.status_code, response.json()["results"]), (200, []))

    def test_the_whole_text_of_a_paper_is_never_returned(self):
        client, _, _ = make()
        self.assertNotIn("word  word", client.post("/search", json={"query": "q", "top_k": 3}).text)


class SnippetTests(unittest.TestCase):
    def test_the_boundary(self):
        self.assertEqual(module._snippet("a" * SNIPPET_CHARS), "a" * SNIPPET_CHARS)
        self.assertEqual(module._snippet("a" * (SNIPPET_CHARS + 1)), "a" * SNIPPET_CHARS + " ...")
        self.assertEqual(module._snippet("  a \n b  "), "a b")


class InvalidSearchTests(unittest.TestCase):
    def test_a_text_that_is_too_long_is_refused_before_it_is_processed(self):
        client, _, _ = make()
        with mock.patch.object(module, "clean_question", side_effect=RuntimeError("must not run")):
            for path, field in (("/search", "query"), ("/ask", "question")):
                response = client.post(path, json={field: "x" * (MAX_QUESTION_CHARS + 1)})
                self.assertEqual(response.status_code, 422, path)

    def test_bad_bodies_are_422_and_never_reach_the_engine(self):
        client, engine, _ = make()
        bad = [{}, {"query": ""}, {"query": "   \n "}, {"query": 5}, {"query": None}, {"query": ["a"]},
               {"query": "x" * (MAX_QUESTION_CHARS + 1)}, {"query": "q", "top_k": 0}, {"query": "q", "top_k": MAX_RESULTS + 1},
               {"query": "q", "top_k": -1}, {"query": "q", "top_k": "3"}, {"query": "q", "top_k": 2.5},
               {"query": "q", "top_k": True}, {"query": "q", "top_k": None}, {"query": "q", "extra": 1}, [], "q", 5]
        for body in bad:
            response = client.post("/search", json=body)
            self.assertEqual(response.status_code, 422, body if len(str(body)) < 80 else "long body")
            self.assertEqual(response.json()["error"], "invalid request")
        self.assertEqual(engine.calls, [])

    def test_a_body_that_is_not_json_or_has_the_wrong_content_type(self):
        client, engine, _ = make()
        self.assertEqual(client.post("/search", content=b"{oops", headers={"content-type": "application/json"}).status_code, 422)
        self.assertEqual(client.post("/search", content=b"").status_code, 422)
        self.assertEqual(client.post("/search", content=b'{"query": "q"}', headers={"content-type": "text/plain"}).status_code, 422)
        self.assertEqual(client.post("/search", data={"query": "q"}).status_code, 422)
        self.assertEqual(engine.calls, [])

    def test_the_error_names_the_field_and_never_repeats_the_input(self):
        client, _, _ = make()
        secret = "SECRET-" + "x" * MAX_QUESTION_CHARS
        response = client.post("/search", json={"query": secret})
        self.assertEqual(response.status_code, 422)
        self.assertNotIn("SECRET", response.text)
        self.assertEqual(response.json()["details"][0]["field"], "query")
        response = client.post("/search", json={"query": "q", "top_k": "SECRET-NUMBER"})
        self.assertNotIn("SECRET", response.text)
        self.assertEqual(response.json()["details"][0]["field"], "top_k")
        response = client.post("/search", json={"query": "q", "SECRET-FIELD": 1})
        self.assertNotIn("SECRET", response.text.replace("SECRET-FIELD", ""))

    def test_errors_in_the_body_itself_say_body(self):
        client, _, _ = make()
        self.assertEqual(client.post("/search", json=[1]).json()["details"][0]["field"], "body")


class AskTests(unittest.TestCase):
    def test_a_good_answer(self):
        client, engine, llm = make()
        response = client.post("/ask", json={"question": " What does\naspirin do? ", "top_k": 2})
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(engine.calls, [("What does aspirin do?", 2)])
        self.assertEqual(len(llm.prompts), 1)
        self.assertEqual(body["question"], "What does aspirin do?")
        self.assertEqual(body["answer"], "Aspirin lowers PGE2 in cells [1].")
        self.assertEqual((body["refused"], body["truncated"], body["sent_to"]), (False, False, "Google Gemini"))
        self.assertEqual(body["sources"], [{"number": 1, "doc_id": "d1", "title": "Aspirin"},
                                           {"number": 2, "doc_id": "d2", "title": "Statins"}])
        self.assertEqual(body["citation_check"], {"checked": True, "ok": True, "threshold": 0.8, "problems": []})

    def test_the_response_has_exactly_these_fields(self):
        client, _, _ = make()
        body = client.post("/ask", json={"question": "q"}).json()
        self.assertEqual(set(body), {"question", "answer", "refused", "truncated", "sent_to", "sources", "citation_check"})
        self.assertEqual(set(body["sources"][0]), {"number", "doc_id", "title"})
        self.assertNotIn("Aspirin lowers PGE2 in cells.", str(body["sources"]))      # the paper text is not sent back

    def test_top_k_defaults_to_five_and_accepts_one_to_eight(self):
        client, engine, _ = make()
        for body in ({"question": "q"}, {"question": "q", "top_k": 1}, {"question": "q", "top_k": MAX_PASSAGES}):
            self.assertEqual(client.post("/ask", json=body).status_code, 200)
        self.assertEqual([k for _, k in engine.calls], [5, 1, 8])

    def test_flagged_sentences_are_reported(self):
        llm = FakeLlm("Aspirin lowers PGE2 in cells [1]. Zebras gallop wildly [1]. Statins reduce cholesterol. Fake claim here [9].")
        client, _, _ = make(llm=llm)
        check = client.post("/ask", json={"question": "q"}).json()["citation_check"]
        self.assertEqual((check["checked"], check["ok"]), (True, False))
        self.assertEqual([(p["code"], p["sentence"]) for p in check["problems"]], [
            ("weak_support", "Zebras gallop wildly [1]."), ("uncited", "Statins reduce cholesterol."),
            ("invalid_citation", "Fake claim here [9].")])
        self.assertEqual(check["problems"][0]["support"], 0.0)
        self.assertIsNone(check["problems"][1]["support"])

    def test_a_sentence_with_two_problems_is_listed_twice(self):
        client, _, _ = make(llm=FakeLlm("Zebras gallop wildly [9][1]."))
        problems = client.post("/ask", json={"question": "q"}).json()["citation_check"]["problems"]
        self.assertEqual([p["code"] for p in problems], ["invalid_citation", "weak_support"])
        self.assertEqual({p["sentence"] for p in problems}, {"Zebras gallop wildly [9][1]."})

    def test_a_refusal(self):
        client, _, _ = make(llm=FakeLlm(NO_ANSWER))
        body = client.post("/ask", json={"question": "q"}).json()
        self.assertEqual((body["refused"], body["sent_to"]), (True, "Google Gemini"))
        self.assertEqual(body["citation_check"], {"checked": False, "ok": True, "threshold": 0.8, "problems": []})

    def test_a_cut_off_answer_is_marked(self):
        client, _, _ = make(llm=FakeLlm(truncated=True))
        self.assertTrue(client.post("/ask", json={"question": "q"}).json()["truncated"])

    def test_nothing_found_calls_no_llm_and_sends_nothing(self):
        llm = FakeLlm()
        client, _, _ = make(FakeEngine([]), llm)
        body = client.post("/ask", json={"question": "zebra"}).json()
        self.assertEqual(llm.prompts, [])
        self.assertEqual((body["answer"], body["refused"], body["sent_to"], body["sources"]), (NO_ANSWER, True, None, []))

    def test_an_llm_failure_is_502_with_a_fixed_sentence(self):
        client, _, _ = make(llm=FakeLlm(error=LlmError("LLM error 403: the key sk-SECRET was rejected")))
        with self.assertLogs("paper_search.api", level=logging.WARNING):
            response = client.post("/ask", json={"question": "q"})
        self.assertEqual(response.status_code, 502)
        self.assertEqual(response.json(), {"error": "The answer service failed. Try again later."})
        self.assertNotIn("SECRET", response.text)

    def test_any_other_failure_is_500_with_a_fixed_sentence_and_is_logged_without_details(self):
        client, _, _ = make(FakeEngine(error=RuntimeError("database password is hunter2")))
        with self.assertLogs("paper_search.api", level=logging.ERROR) as logs:
            response = client.post("/ask", json={"question": "my private question"})
        self.assertEqual((response.status_code, response.json()), (500, {"error": "Something went wrong on the server."}))
        text = response.text + "".join(logs.output)
        self.assertNotIn("hunter2", text)
        self.assertNotIn("private", text)
        self.assertIn("RuntimeError", "".join(logs.output))

    def test_an_llm_failure_is_logged_without_the_question_or_the_message(self):
        client, _, _ = make(llm=FakeLlm(error=LlmError("secret detail")))
        with self.assertLogs("paper_search.api", level=logging.WARNING) as logs:
            client.post("/ask", json={"question": "my private question"})
        self.assertNotIn("private", "".join(logs.output))
        self.assertNotIn("secret detail", "".join(logs.output))

    def test_a_search_failure_is_also_500(self):
        client, _, _ = make(FakeEngine(error=RuntimeError("x")))
        with self.assertLogs("paper_search.api", level=logging.ERROR):
            self.assertEqual(client.post("/search", json={"query": "q"}).status_code, 500)


class InvalidAskTests(unittest.TestCase):
    def test_bad_bodies_are_422_and_never_reach_the_engine_or_the_llm(self):
        client, engine, llm = make()
        bad = [{}, {"question": ""}, {"question": " \n\t "}, {"question": 5}, {"question": None},
               {"question": "x" * (MAX_QUESTION_CHARS + 1)}, {"question": "q", "top_k": 0}, {"question": "q", "top_k": MAX_PASSAGES + 1},
               {"question": "q", "top_k": "2"}, {"question": "q", "top_k": 1.5}, {"question": "q", "top_k": False},
               {"question": "q", "extra": "x"}, {"query": "q"}, []]
        for body in bad:
            response = client.post("/ask", json=body)
            self.assertEqual(response.status_code, 422, body if len(str(body)) < 80 else "long body")
        self.assertEqual((engine.calls, llm.prompts), ([], []))

    def test_the_question_error_does_not_echo_the_question(self):
        client, _, _ = make()
        response = client.post("/ask", json={"question": "SECRET " * 200})
        self.assertEqual(response.status_code, 422)
        self.assertNotIn("SECRET", response.text)

    def test_a_question_that_is_too_long_only_after_cleaning_is_not_possible(self):
        client, _, _ = make()
        self.assertEqual(client.post("/ask", json={"question": "a " * 500}).status_code, 200)       # 1000 characters


class SecurityTests(unittest.TestCase):
    def test_no_cors_headers_even_when_another_site_asks(self):
        client, _, _ = make()
        headers = {"Origin": "https://evil.example"}
        for response in (client.get("/health", headers=headers), client.post("/search", json={"query": "q"}, headers=headers),
                         client.options("/search", headers={**headers, "Access-Control-Request-Method": "POST"})):
            self.assertNotIn("access-control-allow-origin", response.headers)

    def test_the_docs_are_off_by_default(self):
        client, _, _ = make()
        for path in ("/docs", "/redoc", "/openapi.json"):
            self.assertEqual(client.get(path).status_code, 404, path)

    def test_the_docs_can_be_turned_on(self):
        client, _, _ = make(enable_docs=True)
        self.assertEqual(client.get("/docs").status_code, 200)
        self.assertEqual(client.get("/openapi.json").status_code, 200)
        self.assertEqual(client.get("/redoc").status_code, 404)

    def test_the_fixed_limits(self):
        self.assertEqual((module.MAX_RESULTS, module.DEFAULT_RESULTS, module.SNIPPET_CHARS), (20, 5, 300))
        self.assertEqual(MAX_PASSAGES, 8)


if __name__ == "__main__":
    unittest.main()