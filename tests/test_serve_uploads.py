import contextlib
import io
import unittest
from unittest import mock

from fastapi.testclient import TestClient

from paper_search import serve
from paper_search.data import Document
from paper_search.llm import LlmReply
from tests.fake_embedder import FakeEmbedder

CORPUS = {"d1": Document("d1", "Aspirin", "Aspirin lowers PGE2 in cells.")}


class FakeSplit:
    corpus = CORPUS


class FakeEngine:
    def search(self, query, top_k):
        return [("d1", 0.9)]


class FakeLlm:
    def generate(self, prompt):
        return LlmReply("Aspirin lowers PGE2 in cells [1].", False)


class Runner:
    def __init__(self):
        self.calls = []

    def __call__(self, app, **kwargs):
        self.calls.append((app, kwargs))


def start(argv=(), runner=None, reaper=None, embedder=None):
    runner, out, err = runner or Runner(), io.StringIO(), io.StringIO()
    embedder = embedder or FakeEmbedder()
    with mock.patch.object(serve, "load_split", return_value=FakeSplit()), \
         mock.patch.object(serve, "build_engine", return_value=FakeEngine()), \
         mock.patch.object(serve, "make_client", return_value=FakeLlm()), \
         mock.patch.object(serve.Embedder, "from_directory", return_value=embedder) as load, \
         mock.patch.object(serve, "start_reaper", reaper or mock.Mock(return_value=(mock.Mock(), mock.Mock()))) as start_reaper, \
         contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = serve.main(list(argv), run=runner)
    return code, runner, out.getvalue(), err.getvalue(), load, start_reaper


class UploadFlagTests(unittest.TestCase):
    def test_uploads_are_off_by_default(self):
        code, runner, out, _, load, reaper = start()
        self.assertEqual(code, 0)
        app = runner.calls[0][0]
        self.assertEqual(TestClient(app).post("/session").status_code, 404)
        self.assertEqual(TestClient(app).get("/health").json(), {"status": "ok", "documents": 1})
        load.assert_not_called()
        reaper.assert_not_called()
        self.assertNotIn("uploads", out.lower())

    def test_the_flag_turns_them_on(self):
        code, runner, out, _, load, reaper = start(["--uploads"])
        self.assertEqual(code, 0)
        client = TestClient(runner.calls[0][0])
        self.assertEqual(client.get("/health").json(), {"status": "ok", "documents": 1, "uploads": True})
        self.assertEqual(client.post("/session").status_code, 201)
        self.assertIn("Private uploads are ON", out)
        self.assertIn("Google Gemini", out)

    def test_the_model_is_loaded_for_uploads_without_a_query_prefix_from_the_given_folder(self):
        _, _, _, _, load, _ = start(["--uploads", "--model-dir", "somewhere"])
        load.assert_called_once_with("somewhere", query_prefix="")

    def test_the_reaper_runs_while_the_server_runs_and_is_stopped_after(self):
        events = []
        stop = mock.Mock(set=mock.Mock(side_effect=lambda: events.append("stopped")))
        reaper = mock.Mock(side_effect=lambda store: (events.append("started"), (mock.Mock(), stop))[1])

        class Recording(Runner):
            def __call__(self, app, **kwargs):
                events.append("serving")
                super().__call__(app, **kwargs)

        start(["--uploads"], runner=Recording(), reaper=reaper)
        self.assertEqual(events, ["started", "serving", "stopped"])

    def test_the_reaper_is_stopped_even_if_the_server_crashes(self):
        stop = mock.Mock()
        reaper = mock.Mock(return_value=(mock.Mock(), stop))

        class Crashing(Runner):
            def __call__(self, app, **kwargs):
                raise RuntimeError("boom")

        with self.assertRaises(RuntimeError):
            start(["--uploads"], runner=Crashing(), reaper=reaper)
        stop.set.assert_called_once()

    def test_the_reaper_gets_the_stores_own_session_store(self):
        _, runner, _, _, _, reaper = start(["--uploads"])
        self.assertIs(reaper.call_args.args[0], runner.calls[0][0].state.sessions)

    def test_the_server_allows_the_agreed_number_of_sessions(self):
        client = TestClient(start(["--uploads", "--no-rate-limit"])[1].calls[0][0])   # CHANGED in step 32
        codes = [client.post("/session").status_code for _ in range(11)]
        self.assertEqual(codes, [201] * 10 + [503])

    def test_each_start_has_its_own_empty_store(self):
        first = start(["--uploads"])[1].calls[0][0].state.sessions
        second = start(["--uploads"])[1].calls[0][0].state.sessions
        self.assertIsNot(first, second)
        self.assertEqual((first.count(), second.count()), (0, 0))

    def test_the_whole_thing_works_through_the_started_app(self):
        _, runner, _, _, _, _ = start(["--uploads"])
        client = TestClient(runner.calls[0][0])
        token = client.post("/session").json()["token"]
        headers = {"Authorization": f"Bearer {token}"}
        text = b"Boil the pasta in salted water for ten minutes."
        self.assertEqual(client.put("/session/files", params={"name": "a.txt"}, content=text, headers=headers).status_code, 200)
        self.assertEqual(client.post("/session/index", headers=headers).status_code, 200)
        self.assertEqual(client.post("/session/ask", json={"question": "pasta?"}, headers=headers).status_code, 200)


if __name__ == "__main__":
    unittest.main()