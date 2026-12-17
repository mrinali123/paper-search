import contextlib
import io
import unittest
from unittest import mock

from fastapi.testclient import TestClient

from paper_search import serve
from paper_search.data import DatasetError, Document
from paper_search.embedder import ModelNotFoundError
from paper_search.llm import LlmError, LlmReply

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
    """Stands in for uvicorn.run: remembers what it was asked to start."""

    def __init__(self):
        self.calls = []

    def __call__(self, app, **kwargs):
        self.calls.append((app, kwargs))


def start(argv=(), llm=None, engine=None, split=None, make_client=None):
    """Run serve.main with every slow or outside part replaced. Returns (code, runner, out, err, mocks)."""
    runner, out, err = Runner(), io.StringIO(), io.StringIO()
    with mock.patch.object(serve, "load_split", return_value=split or FakeSplit()) as load_split, \
         mock.patch.object(serve, "build_engine", return_value=engine or FakeEngine()) as build_engine, \
         mock.patch.object(serve, "make_client", **({"side_effect": make_client} if make_client else {"return_value": FakeLlm()})) as make, \
         contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = serve.main(list(argv), llm=llm, run=runner)
    return code, runner, out.getvalue(), err.getvalue(), {"load_split": load_split, "build_engine": build_engine, "make_client": make}


class StartTests(unittest.TestCase):
    def test_the_defaults(self):
        code, runner, out, err, _ = start()
        self.assertEqual(code, 0)
        self.assertEqual(len(runner.calls), 1)
        _, kwargs = runner.calls[0]
        self.assertEqual(kwargs, {"host": "127.0.0.1", "port": 8000, "server_header": False, "proxy_headers": False})   # CHANGED in step 32
        self.assertIn("Ready. Listening on http://127.0.0.1:8000", out)
        self.assertNotIn("/docs", out)
        self.assertEqual(err, "")

    def test_the_app_it_starts_works_on_the_loaded_papers(self):
        _, runner, _, _, _ = start()
        client = TestClient(runner.calls[0][0], raise_server_exceptions=False)
        self.assertEqual(client.get("/health").json(), {"status": "ok", "documents": 1})
        self.assertEqual(client.post("/search", json={"query": "aspirin"}).json()["results"][0]["doc_id"], "d1")
        self.assertEqual(client.post("/ask", json={"question": "aspirin?"}).json()["answer"], "Aspirin lowers PGE2 in cells [1].")

    def test_a_custom_port_and_the_docs_flag(self):
        _, runner, out, _, _ = start(["--port", "9000", "--docs"])
        self.assertEqual(runner.calls[0][1]["port"], 9000)
        self.assertIn("http://127.0.0.1:9000/docs", out)
        self.assertEqual(TestClient(runner.calls[0][0]).get("/docs").status_code, 200)

    def test_the_docs_are_off_without_the_flag(self):
        _, runner, _, _, _ = start()
        self.assertEqual(TestClient(runner.calls[0][0]).get("/docs").status_code, 404)

    def test_everything_is_loaded_once_from_the_options(self):
        _, _, _, _, m = start(["--engine", "bm25", "--dir", "D", "--model-dir", "M", "--cache-dir", "C"])
        m["load_split"].assert_called_once_with("D", "test")
        m["build_engine"].assert_called_once_with("bm25", CORPUS, "M", "C")
        m["make_client"].assert_called_once_with()

    def test_the_default_engine_is_hybrid(self):
        _, _, _, _, m = start()
        self.assertEqual(m["build_engine"].call_args.args[0], "hybrid")

    def test_a_given_llm_is_used_and_no_key_is_looked_up(self):
        class Special(FakeLlm):
            def generate(self, prompt):
                return LlmReply("Special [1].", False)

        _, runner, _, _, m = start(llm=Special())
        m["make_client"].assert_not_called()
        client = TestClient(runner.calls[0][0])
        self.assertIn("Special", client.post("/ask", json={"question": "q"}).json()["answer"])


class HostTests(unittest.TestCase):
    def test_this_computer_only_hosts_need_no_flag(self):
        for host in ("127.0.0.1", "localhost", "::1"):
            code, runner, _, _, _ = start(["--host", host])
            self.assertEqual((code, runner.calls[0][1]["host"]), (0, host))

    def test_other_hosts_are_refused_before_anything_is_loaded(self):
        for host in ("0.0.0.0", "192.168.1.5", "::", "example.com", "127.0.0.2"):
            code, runner, _, err, m = start(["--host", host])
            self.assertEqual(code, 1, host)
            self.assertEqual(runner.calls, [])
            self.assertIn("--allow-public", err)
            m["load_split"].assert_not_called()
            m["make_client"].assert_not_called()

    def test_allow_public_lets_them_through(self):
        code, runner, _, _, _ = start(["--host", "0.0.0.0", "--allow-public"])
        self.assertEqual((code, runner.calls[0][1]["host"]), (0, "0.0.0.0"))


class BadOptionTests(unittest.TestCase):
    def test_bad_ports_are_refused_by_the_parser(self):
        for port in ("0", "65536", "-1", "abc", "80.5", ""):
            err = io.StringIO()
            with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as caught:
                serve.main(["--port", port], run=Runner())
            self.assertEqual(caught.exception.code, 2, port)
            self.assertIn("port", err.getvalue())

    def test_the_port_limits_are_allowed(self):
        for port in ("1", "65535"):
            self.assertEqual(start(["--port", port])[0], 0)

    def test_an_unknown_engine_or_option_is_refused(self):
        for argv in (["--engine", "magic"], ["--nothing"], ["--ports", "9000"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                serve.main(argv, run=Runner())


class FailureTests(unittest.TestCase):
    def check(self, **kwargs):
        code, runner, out, err, m = start(**kwargs)
        self.assertEqual(code, 1)
        self.assertEqual(runner.calls, [])
        self.assertNotIn("Ready", out)
        self.assertTrue(err.startswith("ERROR: "))
        return err, m

    def test_a_missing_key_stops_before_the_slow_loading(self):
        err, m = self.check(make_client=LlmError("GEMINI_API_KEY is not set"))
        self.assertIn("GEMINI_API_KEY", err)
        m["load_split"].assert_not_called()
        m["build_engine"].assert_not_called()

    def test_a_missing_dataset_is_a_clean_error(self):
        with mock.patch.object(serve, "load_split", side_effect=DatasetError("no dataset here")):
            runner, err = Runner(), io.StringIO()
            with mock.patch.object(serve, "make_client", return_value=FakeLlm()), contextlib.redirect_stderr(err):
                self.assertEqual(serve.main([], run=runner), 1)
        self.assertEqual(runner.calls, [])
        self.assertIn("ERROR: no dataset here", err.getvalue())

    def test_a_missing_model_is_a_clean_error(self):
        runner, err = Runner(), io.StringIO()
        with mock.patch.object(serve, "load_split", return_value=FakeSplit()), \
             mock.patch.object(serve, "build_engine", side_effect=ModelNotFoundError("model files missing")), \
             mock.patch.object(serve, "make_client", return_value=FakeLlm()), contextlib.redirect_stderr(err):
            self.assertEqual(serve.main([], run=runner), 1)
        self.assertEqual(runner.calls, [])
        self.assertIn("ERROR: model files missing", err.getvalue())

    def test_a_value_error_is_a_clean_error(self):
        runner, err = Runner(), io.StringIO()
        with mock.patch.object(serve, "load_split", side_effect=ValueError("bad value")), \
             mock.patch.object(serve, "make_client", return_value=FakeLlm()), contextlib.redirect_stderr(err):
            self.assertEqual(serve.main([], run=runner), 1)
        self.assertIn("ERROR: bad value", err.getvalue())


class DefaultRunnerTests(unittest.TestCase):
    def test_without_a_runner_it_uses_uvicorn(self):
        with mock.patch("uvicorn.run") as uvicorn_run, \
             mock.patch.object(serve, "load_split", return_value=FakeSplit()), \
             mock.patch.object(serve, "build_engine", return_value=FakeEngine()), \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(serve.main([], llm=FakeLlm()), 0)
        uvicorn_run.assert_called_once()
        self.assertEqual(uvicorn_run.call_args.kwargs, {"host": "127.0.0.1", "port": 8000, "server_header": False, "proxy_headers": False})   # CHANGED in step 32

    def test_the_defaults_are_the_agreed_ones(self):
        self.assertEqual((serve.DEFAULT_HOST, serve.DEFAULT_PORT), ("127.0.0.1", 8000))
        self.assertEqual(serve.LOCAL_HOSTS, ("127.0.0.1", "localhost", "::1"))


if __name__ == "__main__":
    unittest.main()