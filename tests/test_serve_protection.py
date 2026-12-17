import argparse
import contextlib
import io
import unittest

from fastapi.testclient import TestClient

from paper_search import serve
from paper_search.limits import Rule
from tests.test_serve_uploads import Runner, start


class DefaultsTests(unittest.TestCase):
    def test_limits_and_the_cache_are_on_by_default_and_the_server_says_so(self):
        code, runner, out, err, _, _ = start()
        app = runner.calls[0][0]
        self.assertEqual(code, 0)
        self.assertIsNotNone(app.state.limiter)
        self.assertIsNotNone(app.state.cache)
        self.assertIn("Rate limits are ON (whole site: 10 written answers a minute, 500 a day).", out)
        self.assertIn("Answer cache is ON", out)
        self.assertEqual(err, "")

    def test_the_started_app_really_limits_and_caches(self):
        _, runner, _, _, _, _ = start(["--uploads"])
        client = TestClient(runner.calls[0][0])
        self.assertEqual([client.post("/session").status_code for _ in range(4)], [201, 201, 201, 429])
        first = client.post("/ask", json={"question": "aspirin?"})
        second = client.post("/ask", json={"question": "aspirin?"})
        self.assertEqual((first.headers["x-cache"], second.headers["x-cache"]), ("miss", "hit"))

    def test_the_page_files_do_not_use_up_the_visitors_whole_allowance(self):
        _, runner, _, _, _, _ = start()
        client = TestClient(runner.calls[0][0])
        for path in ("/", "/app.css", "/app.js", "/health"):
            self.assertEqual(client.get(path).status_code, 200, path)
        self.assertEqual(client.post("/search", json={"query": "aspirin"}).status_code, 200)


class ProxyHeaderTests(unittest.TestCase):
    def test_uvicorn_is_told_not_to_believe_forwarded_headers_itself(self):
        _, runner, _, _, _, _ = start()
        self.assertIs(runner.calls[0][1]["proxy_headers"], False)


class SwitchesTests(unittest.TestCase):
    def test_no_rate_limit_turns_them_off(self):
        _, runner, out, _, _, _ = start(["--no-rate-limit"])
        app = runner.calls[0][0]
        self.assertIsNone(getattr(app.state, "limiter", None))
        self.assertIn("Rate limits are OFF", out)
        client = TestClient(app)
        self.assertEqual({client.get("/health").status_code for _ in range(200)}, {200})

    def test_no_cache_turns_it_off(self):
        _, runner, out, _, _, _ = start(["--no-cache"])
        self.assertIsNone(getattr(runner.calls[0][0].state, "cache", None))
        self.assertNotIn("Answer cache", out)

    def test_no_rate_limit_is_refused_for_a_public_server_before_anything_loads(self):
        code, runner, _, err, _, _ = start(["--host", "0.0.0.0", "--allow-public", "--no-rate-limit"])
        self.assertEqual(code, 1)
        self.assertEqual(runner.calls, [])
        self.assertIn("--no-rate-limit", err)

    def test_a_public_server_with_its_limits_is_allowed(self):
        code, _, out, _, _, _ = start(["--host", "0.0.0.0", "--allow-public", "--trusted-proxy-hops", "1"])
        self.assertEqual(code, 0)
        self.assertIn("Rate limits are ON", out)


class NumbersTests(unittest.TestCase):
    def namespace(self, **changes):
        values = dict(no_rate_limit=False, llm_per_minute=10, llm_per_day=500, trusted_proxy_hops=0)
        values.update(changes)
        return argparse.Namespace(**values)

    def test_the_options_become_the_sites_allowance(self):
        limits = serve.build_limits(self.namespace(llm_per_minute=8, llm_per_day=300, trusted_proxy_hops=2))
        self.assertEqual(limits.llm_minute, Rule.per_minute(8))
        self.assertEqual(limits.llm_day, Rule.per_day(300))
        self.assertEqual(limits.trusted_proxy_hops, 2)

    def test_switched_off_means_no_limits_at_all(self):
        self.assertIsNone(serve.build_limits(self.namespace(no_rate_limit=True)))

    def test_the_numbers_are_printed(self):
        _, _, out, _, _, _ = start(["--llm-per-minute", "8", "--llm-per-day", "300"])
        self.assertIn("8 written answers a minute, 300 a day", out)

    def test_the_whole_sites_day_allowance_works_through_the_started_app(self):
        _, runner, _, _, _, _ = start(["--llm-per-day", "2", "--no-cache"])
        client = TestClient(runner.calls[0][0])
        codes = [client.post("/ask", json={"question": f"q{n}?"}).status_code for n in range(3)]
        self.assertEqual(codes, [200, 200, 503])

    def test_bad_numbers_are_refused_by_the_parser(self):
        for argv in (["--llm-per-day", "0"], ["--llm-per-day", "-5"], ["--llm-per-day", "x"], ["--llm-per-day", "2.5"],
                     ["--llm-per-minute", "0"], ["--trusted-proxy-hops", "6"], ["--trusted-proxy-hops", "-1"],
                     ["--trusted-proxy-hops", "one"]):
            err = io.StringIO()
            with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as caught:
                serve.main(argv, run=Runner())
            self.assertEqual(caught.exception.code, 2, argv)

    def test_the_hop_limits_are_allowed(self):
        for hops in ("0", "5"):
            self.assertEqual(start(["--trusted-proxy-hops", hops])[0], 0)


if __name__ == "__main__":
    unittest.main()