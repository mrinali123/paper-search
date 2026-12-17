"""Tests for paper_search/loadtest.py (step 33).

No real search server is needed: a tiny fake server is started inside the
test on a free port, so these tests are fast and touch nothing else.
"""

import contextlib
import io
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from paper_search import loadtest


def make_handler(status, seen):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            seen.append((self.path, json.loads(self.rfile.read(length))))
            body = b"{}"
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    return Handler


@contextlib.contextmanager
def fake_server(status=200):
    seen = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(status, seen))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1], seen
    finally:
        server.shutdown()
        server.server_close()


class PercentileTests(unittest.TestCase):
    def test_empty_list_gives_zero(self):
        self.assertEqual(loadtest.percentile([], 95), 0.0)

    def test_median_of_ten(self):
        self.assertEqual(loadtest.percentile(list(range(1, 11)), 50), 5)

    def test_p95_of_hundred(self):
        self.assertEqual(loadtest.percentile(list(range(1, 101)), 95), 95)

    def test_p99_of_hundred(self):
        self.assertEqual(loadtest.percentile(list(range(1, 101)), 99), 99)

    def test_single_value(self):
        self.assertEqual(loadtest.percentile([7], 99), 7)

    def test_p100_is_the_largest(self):
        self.assertEqual(loadtest.percentile([1, 2, 3], 100), 3)

    def test_rounds_up_not_down(self):
        # 3 values, p50 -> rank ceil(1.5) = 2 -> the middle one
        self.assertEqual(loadtest.percentile([1, 2, 3], 50), 2)


class SummarizeTests(unittest.TestCase):
    def test_counts_and_rate(self):
        results = [(200, 0.01)] * 8 + [(429, 0.001)] * 2
        s = loadtest.summarize(results, 2.0)
        self.assertEqual(s["requests"], 10)
        self.assertEqual(s["ok"], 8)
        self.assertEqual(s["failed"], 2)
        self.assertEqual(s["statuses"], {200: 8, 429: 2})
        self.assertAlmostEqual(s["per_second"], 4.0)

    def test_only_successful_replies_are_timed(self):
        results = [(200, 0.010), (200, 0.020), (500, 9.0), (0, 30.0)]
        s = loadtest.summarize(results, 1.0)
        self.assertAlmostEqual(s["max_ms"], 20.0)
        self.assertAlmostEqual(s["p50_ms"], 10.0)

    def test_connection_failures_count_as_failed(self):
        s = loadtest.summarize([(0, 0.1), (0, 0.1)], 1.0)
        self.assertEqual(s["failed"], 2)
        self.assertEqual(s["ok"], 0)
        self.assertEqual(s["p95_ms"], 0.0)

    def test_nothing_sent(self):
        s = loadtest.summarize([], 1.0)
        self.assertEqual(s["requests"], 0)
        self.assertEqual(s["per_second"], 0.0)

    def test_zero_seconds_does_not_divide_by_zero(self):
        self.assertEqual(loadtest.summarize([(200, 0.1)], 0)["per_second"], 0.0)


class ParseTargetTests(unittest.TestCase):
    def test_local_addresses_are_fine(self):
        self.assertEqual(
            loadtest.parse_target("http://127.0.0.1:8000", False),
            ("127.0.0.1", 8000))
        self.assertEqual(
            loadtest.parse_target("http://localhost:9", False), ("localhost", 9))

    def test_default_port_is_80(self):
        self.assertEqual(
            loadtest.parse_target("http://127.0.0.1", False), ("127.0.0.1", 80))

    def test_other_hosts_refused_without_the_flag(self):
        with self.assertRaises(ValueError):
            loadtest.parse_target("http://example.com", False)

    def test_other_hosts_allowed_with_the_flag(self):
        self.assertEqual(
            loadtest.parse_target("http://example.com:81", True),
            ("example.com", 81))

    def test_lookalike_host_is_not_local(self):
        with self.assertRaises(ValueError):
            loadtest.parse_target("http://127.0.0.1.evil.com", False)

    def test_https_and_junk_refused(self):
        for bad in ("https://127.0.0.1", "ftp://127.0.0.1", "nonsense", ""):
            with self.assertRaises(ValueError, msg=bad):
                loadtest.parse_target(bad, True)


class RunLoadTests(unittest.TestCase):
    def test_sends_json_searches_and_counts_them(self):
        with fake_server(200) as (port, seen):
            result = loadtest.run_load("127.0.0.1", port, 0.5, 3)
        self.assertGreater(result["requests"], 3)
        self.assertEqual(result["failed"], 0)
        self.assertEqual(result["statuses"], {200: result["requests"]})
        self.assertEqual(len(seen), result["requests"])
        for path, body in seen:
            self.assertEqual(path, "/search")
            self.assertEqual(set(body), {"query", "top_k"})
            self.assertIn(body["query"], loadtest.QUERIES)

    def test_workers_use_different_queries(self):
        with fake_server(200) as (port, seen):
            loadtest.run_load("127.0.0.1", port, 0.3, 4)
        self.assertGreater(len({body["query"] for _, body in seen}), 1)

    def test_non_200_replies_are_failures(self):
        with fake_server(429) as (port, _):
            result = loadtest.run_load("127.0.0.1", port, 0.3, 2)
        self.assertEqual(result["ok"], 0)
        self.assertEqual(result["failed"], result["requests"])
        self.assertEqual(list(result["statuses"]), [429])

    def test_dead_server_is_reported_not_crashed(self):
        with fake_server() as (port, _):
            pass  # the server is shut down again: that port is now dead
        result = loadtest.run_load("127.0.0.1", port, 0.3, 2)
        self.assertEqual(result["ok"], 0)
        self.assertGreater(result["failed"], 0)
        self.assertEqual(list(result["statuses"]), [0])


def run_main(argv):
    out, err = io.StringIO(), io.StringIO()
    code = None
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = loadtest.main(argv)
        except SystemExit as stop:
            code = stop.code
    return code, out.getvalue(), err.getvalue()


class MainTests(unittest.TestCase):
    def test_success_exits_zero_and_prints_numbers(self):
        with fake_server(200) as (port, _):
            code, out, _ = run_main(
                ["--url", f"http://127.0.0.1:{port}", "--seconds", "1",
                 "--workers", "2"])
        self.assertEqual(code, 0)
        self.assertIn("Searches per second", out)
        self.assertIn("p95", out)
        self.assertNotIn("429", out)

    def test_429_exits_one_and_explains(self):
        with fake_server(429) as (port, _):
            code, out, _ = run_main(
                ["--url", f"http://127.0.0.1:{port}", "--seconds", "1",
                 "--workers", "1"])
        self.assertEqual(code, 1)
        self.assertIn("--no-rate-limit", out)

    def test_remote_host_refused_and_nothing_is_sent(self):
        code, out, err = run_main(["--url", "http://example.com"])
        self.assertEqual(code, 2)
        self.assertIn("not this computer", err)
        self.assertEqual(out, "")

    def test_too_many_workers_refused(self):
        code, _, err = run_main(["--workers", "65"])
        self.assertEqual(code, 2)
        self.assertIn("64 workers", err)

    def test_too_long_refused(self):
        code, _, _ = run_main(["--seconds", "301"])
        self.assertEqual(code, 2)

    def test_zero_or_negative_values_refused(self):
        for flag in ("--workers", "--seconds"):
            for value in ("0", "-3"):
                code, _, _ = run_main([flag, value])
                self.assertEqual(code, 2, msg=f"{flag} {value}")


if __name__ == "__main__":
    unittest.main()