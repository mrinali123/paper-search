import contextlib
import io
import json
import tempfile
import threading
import time
import unittest
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

from paper_search import llm
from paper_search.llm import (
    GeminiClient,
    LlmError,
    LlmReply,
    MissingKeyError,
    check_key,
    get_api_key,
    get_setting,
    make_client,
    parse_env_file,
    parse_reply,
)

KEY = "AIzaFAKEFAKEFAKEFAKEFAKEFAKEFAKE12345"


def ok_body(text="Aspirin lowers PGE2 [1].", reason="STOP"):
    return {"candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": reason}]}


class FakeServer:
    """A real web server on this computer. replies is a list of (status, body, delay); the last one repeats."""

    def __init__(self, replies):
        self.replies, self.requests = list(replies), []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                outer.requests.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()},
                                       "body": json.loads(self.rfile.read(length))})
                index = min(len(outer.requests), len(outer.replies)) - 1
                status, body, delay = outer.replies[index]
                time.sleep(delay)
                payload = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                except OSError:
                    pass

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1beta/models"
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class ClientCase(unittest.TestCase):
    def serve(self, *replies):
        server = FakeServer(replies)
        self.addCleanup(server.close)
        return server

    def client(self, server, **kw):
        kw.setdefault("sleep", lambda seconds: None)
        return GeminiClient(KEY, base_url=server.url, **kw)


class RequestTests(ClientCase):
    def test_what_is_sent(self):
        server = self.serve((200, ok_body(), 0))
        reply = self.client(server, model="gemini-test-1").generate("hello there")
        self.assertEqual(reply, LlmReply("Aspirin lowers PGE2 [1].", False))
        (request,) = server.requests
        self.assertEqual(request["path"], "/v1beta/models/gemini-test-1:generateContent")
        self.assertEqual(request["headers"]["x-goog-api-key"], KEY)
        self.assertEqual(request["headers"]["content-type"], "application/json")
        self.assertNotIn(KEY, request["path"])
        self.assertEqual(request["body"]["contents"], [{"role": "user", "parts": [{"text": "hello there"}]}])
        self.assertEqual(request["body"]["generationConfig"], {"temperature": 0.2, "maxOutputTokens": 400})

    def test_bad_prompts_are_refused_before_any_request(self):
        server = self.serve((200, ok_body(), 0))
        client = self.client(server)
        for bad in ("", "  \n", None, 5):
            with self.assertRaises(ValueError, msg=repr(bad)):
                client.generate(bad)
        with self.assertRaisesRegex(ValueError, "longer than"):
            client.generate("x" * (llm.MAX_PROMPT_CHARS + 1))
        client.generate("x" * llm.MAX_PROMPT_CHARS)
        self.assertEqual(len(server.requests), 1)


class ReplyTests(ClientCase):
    def test_parts_are_joined_and_trimmed(self):
        body = {"candidates": [{"content": {"parts": [{"text": " A "}, {"text": "B "}, {"other": 1}]}, "finishReason": "STOP"}]}
        self.assertEqual(parse_reply(body), LlmReply("A B", False))

    def test_cut_off_answers_are_flagged(self):
        self.assertEqual(parse_reply(ok_body(reason="MAX_TOKENS")).truncated, True)
        self.assertEqual(parse_reply(ok_body(reason=None)).truncated, False)

    def test_unusable_replies_raise(self):
        bad = [
            {"promptFeedback": {"blockReason": "SAFETY"}},
            {"candidates": []},
            {"candidates": ["x"]},
            {},
            [],
            "text",
            {"candidates": [{"content": {"parts": []}, "finishReason": "STOP"}]},
            {"candidates": [{"content": {"parts": [{"text": "  "}]}}]},
            {"candidates": [{"finishReason": "SAFETY"}]},
            {"candidates": [{"content": {"parts": [{"text": "partial"}]}, "finishReason": "SAFETY"}]},
            {"candidates": [{"content": {"parts": "oops"}}]},
        ]
        for body in bad:
            with self.assertRaises(LlmError, msg=repr(body)):
                parse_reply(body)

    def test_a_block_reason_is_named(self):
        with self.assertRaisesRegex(LlmError, "refused the request.*SAFETY"):
            parse_reply({"promptFeedback": {"blockReason": "SAFETY"}})

    def test_over_the_wire_garbage(self):
        for payload in (b"not json", b"\xff\xfe", json.dumps([1]).encode()):
            server = self.serve((200, payload, 0))
            with self.assertRaises(LlmError, msg=payload):
                self.client(server).generate("q")

    def test_an_oversized_reply_is_refused(self):
        server = self.serve((200, b"x" * (llm.MAX_REPLY_BYTES + 10), 0))
        with self.assertRaisesRegex(LlmError, "too large"):
            self.client(server).generate("q")


class ErrorTests(ClientCase):
    def test_http_errors_have_clear_safe_messages(self):
        expected = {400: "rejected", 401: "key was rejected", 403: "key was rejected", 404: "model was not found",
                    429: "quota or rate limit"}
        for status, words in expected.items():
            server = self.serve((status, {"error": {"message": "contains " + KEY}}, 0))
            with self.assertRaises(LlmError, msg=status) as caught:
                self.client(server).generate("q")
            self.assertIn(words, str(caught.exception))
            self.assertIn(str(status), str(caught.exception))
            self.assertNotIn(KEY, str(caught.exception))
            self.assertEqual(len(server.requests), 1, f"status {status} must not be retried")

    def test_server_errors_are_retried_once_then_succeed(self):
        server = self.serve((503, {}, 0), (200, ok_body(), 0))
        sleeps = []
        reply = self.client(server, sleep=sleeps.append).generate("q")
        self.assertEqual(reply.text, "Aspirin lowers PGE2 [1].")
        self.assertEqual((len(server.requests), sleeps), (2, [1.0]))

    def test_server_errors_give_up_after_the_retries(self):
        server = self.serve((500, {}, 0))
        with self.assertRaisesRegex(LlmError, "LLM error 500"):
            self.client(server, retries=2).generate("q")
        self.assertEqual(len(server.requests), 3)

    def test_no_retries_when_set_to_zero(self):
        server = self.serve((502, {}, 0), (200, ok_body(), 0))
        with self.assertRaises(LlmError):
            self.client(server, retries=0).generate("q")
        self.assertEqual(len(server.requests), 1)

    def test_a_slow_server_times_out(self):
        server = self.serve((200, ok_body(), 1.0))
        started = time.monotonic()
        with self.assertRaisesRegex(LlmError, "could not reach"):
            self.client(server, timeout=0.2, retries=0).generate("q")
        self.assertLess(time.monotonic() - started, 0.9)

    def test_nothing_is_listening(self):
        server = FakeServer([(200, {}, 0)])
        url = server.url
        server.close()
        with self.assertRaisesRegex(LlmError, "could not reach"):
            GeminiClient(KEY, base_url=url, retries=0).generate("q")

    def test_a_network_error_is_retried(self):
        calls = []

        def flaky(request, timeout):
            calls.append(timeout)
            if len(calls) == 1:
                raise urllib.error.URLError("down")

            class Reply(io.BytesIO):
                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    return False

            return Reply(json.dumps(ok_body()).encode())

        client = GeminiClient(KEY, sleep=lambda s: None, urlopen=flaky, timeout=7)
        self.assertEqual(client.generate("q").text, "Aspirin lowers PGE2 [1].")
        self.assertEqual(calls, [7, 7])

    def test_the_key_never_shows_in_repr(self):
        client = GeminiClient(KEY)
        self.assertNotIn(KEY, repr(client))
        self.assertNotIn("AIza", repr(client))


class SetupTests(unittest.TestCase):
    def test_key_checks(self):
        self.assertEqual(check_key(KEY), KEY)
        for bad in ("", None, "short", "has space " + KEY, KEY + "\n2nd", '"' + KEY + '"', "a" * 121, "é" * 30):
            with self.assertRaises(LlmError, msg=repr(bad)) as caught:
                check_key(bad)
            self.assertNotIn(KEY, str(caught.exception))

    def test_bad_construction(self):
        for kwargs in ({"model": "bad name"}, {"model": "../x"}, {"model": ""}, {"model": 5}, {"timeout": 0},
                       {"retries": -1}, {"base_url": "http://example.com"}, {"base_url": "ftp://x"},
                       {"base_url": "http://127.0.0.1.evil.com"}):
            with self.assertRaises(ValueError, msg=kwargs):
                GeminiClient(KEY, **kwargs)
        GeminiClient(KEY, base_url="http://localhost:9/x")
        GeminiClient(KEY, base_url="https://example.com/v1/")
        with self.assertRaises(LlmError):
            GeminiClient("bad key")

    def test_default_address_is_https(self):
        self.assertTrue(llm.BASE_URL.startswith("https://"))
        self.assertTrue(GeminiClient(KEY)._url.startswith("https://generativelanguage.googleapis.com/"))

    def test_certificates_are_never_switched_off(self):
        source = Path(llm.__file__).read_text(encoding="utf-8")
        for forbidden in ("_create_unverified_context", "CERT_NONE", "check_hostname", "verify=False", "context="):
            self.assertNotIn(forbidden, source)


class EnvFileTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / ".env"

    def test_parsing(self):
        self.path.write_text('# comment\n\nA=1\n B = two \nC="quoted"\nD=\'single\'\nE=\nnoequals\nF="unclosed\nG=a=b\n',
                             encoding="utf-8")
        self.assertEqual(parse_env_file(self.path),
                         {"A": "1", "B": "two", "C": "quoted", "D": "single", "E": "", "F": '"unclosed', "G": "a=b"})

    def test_missing_file_is_empty(self):
        self.assertEqual(parse_env_file(self.path), {})

    def test_a_windows_bom_and_crlf_are_handled(self):
        self.path.write_bytes(b"\xef\xbb\xbfGEMINI_API_KEY=" + KEY.encode() + b"\r\n")
        self.assertEqual(get_api_key(self.path, {}), KEY)

    def test_environment_wins_over_the_file_and_blank_counts_as_unset(self):
        self.path.write_text(f"GEMINI_API_KEY={KEY}\n", encoding="utf-8")
        other = "B" * 30
        self.assertEqual(get_api_key(self.path, {"GEMINI_API_KEY": other}), other)
        self.assertEqual(get_api_key(self.path, {"GEMINI_API_KEY": "   "}), KEY)

    def test_missing_key(self):
        with self.assertRaisesRegex(MissingKeyError, "GEMINI_API_KEY is not set"):
            get_api_key(self.path, {})
        self.path.write_text("GEMINI_API_KEY=\n", encoding="utf-8")
        with self.assertRaises(MissingKeyError):
            get_api_key(self.path, {})

    def test_a_malformed_key_in_the_file_is_reported_without_showing_it(self):
        self.path.write_text("GEMINI_API_KEY=" + KEY + " extra words\n", encoding="utf-8")
        with self.assertRaises(LlmError) as caught:
            get_api_key(self.path, {})
        self.assertNotIn(KEY, str(caught.exception))
        self.assertIn("malformed", str(caught.exception))

    def test_make_client_uses_the_model_setting(self):
        self.path.write_text(f"GEMINI_API_KEY={KEY}\nGEMINI_MODEL=my-model\n", encoding="utf-8")
        self.assertEqual(make_client(self.path, {}).model, "my-model")
        self.path.write_text(f"GEMINI_API_KEY={KEY}\n", encoding="utf-8")
        self.assertEqual(make_client(self.path, {}).model, llm.DEFAULT_MODEL)
        self.assertEqual(get_setting("NOPE", self.path, {}), None)

    def test_the_default_env_path_is_the_project_folder(self):
        self.assertEqual(llm.ENV_PATH, Path(llm.__file__).resolve().parent.parent / ".env")


class MainTests(unittest.TestCase):
    def run_main(self, client=None, error=None):
        out, err = io.StringIO(), io.StringIO()
        patch = mock.patch.object(llm, "make_client", side_effect=error) if error else \
            mock.patch.object(llm, "make_client", return_value=client)
        with patch, contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = llm.main()
        return code, out.getvalue(), err.getvalue()

    def test_success_prints_no_key(self):
        client = mock.Mock(model="m")
        client.generate.return_value = LlmReply("ok", False)
        code, out, err = self.run_main(client)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("the LLM answered: 'ok'", out)

    def test_failure_is_a_clean_error(self):
        code, out, err = self.run_main(error=MissingKeyError("GEMINI_API_KEY is not set"))
        self.assertEqual((code, out), (1, ""))
        self.assertIn("ERROR: GEMINI_API_KEY is not set", err)


if __name__ == "__main__":
    unittest.main()