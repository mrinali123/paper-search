"""Step 26, piece 2: call the LLM (Google Gemini) and return its answer as text.

Only the Python standard library is used (urllib), so this adds no dependency. Everything else in the project
talks to the LLM through GeminiClient.generate(prompt), so switching provider later means changing this file only.

Safety rules kept here:
  - The API key is read from the environment or from the file .env (which git ignores). It is sent in a request
    header, never in the web address (addresses end up in logs), and it never appears in an error message or in repr().
  - Certificates are always verified (urllib does this by default and nothing here turns it off).
  - Every call has a timeout, a cap on the prompt size, a cap on the answer length and a cap on the reply size.
  - A web address that is not https is refused, except for this computer (used by the tests).
  - The model name is checked, so it cannot change the address it is put into.

Check your key and the connection (prints no secrets, makes one tiny call):
    python -m paper_search.llm
"""
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODEL = "gemini-3.5-flash-lite"      # override with GEMINI_MODEL in .env; names change over time
BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"
TIMEOUT_SECONDS = 30
MAX_OUTPUT_TOKENS = 400
TEMPERATURE = 0.2
MAX_PROMPT_CHARS = 30_000
MAX_REPLY_BYTES = 1_000_000
RETRY_STATUSES = (500, 502, 503, 504)
KEY_NAME = "GEMINI_API_KEY"
ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
LOCAL_HOSTS = ("127.0.0.1", "localhost")


class LlmError(Exception):
    """Something went wrong calling the LLM. The message is safe to show: it never contains the key."""


class MissingKeyError(LlmError):
    pass


@dataclass(frozen=True)
class LlmReply:
    text: str
    truncated: bool      # True if the model stopped because it hit the length limit (the answer may be cut off)


def parse_env_file(path):
    """{NAME: value} from a .env file: lines NAME=value; blank lines and # comments are skipped; quotes are removed."""
    values = {}
    try:
        lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    except FileNotFoundError:
        return values
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1].strip()
        values[name.strip()] = value
    return values


def get_setting(name, env_path=ENV_PATH, environ=None):
    """The value of a setting: the real environment wins over the .env file. None if it is not set or empty."""
    environ = os.environ if environ is None else environ
    value = (environ.get(name) or "").strip() or parse_env_file(env_path).get(name, "")
    return value or None


def check_key(key):
    """Return the key if it looks like an API key, else raise LlmError (without showing the key)."""
    if not key or not re.fullmatch(r"[A-Za-z0-9_.\-]{20,120}", key):
        raise LlmError(f"{KEY_NAME} looks malformed: it should be one word of letters, digits, . - or _ with no spaces, "
                       "quotes or extra lines. Re-copy the key into .env")
    return key


def get_api_key(env_path=ENV_PATH, environ=None):
    key = get_setting(KEY_NAME, env_path, environ)
    if key is None:
        raise MissingKeyError(f"{KEY_NAME} is not set: put a line {KEY_NAME}=... in the .env file")
    return check_key(key)


def _check_base_url(base_url):
    parts = urllib.parse.urlsplit(base_url)
    if parts.scheme == "https" or (parts.scheme == "http" and parts.hostname in LOCAL_HOSTS):
        return base_url.rstrip("/")
    raise ValueError("the LLM address must start with https:// (http:// is only allowed for this computer)")


def _first_candidate(data):
    if not isinstance(data, dict):
        raise LlmError("the LLM reply was not in the expected format")
    feedback = data.get("promptFeedback")
    if isinstance(feedback, dict) and feedback.get("blockReason"):
        raise LlmError(f"the LLM refused the request ({feedback['blockReason']})")
    candidates = data.get("candidates")
    if not isinstance(candidates, list) or not candidates or not isinstance(candidates[0], dict):
        raise LlmError("the LLM returned no answer")
    return candidates[0]


def parse_reply(data):
    """Turn the JSON reply of the API into an LlmReply, or raise LlmError."""
    candidate = _first_candidate(data)
    reason = candidate.get("finishReason")
    content = candidate.get("content")
    parts = content.get("parts") if isinstance(content, dict) else None
    texts = [p["text"] for p in parts if isinstance(p, dict) and isinstance(p.get("text"), str)] if isinstance(parts, list) else []
    text = "".join(texts).strip()
    if not text:
        raise LlmError("the LLM returned an empty answer" + (f" (stopped: {reason})" if reason else ""))
    if reason not in (None, "STOP", "MAX_TOKENS"):
        raise LlmError(f"the LLM stopped without a usable answer ({reason})")
    return LlmReply(text, reason == "MAX_TOKENS")


class GeminiClient:
    def __init__(self, api_key, model=DEFAULT_MODEL, base_url=BASE_URL, timeout=TIMEOUT_SECONDS,
                 retries=1, sleep=time.sleep, urlopen=urllib.request.urlopen):
        self._key = check_key(api_key)
        if not isinstance(model, str) or not re.fullmatch(r"[A-Za-z0-9._\-]{1,80}", model):
            raise ValueError(f"bad model name {model!r}")
        if timeout <= 0 or retries < 0:
            raise ValueError("timeout must be positive and retries cannot be negative")
        self.model = model
        self.timeout = timeout
        self.retries = retries
        self._url = f"{_check_base_url(base_url)}/{model}:generateContent"
        self._sleep = sleep
        self._urlopen = urlopen

    def __repr__(self):
        return f"GeminiClient(model={self.model!r})"

    def _request(self, prompt):
        body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": TEMPERATURE, "maxOutputTokens": MAX_OUTPUT_TOKENS}}
        return urllib.request.Request(
            self._url, data=json.dumps(body).encode("utf-8"), method="POST",
            headers={"Content-Type": "application/json", "x-goog-api-key": self._key})

    def _send_once(self, prompt):
        """One attempt. Returns parsed JSON, or raises (LlmError, retryable)."""
        try:
            with self._urlopen(self._request(prompt), timeout=self.timeout) as response:
                raw = response.read(MAX_REPLY_BYTES + 1)
        except urllib.error.HTTPError as e:
            status = e.code
            e.close()
            hint = {400: "the request was rejected (check the model name)", 401: "the key was rejected",
                    403: "the key was rejected or is not allowed to use this model", 404: "the model was not found (check GEMINI_MODEL)",
                    429: "the free quota or rate limit is used up; wait and try again"}.get(status, "the LLM service had a problem")
            raise _Attempt(LlmError(f"LLM error {status}: {hint}"), status in RETRY_STATUSES) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            raise _Attempt(LlmError("could not reach the LLM service (network problem or timeout)"), True) from None
        if len(raw) > MAX_REPLY_BYTES:
            raise _Attempt(LlmError("the LLM reply was too large"), False)
        try:
            return json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            raise _Attempt(LlmError("the LLM reply was not valid JSON"), False) from None

    def generate(self, prompt):
        """Send the prompt, return an LlmReply. Raises LlmError (safe to show) on any problem."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("the prompt must be non-empty text")
        if len(prompt) > MAX_PROMPT_CHARS:
            raise ValueError(f"the prompt is longer than {MAX_PROMPT_CHARS} characters")
        for attempt in range(self.retries + 1):
            try:
                return parse_reply(self._send_once(prompt))
            except _Attempt as failed:
                if not failed.retryable or attempt == self.retries:
                    raise failed.error from None
                self._sleep(1.0 * (attempt + 1))
        raise AssertionError("unreachable")


class _Attempt(Exception):
    def __init__(self, error, retryable):
        super().__init__(str(error))
        self.error, self.retryable = error, retryable


def make_client(env_path=ENV_PATH, environ=None, **options):
    """A client using the key and (optionally) GEMINI_MODEL from the environment or .env."""
    model = get_setting("GEMINI_MODEL", env_path, environ) or DEFAULT_MODEL
    return GeminiClient(get_api_key(env_path, environ), model=model, **options)


def main():
    try:
        client = make_client()
        print(f"key found and well-formed; model {client.model}; sending one tiny request...")
        reply = client.generate("Reply with the single word: ok")
    except (LlmError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(f"the LLM answered: {reply.text[:80]!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())