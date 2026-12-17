"""Step 32, piece 2: remember answers to public questions, so a repeated question costs no Gemini call.

Why: asking Gemini uses up the free quota and takes seconds. Many visitors will ask the same few questions about the
SciFact papers (the example questions on the page, for a start). The first visitor pays for the answer; the next ones
get the saved copy at once, and it uses none of the quota.

What is saved, and what never is:
    * ONLY answers to the public /ask (questions about the SciFact papers, which everybody can search anyway).
    * NEVER an answer about a visitor's own files (/session/ask). Those are private; they are never put in here.
      This file cannot enforce that by itself: api.py simply never calls it from the session route, and a test there
      checks it.
    * Only an answer that really came from Gemini and was not cut short (cacheable below). A refusal because nothing
      matched, a cut-off answer, or an error is not saved, so those are tried afresh next time.

How it works: a dictionary from (question, number of passages) to the answer, kept in order of last use.
    * At most `max_entries` answers are kept. When it is full, the one used longest ago is dropped (an LRU cache).
    * An answer expires `ttl_seconds` after it was saved (24 hours by default), so an old answer is not repeated for
      ever. The cache also starts empty each time the server starts.
    * The question is compared ignoring capital letters and extra spaces ("Does X work?" and "does x  work?" are the
      same question).
    * What goes in and what comes out are COPIES, so nobody can change a saved answer by changing the one they got.
    * One lock makes it safe for the several request threads.

Not done here: if two visitors ask a NEW question at the very same moment, both call Gemini (nothing makes the second
wait for the first). That is harmless: the rate limits still apply, and both then save the same answer.
"""
import copy
import threading
import time
from collections import OrderedDict

DEFAULT_ENTRIES = 200
DEFAULT_TTL_SECONDS = 24 * 60 * 60


def cache_key(question, top_k):
    """The same question asked in a slightly different way (case, spacing) gives the same key."""
    return (" ".join(str(question).split()).casefold(), int(top_k))


def cacheable(answer):
    """Is this /ask answer (as a dictionary) worth saving? Only a complete answer that Gemini really wrote."""
    return bool(answer.get("sent_to")) and not answer.get("truncated") and bool(answer.get("answer"))


class AnswerCache:
    def __init__(self, max_entries=DEFAULT_ENTRIES, ttl_seconds=DEFAULT_TTL_SECONDS, clock=time.monotonic):
        if not isinstance(max_entries, int) or isinstance(max_entries, bool) or max_entries < 1:
            raise ValueError("max_entries must be a whole number of at least 1")
        if isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, (int, float)) or not ttl_seconds > 0 \
                or ttl_seconds == float("inf"):
            raise ValueError("ttl_seconds must be a number above 0")
        self._max_entries = max_entries
        self._ttl = ttl_seconds
        self._clock = clock
        self._items = OrderedDict()             # key -> (time saved, answer)
        self._hits = 0
        self._misses = 0
        self._lock = threading.Lock()

    def get(self, key):
        """A copy of the saved answer, or None if there is none (or it has expired)."""
        with self._lock:
            entry = self._items.get(key)
            if entry is not None and self._clock() - entry[0] >= self._ttl:
                del self._items[key]
                entry = None
            if entry is None:
                self._misses += 1
                return None
            self._items.move_to_end(key)
            self._hits += 1
            return copy.deepcopy(entry[1])

    def put(self, key, answer):
        """Save a copy of the answer (replacing an older one for the same question)."""
        saved = copy.deepcopy(answer)
        with self._lock:
            self._items[key] = (self._clock(), saved)
            self._items.move_to_end(key)
            while len(self._items) > self._max_entries:
                self._items.popitem(last=False)

    def stats(self):
        with self._lock:
            return {"entries": len(self._items), "hits": self._hits, "misses": self._misses}