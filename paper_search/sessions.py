"""Step 30, piece 1: one private, temporary workspace per visitor (in memory only).

A visitor who uploads files gets a SESSION. Everything that visitor uploaded, and the search index built from it,
lives inside that session and nowhere else. The store below is the only thing that can reach a session, and the
only way in is the visitor's token.

Isolation rules (each one is tested):
  * The token is random (secrets.token_urlsafe(32): 256 bits), so it cannot be guessed. It is the only key to the
    session. The store keeps only a SHA-256 fingerprint of it, never the token itself.
  * A token that is missing, malformed, unknown, expired or deleted gives the SAME answer (SessionNotFound), so
    nobody can use the answers to find out which tokens exist or used to exist.
  * One visitor's files, passages and index are never visible to another: sessions share nothing but the model.

Auto-deletion (each one is tested):
  * A session ends after IDLE_SECONDS without use, and in any case after MAX_AGE_SECONDS.
  * Expired sessions are removed on every call into the store, and by purge(), which serve.py also runs on a timer,
    so a quiet server still cleans up.
  * delete() removes a session at once. A failed indexing run removes it too (fail closed).
  * "Removed" means: the store forgets it and every reference to the files and the index is dropped, so Python can
    free the memory. Python cannot promise to overwrite that memory straight away: it is not "secure erase".
    Nothing is ever written to disk, so there is nothing else to delete.

Limits (so one visitor cannot use up the machine): MAX_SESSIONS at the same time, MAX_FILES and MAX_TOTAL_BYTES per
session (the same numbers as upload_check.py). Rate limiting by visitor address is step 32.

A session moves through three states: "open" (files can be added), "indexing" (the index is being built) and
"ready" (questions can be asked). Files cannot be added once the index is built: start a new session instead.

The clock is passed in, so the tests never have to wait.
"""
import hashlib
import logging
import secrets
import threading
import time
from dataclasses import dataclass, field

from paper_search.upload_check import MAX_FILES, MAX_TOTAL_BYTES

IDLE_SECONDS = 15 * 60
MAX_AGE_SECONDS = 60 * 60
MAX_SESSIONS = 10
MAX_TOKEN_CHARS = 100

REAP_SECONDS = 30
log = logging.getLogger("paper_search.sessions")

OPEN, INDEXING, READY = "open", "indexing", "ready"
FILES_AFTER_INDEX = "Files can only be added before the files are indexed. Start a new session."


class SessionNotFound(Exception):
    """The token does not name a live session (missing, malformed, unknown, expired or deleted: all the same)."""


class StoreFull(Exception):
    """There are already MAX_SESSIONS live sessions."""


class SessionStateError(Exception):
    """The request does not fit the session's state. The message is fixed text, safe to show."""


class SessionLimitError(Exception):
    """A per-session limit was reached. The message is fixed text, safe to show."""


@dataclass
class Session:
    created: float
    last_used: float
    state: str = OPEN
    uploads: list = field(default_factory=list)
    total_bytes: int = 0
    index: object = None


def _key(token):
    """The fingerprint the store files a token under. Raises SessionNotFound for anything that is not a sane token."""
    if not isinstance(token, str) or not 1 <= len(token) <= MAX_TOKEN_CHARS or not token.isascii():
        raise SessionNotFound()
    return hashlib.sha256(token.encode("ascii")).hexdigest()


def _wipe(session):
    session.uploads = []
    session.index = None
    session.total_bytes = 0


class SessionStore:
    def __init__(self, clock=time.monotonic, idle_seconds=IDLE_SECONDS, max_age_seconds=MAX_AGE_SECONDS,
                 max_sessions=MAX_SESSIONS):
        self._clock = clock
        self._idle = idle_seconds
        self._max_age = max_age_seconds
        self._max_sessions = max_sessions
        self._sessions = {}
        self._lock = threading.Lock()

    # -- internal (the lock is held) -------------------------------------------------------------------------
    def _expired(self, session, now):
        return now - session.last_used > self._idle or now - session.created > self._max_age

    def _purge(self, now):
        gone = [key for key, session in self._sessions.items() if self._expired(session, now)]
        for key in gone:
            _wipe(self._sessions.pop(key))
        return len(gone)

    def _find(self, token, now):
        key = _key(token)
        self._purge(now)
        session = self._sessions.get(key)
        if session is None:
            raise SessionNotFound()
        session.last_used = now
        return key, session

    # -- the public operations -------------------------------------------------------------------------------
    def create(self):
        """Start a session and return its token (shown to the visitor once; the store cannot give it back)."""
        with self._lock:
            now = self._clock()
            self._purge(now)
            if len(self._sessions) >= self._max_sessions:
                raise StoreFull()
            token = secrets.token_urlsafe(32)
            self._sessions[_key(token)] = Session(created=now, last_used=now)
            return token

    def count(self):
        with self._lock:
            self._purge(self._clock())
            return len(self._sessions)

    def purge(self):
        """Remove every expired session now. Returns how many were removed."""
        with self._lock:
            return self._purge(self._clock())

    def delete(self, token):
        """End a session at once. Raises SessionNotFound if there is none."""
        with self._lock:
            key, session = self._find(token, self._clock())
            _wipe(self._sessions.pop(key))

    def check_open(self, token):
        """Raise unless the token names a live session that still accepts files. Lets the caller refuse BEFORE doing
        slow work (reading a PDF) for a session that could not take the file anyway."""
        with self._lock:
            _, session = self._find(token, self._clock())
            if session.state != OPEN:
                raise SessionStateError(FILES_AFTER_INDEX)

    def add_file(self, token, upload, size):
        """Add one checked upload (size = its size in bytes as received). Only while the session is open."""
        with self._lock:
            _, session = self._find(token, self._clock())
            if session.state != OPEN:
                raise SessionStateError(FILES_AFTER_INDEX)
            if len(session.uploads) >= MAX_FILES:
                raise SessionLimitError(f"Too many files (the limit is {MAX_FILES}).")
            if session.total_bytes + size > MAX_TOTAL_BYTES:
                raise SessionLimitError(f"The files are too large together (the limit is {MAX_TOTAL_BYTES // (1024 * 1024)} MB).")
            session.uploads.append(upload)
            session.total_bytes += size
            return len(session.uploads)

    def begin_index(self, token):
        """Close the session to new files and hand out the uploads to index. Only while open and not empty."""
        with self._lock:
            _, session = self._find(token, self._clock())
            if session.state != OPEN:
                raise SessionStateError("These files are already indexed or being indexed.")
            if not session.uploads:
                raise SessionStateError("Add at least one file first.")
            session.state = INDEXING
            return list(session.uploads)

    def finish_index(self, token, index):
        """Attach the finished index. If the session ended meanwhile the index is simply dropped."""
        with self._lock:
            try:
                _, session = self._find(token, self._clock())
            except SessionNotFound:
                return False
            session.index = index
            session.state = READY
            return True

    def fail_index(self, token):
        """Indexing failed: remove the session (fail closed). Never raises."""
        try:
            self.delete(token)
        except SessionNotFound:
            pass

    def get_index(self, token):
        """The session's index, for asking questions. Only when it is ready."""
        with self._lock:
            _, session = self._find(token, self._clock())
            if session.state != READY:
                raise SessionStateError("The files are not indexed yet.")
            return session.index


def start_reaper(store, interval=REAP_SECONDS):
    """Remove expired sessions every `interval` seconds, even when nobody is calling. Returns (thread, stop_event):
    set the event to stop it. The thread is a daemon, so it never keeps the program alive, and an error in one round
    is logged (the error type only) and the next round still runs."""
    stop = threading.Event()

    def loop():
        while not stop.wait(interval):
            try:
                store.purge()
            except Exception as e:
                log.error("purging sessions failed: %s", type(e).__name__)

    thread = threading.Thread(target=loop, name="session-reaper", daemon=True)
    thread.start()
    return thread, stop