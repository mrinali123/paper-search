import threading
import time
import unittest
from unittest import mock

from paper_search import sessions as module
from paper_search.sessions import (IDLE_SECONDS, MAX_AGE_SECONDS, MAX_SESSIONS, REAP_SECONDS, SessionLimitError,
                                   SessionNotFound, SessionStateError, SessionStore, StoreFull, start_reaper)
from paper_search.upload_check import MAX_FILES, MAX_TOTAL_BYTES, Upload

MB = 1024 * 1024


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def upload(name="a.txt"):
    return Upload(name, "some words")


class Base(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.store = SessionStore(clock=self.clock)


class TokenTests(Base):
    def test_tokens_are_long_random_and_different(self):
        tokens = {self.store.create() for _ in range(MAX_SESSIONS)}
        self.assertEqual(len(tokens), MAX_SESSIONS)
        self.assertTrue(all(len(t) >= 43 for t in tokens))      # 32 random bytes in url-safe base64

    def test_the_store_never_keeps_the_token(self):
        token = self.store.create()
        self.assertNotIn(token, self.store._sessions)
        self.assertNotIn(token, repr(self.store._sessions))
        self.assertEqual(len(next(iter(self.store._sessions))), 64)      # a SHA-256 fingerprint

    def test_every_kind_of_bad_token_gives_the_same_error(self):
        good = self.store.create()
        self.store.delete(good)
        for bad in (None, "", " ", "x", "x" * 101, "é" * 50, 5, b"abc", good, "../" * 10, "a\x00b"):
            for call in (lambda t: self.store.delete(t), lambda t: self.store.add_file(t, upload(), 1),
                         lambda t: self.store.begin_index(t), lambda t: self.store.get_index(t)):
                with self.assertRaises(SessionNotFound, msg=repr(bad)):
                    call(bad)

    def test_a_token_that_is_one_character_off_does_not_work(self):
        token = self.store.create()
        other = token[:-1] + ("A" if token[-1] != "A" else "B")
        with self.assertRaises(SessionNotFound):
            self.store.add_file(other, upload(), 1)
        self.assertEqual(self.store.add_file(token, upload(), 1), 1)


class IsolationTests(Base):
    def test_sessions_do_not_share_files_or_indexes(self):
        a, b = self.store.create(), self.store.create()
        self.store.add_file(a, upload("a.txt"), 10)
        self.store.add_file(a, upload("a2.txt"), 10)
        self.store.add_file(b, upload("b.txt"), 10)
        self.assertEqual([u.name for u in self.store.begin_index(a)], ["a.txt", "a2.txt"])
        self.assertEqual([u.name for u in self.store.begin_index(b)], ["b.txt"])
        self.store.finish_index(a, "INDEX-A")
        self.store.finish_index(b, "INDEX-B")
        self.assertEqual(self.store.get_index(a), "INDEX-A")
        self.assertEqual(self.store.get_index(b), "INDEX-B")

    def test_deleting_one_session_leaves_the_other(self):
        a, b = self.store.create(), self.store.create()
        self.store.add_file(b, upload(), 10)
        self.store.delete(a)
        self.assertEqual(self.store.add_file(b, upload(), 10), 2)
        with self.assertRaises(SessionNotFound):
            self.store.add_file(a, upload(), 10)

    def test_expiry_of_one_session_does_not_touch_another(self):
        old = self.store.create()
        self.clock.advance(IDLE_SECONDS - 1)
        young = self.store.create()
        self.clock.advance(2)
        with self.assertRaises(SessionNotFound):
            self.store.add_file(old, upload(), 1)
        self.assertEqual(self.store.add_file(young, upload(), 1), 1)


class ExpiryTests(Base):
    def test_idle_expiry_is_exact(self):
        token = self.store.create()
        self.clock.advance(IDLE_SECONDS)
        self.assertEqual(self.store.add_file(token, upload(), 1), 1)       # exactly at the limit: still alive
        self.clock.advance(IDLE_SECONDS + 1)
        with self.assertRaises(SessionNotFound):
            self.store.add_file(token, upload(), 1)

    def alive(self, token):
        """True if the token still names a session (asking touches it, like any real use does)."""
        try:
            self.store.get_index(token)
        except SessionStateError:
            return True                      # alive: it only complains that nothing is indexed yet
        except SessionNotFound:
            return False

    def test_use_keeps_a_session_alive_but_not_past_the_maximum_age(self):
        token = self.store.create()
        for _ in range(4):                   # 4 * 890 s = 59 min 20 s
            self.clock.advance(IDLE_SECONDS - 10)
            self.assertTrue(self.alive(token))
        self.clock.advance(IDLE_SECONDS - 10)      # now 74 min since the start, though never idle for 15
        self.assertFalse(self.alive(token))

    def test_the_maximum_age_is_exact(self):
        token = self.store.create()
        for _ in range(MAX_AGE_SECONDS // 600):
            self.clock.advance(600)
            self.assertTrue(self.alive(token))
        self.clock.advance(1)
        self.assertFalse(self.alive(token))

    def test_purge_removes_expired_sessions_and_counts_them(self):
        for _ in range(3):
            self.store.create()
        self.clock.advance(IDLE_SECONDS + 1)
        survivor = self.store.create()
        self.assertEqual(len(self.store._sessions), 1)      # create() already purged the three old ones
        self.clock.advance(IDLE_SECONDS + 1)
        self.assertEqual(self.store.purge(), 1)
        self.assertEqual(self.store.purge(), 0)
        with self.assertRaises(SessionNotFound):
            self.store.delete(survivor)

    def test_purge_works_with_nobody_calling(self):
        self.store.create()
        self.clock.advance(MAX_AGE_SECONDS + 1)
        self.assertEqual(self.store.purge(), 1)
        self.assertEqual(len(self.store._sessions), 0)

    def test_expired_sessions_do_not_count_towards_the_limit(self):
        for _ in range(MAX_SESSIONS):
            self.store.create()
        self.clock.advance(IDLE_SECONDS + 1)
        self.store.create()
        self.assertEqual(self.store.count(), 1)

    def test_removing_a_session_drops_its_data(self):
        token = self.store.create()
        self.store.add_file(token, upload(), 5)
        self.store.begin_index(token)
        self.store.finish_index(token, object())
        session = next(iter(self.store._sessions.values()))
        self.store.delete(token)
        self.assertEqual((session.uploads, session.index, session.total_bytes), ([], None, 0))
        token = self.store.create()
        self.store.add_file(token, upload(), 5)
        session = next(iter(self.store._sessions.values()))
        self.clock.advance(IDLE_SECONDS + 1)
        self.store.purge()
        self.assertEqual((session.uploads, session.total_bytes), ([], 0))


class LimitTests(Base):
    def test_the_session_limit(self):
        for _ in range(MAX_SESSIONS):
            self.store.create()
        with self.assertRaises(StoreFull):
            self.store.create()

    def test_the_file_count_limit_is_exact(self):
        token = self.store.create()
        for i in range(MAX_FILES):
            self.assertEqual(self.store.add_file(token, upload(), 1), i + 1)
        with self.assertRaisesRegex(SessionLimitError, "Too many files"):
            self.store.add_file(token, upload(), 1)

    def test_the_total_size_limit_is_exact(self):
        token = self.store.create()
        self.store.add_file(token, upload(), MAX_TOTAL_BYTES - 5)
        self.assertEqual(self.store.add_file(token, upload(), 5), 2)
        with self.assertRaisesRegex(SessionLimitError, "too large together"):
            self.store.add_file(token, upload(), 1)

    def test_a_refused_file_is_not_kept(self):
        token = self.store.create()
        self.store.add_file(token, upload(), MAX_TOTAL_BYTES)
        with self.assertRaises(SessionLimitError):
            self.store.add_file(token, upload(), 1)
        self.assertEqual(len(self.store.begin_index(token)), 1)

    def test_the_limits_are_the_agreed_ones(self):
        self.assertEqual((IDLE_SECONDS, MAX_AGE_SECONDS, MAX_SESSIONS, module.MAX_TOKEN_CHARS), (900, 3600, 10, 100))
        self.assertEqual((MAX_FILES, MAX_TOTAL_BYTES), (5, 5 * MB))


class StateTests(Base):
    def test_the_normal_path(self):
        token = self.store.create()
        with self.assertRaisesRegex(SessionStateError, "not indexed yet"):
            self.store.get_index(token)
        self.store.add_file(token, upload(), 1)
        self.assertEqual(len(self.store.begin_index(token)), 1)
        with self.assertRaisesRegex(SessionStateError, "not indexed yet"):
            self.store.get_index(token)
        self.assertTrue(self.store.finish_index(token, "INDEX"))
        self.assertEqual(self.store.get_index(token), "INDEX")

    def test_the_uploads_handed_out_are_a_copy(self):
        token = self.store.create()
        self.store.add_file(token, upload(), 1)
        handed = self.store.begin_index(token)
        handed.clear()
        self.assertEqual(len(next(iter(self.store._sessions.values())).uploads), 1)

    def test_check_open(self):
        token = self.store.create()
        self.store.check_open(token)                                   # fine: nothing raised
        self.store.add_file(token, upload(), 1)
        self.store.check_open(token)
        self.store.begin_index(token)
        with self.assertRaisesRegex(SessionStateError, "before the files are indexed"):
            self.store.check_open(token)
        with self.assertRaises(SessionNotFound):
            self.store.check_open("nonsense")
        self.clock.advance(IDLE_SECONDS + 1)
        with self.assertRaises(SessionNotFound):
            self.store.check_open(token)

    def test_check_open_counts_as_use(self):
        token = self.store.create()
        self.clock.advance(IDLE_SECONDS)
        self.store.check_open(token)
        self.clock.advance(IDLE_SECONDS)
        self.store.check_open(token)                                   # would have expired without the first call

    def test_no_files_cannot_be_indexed(self):
        token = self.store.create()
        with self.assertRaisesRegex(SessionStateError, "at least one file"):
            self.store.begin_index(token)

    def test_files_cannot_be_added_once_indexing_has_begun(self):
        token = self.store.create()
        self.store.add_file(token, upload(), 1)
        self.store.begin_index(token)
        with self.assertRaisesRegex(SessionStateError, "before the files are indexed"):
            self.store.add_file(token, upload(), 1)
        self.store.finish_index(token, "INDEX")
        with self.assertRaisesRegex(SessionStateError, "before the files are indexed"):
            self.store.add_file(token, upload(), 1)

    def test_indexing_cannot_start_twice(self):
        token = self.store.create()
        self.store.add_file(token, upload(), 1)
        self.store.begin_index(token)
        with self.assertRaisesRegex(SessionStateError, "already indexed"):
            self.store.begin_index(token)

    def test_a_failed_index_removes_the_session(self):
        token = self.store.create()
        self.store.add_file(token, upload(), 1)
        self.store.begin_index(token)
        self.store.fail_index(token)
        with self.assertRaises(SessionNotFound):
            self.store.get_index(token)
        self.store.fail_index(token)                                   # a second time is fine

    def test_an_index_that_finishes_after_the_session_ended_is_dropped(self):
        token = self.store.create()
        self.store.add_file(token, upload(), 1)
        self.store.begin_index(token)
        self.clock.advance(IDLE_SECONDS + 1)
        self.assertFalse(self.store.finish_index(token, "INDEX"))
        self.assertFalse(self.store.finish_index("nonsense", "INDEX"))
        self.assertEqual(len(self.store._sessions), 0)

    def test_the_messages_never_contain_the_token(self):
        token = self.store.create()
        for call in (lambda: self.store.get_index(token), lambda: self.store.begin_index(token)):
            try:
                call()
            except SessionStateError as e:
                self.assertNotIn(token, str(e))


class ThreadTests(Base):
    def test_many_threads_never_break_the_limits(self):
        store = SessionStore(max_sessions=5)
        made, refused = [], []

        def work():
            try:
                made.append(store.create())
            except StoreFull:
                refused.append(1)

        threads = [threading.Thread(target=work) for _ in range(40)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual((len(made), len(refused)), (5, 35))

    def test_many_threads_adding_files_to_one_session_respect_the_count(self):
        token = self.store.create()
        added, refused = [], []

        def work():
            try:
                added.append(self.store.add_file(token, upload(), 1))
            except SessionLimitError:
                refused.append(1)

        threads = [threading.Thread(target=work) for _ in range(30)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual((len(added), len(refused), sorted(added)), (MAX_FILES, 30 - MAX_FILES, list(range(1, MAX_FILES + 1))))

    def test_the_count_holds_even_when_threads_are_slowed_down_to_interleave(self):
        import time

        class SlowSize(int):
            """A size whose addition takes a moment, so threads that were not locked would overlap."""
            def __radd__(self, other):
                time.sleep(0.01)
                return int(self) + other

        token = self.store.create()
        added = []

        def work():
            try:
                added.append(self.store.add_file(token, upload(), SlowSize(1)))
            except SessionLimitError:
                pass

        threads = [threading.Thread(target=work) for _ in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(sorted(added), list(range(1, MAX_FILES + 1)))
        self.assertEqual(len(next(iter(self.store._sessions.values())).uploads), MAX_FILES)

    def test_the_real_clock_works(self):
        store = SessionStore()
        token = store.create()
        self.assertEqual(store.add_file(token, upload(), 1), 1)


class ReaperTests(unittest.TestCase):
    def wait_for(self, condition, seconds=5):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if condition():
                return True
            time.sleep(0.005)
        return False

    def test_it_removes_expired_sessions_by_itself(self):
        clock = Clock()
        store = SessionStore(clock=clock)
        store.create()
        thread, stop = start_reaper(store, interval=0.01)
        try:
            self.assertEqual(len(store._sessions), 1)          # nothing expired yet: still there
            clock.advance(IDLE_SECONDS + 1)
            self.assertTrue(self.wait_for(lambda: len(store._sessions) == 0))
        finally:
            stop.set()
            thread.join(5)

    def test_stopping_it_stops_it(self):
        store = mock.Mock()
        thread, stop = start_reaper(store, interval=0.01)
        self.assertTrue(self.wait_for(lambda: store.purge.call_count >= 2))
        stop.set()
        thread.join(5)
        self.assertFalse(thread.is_alive())
        calls = store.purge.call_count
        time.sleep(0.05)
        self.assertEqual(store.purge.call_count, calls)

    def test_it_waits_for_the_interval_between_rounds(self):
        store = mock.Mock()
        thread, stop = start_reaper(store, interval=1.0)
        try:
            time.sleep(0.2)
            self.assertEqual(store.purge.call_count, 0)
            self.assertTrue(self.wait_for(lambda: store.purge.call_count == 1))
            time.sleep(0.2)
            self.assertEqual(store.purge.call_count, 1)
        finally:
            stop.set()
            thread.join(5)

    def test_it_is_a_daemon_and_has_a_name(self):
        thread, stop = start_reaper(mock.Mock(), interval=60)
        try:
            self.assertTrue(thread.daemon)
            self.assertEqual(thread.name, "session-reaper")
        finally:
            stop.set()
            thread.join(5)

    def test_an_error_in_one_round_does_not_end_it_and_is_logged_without_details(self):
        store = mock.Mock()
        store.purge.side_effect = [RuntimeError("TOPSECRET detail"), None, None, None]
        with self.assertLogs("paper_search.sessions", level="ERROR") as logs:
            thread, stop = start_reaper(store, interval=0.01)
            try:
                self.assertTrue(self.wait_for(lambda: store.purge.call_count >= 3))
            finally:
                stop.set()
                thread.join(5)
        self.assertNotIn("TOPSECRET", "".join(logs.output))
        self.assertIn("RuntimeError", "".join(logs.output))

    def test_the_default_interval(self):
        import inspect
        self.assertEqual(REAP_SECONDS, 30)
        self.assertEqual(inspect.signature(start_reaper).parameters["interval"].default, REAP_SECONDS)


if __name__ == "__main__":
    unittest.main()