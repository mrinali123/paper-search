import threading
import unittest

from paper_search.answer_cache import AnswerCache, cache_key, cacheable


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


ANSWER = {"question": "Q?", "answer": "Aspirin lowers PGE2 [1].", "refused": False, "truncated": False,
          "sent_to": "Google Gemini", "sources": [{"number": 1, "doc_id": "d1", "title": "Aspirin"}]}


class KeyTests(unittest.TestCase):
    def test_case_and_spacing_do_not_matter(self):
        self.assertEqual(cache_key("Does  Vitamin D work?", 5), cache_key(" does vitamin d WORK? ", 5))

    def test_a_different_question_or_passage_count_is_a_different_key(self):
        self.assertNotEqual(cache_key("a?", 5), cache_key("b?", 5))
        self.assertNotEqual(cache_key("a?", 5), cache_key("a?", 6))

    def test_the_key_can_be_used_in_a_dictionary(self):
        self.assertEqual({cache_key("a", 1): 1}[cache_key("A", 1)], 1)


class CacheableTests(unittest.TestCase):
    def test_a_complete_answer_from_gemini_is_worth_saving(self):
        self.assertTrue(cacheable(ANSWER))

    def test_nothing_else_is(self):
        for change in ({"sent_to": None}, {"truncated": True}, {"answer": ""}):
            self.assertFalse(cacheable({**ANSWER, **change}), change)
        self.assertFalse(cacheable({}))


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.cache = AnswerCache(max_entries=3, ttl_seconds=60, clock=self.clock)
        self.key = cache_key("q", 5)

    def test_nothing_saved_is_a_miss(self):
        self.assertIsNone(self.cache.get(self.key))

    def test_what_was_saved_comes_back(self):
        self.cache.put(self.key, ANSWER)
        self.assertEqual(self.cache.get(self.key), ANSWER)

    def test_it_comes_back_as_a_copy_so_it_cannot_be_changed_from_outside(self):
        mine = {**ANSWER, "sources": [{"number": 1}]}
        self.cache.put(self.key, mine)
        mine["sources"].append("tampered")                  # changing what I put in...
        first = self.cache.get(self.key)
        first["sources"].append("tampered too")             # ...or what I got out...
        first["answer"] = "changed"
        again = self.cache.get(self.key)
        self.assertEqual(again["sources"], [{"number": 1}])      # ...changes nothing that is saved
        self.assertEqual(again["answer"], ANSWER["answer"])

    def test_an_answer_expires_after_its_time(self):
        self.cache.put(self.key, ANSWER)
        self.clock.now += 59.9
        self.assertIsNotNone(self.cache.get(self.key))
        self.clock.now += 0.1
        self.assertIsNone(self.cache.get(self.key))

    def test_using_an_answer_does_not_make_it_live_longer(self):
        self.cache.put(self.key, ANSWER)
        for _ in range(5):
            self.clock.now += 12
            self.cache.get(self.key)
        self.assertIsNone(self.cache.get(self.key))         # 60 seconds after it was saved

    def test_saving_again_replaces_the_answer_and_restarts_its_time(self):
        self.cache.put(self.key, ANSWER)
        self.clock.now += 50
        self.cache.put(self.key, {**ANSWER, "answer": "newer"})
        self.clock.now += 50
        self.assertEqual(self.cache.get(self.key)["answer"], "newer")
        self.assertEqual(self.cache.stats()["entries"], 1)

    def test_when_full_the_one_used_longest_ago_goes(self):
        for name in "abc":
            self.cache.put(cache_key(name, 1), {**ANSWER, "answer": name})
        self.cache.get(cache_key("a", 1))                   # "a" is used again, so "b" is the oldest
        self.cache.put(cache_key("d", 1), {**ANSWER, "answer": "d"})
        self.assertIsNone(self.cache.get(cache_key("b", 1)))
        for name in "acd":
            self.assertEqual(self.cache.get(cache_key(name, 1))["answer"], name)
        self.assertEqual(self.cache.stats()["entries"], 3)

    def test_the_counts(self):
        self.cache.get(self.key)
        self.cache.put(self.key, ANSWER)
        self.cache.get(self.key)
        self.cache.get(self.key)
        self.assertEqual(self.cache.stats(), {"entries": 1, "hits": 2, "misses": 1})

    def test_an_expired_answer_counts_as_a_miss_and_is_removed(self):
        self.cache.put(self.key, ANSWER)
        self.clock.now += 61
        self.cache.get(self.key)
        self.assertEqual(self.cache.stats(), {"entries": 0, "hits": 0, "misses": 1})

    def test_many_threads_never_break_it(self):
        cache = AnswerCache(max_entries=10, ttl_seconds=60, clock=self.clock)
        errors = []

        def worker(number):
            try:
                for step in range(300):
                    key = cache_key(f"q{(number + step) % 25}", 5)
                    if cache.get(key) is None:
                        cache.put(key, {**ANSWER, "answer": key[0]})
            except Exception as e:                          # pragma: no cover - only on failure
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        self.assertLessEqual(cache.stats()["entries"], 10)

    def test_taking_an_answer_waits_for_the_lock(self):
        done = threading.Event()
        worker = threading.Thread(target=lambda: (self.cache.get(self.key), done.set()))
        with self.cache._lock:
            worker.start()
            self.assertFalse(done.wait(0.3))
        worker.join(2)
        self.assertTrue(done.is_set())


class SettingsTests(unittest.TestCase):
    def test_bad_settings_are_refused(self):
        for bad in (0, -1, 2.5, True, None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                AnswerCache(max_entries=bad)
        for bad in (0, -5, float("inf"), float("nan"), True, "60", None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                AnswerCache(ttl_seconds=bad)

    def test_the_defaults(self):
        cache = AnswerCache()
        self.assertEqual((cache._max_entries, cache._ttl), (200, 86400))


if __name__ == "__main__":
    unittest.main()