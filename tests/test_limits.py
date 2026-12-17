import threading
import unittest

from paper_search.limits import ALL, Limits, RateLimiter, Rule, client_ip


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def scope(peer=("203.0.113.9", 4000), *forwarded):
    headers = [(b"x-forwarded-for", value.encode("latin-1")) for value in forwarded]
    return {"client": peer, "headers": headers}


class RuleTests(unittest.TestCase):
    def test_the_helpers_work_out_the_refill_time(self):
        self.assertEqual(Rule.per_minute(6), Rule(6, 10.0))
        self.assertEqual(Rule.per_hour(3), Rule(3, 1200.0))
        self.assertEqual(Rule.per_day(500), Rule(500, 172.8))

    def test_a_burst_can_be_different_from_the_count(self):
        self.assertEqual(Rule.per_minute(120, burst=40), Rule(40, 0.5))

    def test_bad_values_are_refused(self):
        for burst in (0, -1, 1.5, True, "3", None):
            with self.assertRaises(ValueError, msg=repr(burst)):
                Rule(burst, 1.0)
        for seconds in (0, -1, float("inf"), float("nan"), True, "1", None):
            with self.assertRaises(ValueError, msg=repr(seconds)):
                Rule(1, seconds)
        for count in (0, -2, 2.5, True):
            with self.assertRaises(ValueError, msg=repr(count)):
                Rule.per_minute(count)

    def test_a_rule_cannot_be_changed(self):
        with self.assertRaises(Exception):
            Rule(1, 1.0).burst = 99


class LimitsTests(unittest.TestCase):
    def test_the_defaults_are_sensible_rules(self):
        limits = Limits()
        for name in ("general", "search", "ask", "new_session", "index", "llm_minute", "llm_day"):
            self.assertIsInstance(getattr(limits, name), Rule, name)
        self.assertEqual(limits.trusted_proxy_hops, 0)

    def test_the_default_numbers_are_the_documented_ones(self):
        limits = Limits()
        self.assertEqual(limits.ask, Rule(3, 10.0))
        self.assertEqual(limits.new_session, Rule(3, 1200.0))
        self.assertEqual(limits.llm_day, Rule(500, 172.8))

    def test_one_visitor_cannot_use_up_more_than_the_whole_site_is_given(self):
        limits = Limits()
        self.assertLessEqual(limits.ask.burst, limits.llm_minute.burst)
        self.assertLessEqual(limits.llm_minute.burst, limits.llm_day.burst)

    def test_the_hop_count_is_checked(self):
        for bad in (-1, 6, 1.0, True, "1", None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                Limits(trusted_proxy_hops=bad)
        self.assertEqual(Limits(trusted_proxy_hops=2).trusted_proxy_hops, 2)


class TokenBucketTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.limiter = RateLimiter(clock=self.clock)
        self.rule = Rule(3, 10.0)

    def take(self, who="a", what="ask"):
        return self.limiter.take(what, who, self.rule)

    def test_a_burst_goes_through_and_then_it_is_refused(self):
        self.assertEqual([self.take() for _ in range(3)], [0.0, 0.0, 0.0])
        self.assertGreater(self.take(), 0)

    def test_the_wait_is_the_time_until_the_next_token(self):
        for _ in range(3):
            self.take()
        self.assertAlmostEqual(self.take(), 10.0)
        self.clock.advance(4)
        self.assertAlmostEqual(self.take(), 6.0)

    def test_a_refused_request_uses_nothing_up(self):
        for _ in range(3):
            self.take()
        for _ in range(50):
            self.take()                                     # a flood of refused requests...
        self.clock.advance(10)
        self.assertEqual(self.take(), 0.0)                  # ...still earns a token back on time
        self.assertGreater(self.take(), 0)

    def test_tokens_come_back_one_at_a_time(self):
        for _ in range(3):
            self.take()
        self.clock.advance(10)
        self.assertEqual(self.take(), 0.0)
        self.assertGreater(self.take(), 0)
        self.clock.advance(20)
        self.assertEqual([self.take() for _ in range(2)], [0.0, 0.0])
        self.assertGreater(self.take(), 0)

    def test_a_long_rest_never_fills_it_past_the_burst(self):
        for _ in range(3):
            self.take()
        self.clock.advance(100000)
        self.assertEqual([self.take() for _ in range(3)], [0.0, 0.0, 0.0])
        self.assertGreater(self.take(), 0)

    def test_visitors_do_not_affect_each_other(self):
        for _ in range(3):
            self.take("a")
        self.assertGreater(self.take("a"), 0)
        self.assertEqual(self.take("b"), 0.0)

    def test_different_limits_for_the_same_visitor_are_separate(self):
        for _ in range(3):
            self.take(what="ask")
        self.assertGreater(self.take(what="ask"), 0)
        self.assertEqual(self.take(what="search"), 0.0)

    def test_a_clock_that_goes_backwards_gives_nothing_extra_and_takes_nothing_away(self):
        self.take()                                         # 2 tokens are left
        self.clock.advance(-500)
        self.assertEqual([self.take() for _ in range(2)], [0.0, 0.0])
        self.assertGreater(self.take(), 0)

    def test_half_a_token_is_not_enough(self):
        for _ in range(3):
            self.take()
        self.clock.advance(5)
        self.assertGreater(self.take(), 0)
        self.clock.advance(5)
        self.assertEqual(self.take(), 0.0)

    def test_taking_a_token_waits_for_the_lock(self):
        done = threading.Event()
        worker = threading.Thread(target=lambda: (self.take(), done.set()))
        with self.limiter._lock:
            worker.start()
            self.assertFalse(done.wait(0.3))                # blocked while somebody else holds the lock
        worker.join(2)
        self.assertTrue(done.is_set())

    def test_everybody_together_uses_one_bucket(self):
        rule = Rule(2, 60.0)
        self.assertEqual(self.limiter.take("llm", ALL, rule), 0.0)
        self.assertEqual(self.limiter.take("llm", ALL, rule), 0.0)
        self.assertGreater(self.limiter.take("llm", ALL, rule), 0)

    def test_the_number_allowed_is_exact_even_with_many_threads(self):
        limiter = RateLimiter(clock=self.clock)             # the clock stands still, so nothing refills
        allowed = []

        def worker():
            for _ in range(250):
                if limiter.take("ask", "a", Rule(100, 10.0)) == 0.0:
                    allowed.append(1)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(len(allowed), 100)


class MemoryTests(unittest.TestCase):
    def test_the_number_of_buckets_stays_bounded(self):
        limiter = RateLimiter(clock=Clock(), max_keys=5)
        for number in range(100):
            limiter.take("ask", f"v{number}", Rule(1, 10.0))
        self.assertEqual(limiter.size(), 5)

    def test_the_one_used_longest_ago_is_dropped_first(self):
        clock = Clock()
        limiter = RateLimiter(clock=clock, max_keys=3)
        rule = Rule(1, 1000.0)
        for who in ("a", "b", "c"):
            limiter.take("ask", who, rule)
        limiter.take("ask", "a", rule)                      # "a" was used again, so "b" is now the oldest
        limiter.take("ask", "d", rule)                      # makes room by dropping "b"
        self.assertGreater(limiter.take("ask", "a", rule), 0)       # "a" kept its (empty) bucket
        self.assertEqual(limiter.take("ask", "b", rule), 0.0)       # "b" was forgotten, so it starts full

    def test_bad_sizes_are_refused(self):
        for bad in (0, -1, 2.5, True, None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                RateLimiter(max_keys=bad)


class ClientAddressTests(unittest.TestCase):
    def test_without_a_proxy_it_is_the_address_that_connected(self):
        self.assertEqual(client_ip(scope()), "203.0.113.9")

    def test_without_trusted_proxies_the_header_is_never_believed(self):
        self.assertEqual(client_ip(scope(("203.0.113.9", 1), "1.2.3.4")), "203.0.113.9")

    def test_with_one_proxy_the_entry_it_added_is_used(self):
        self.assertEqual(client_ip(scope(("10.0.0.1", 1), "198.51.100.7"), 1), "198.51.100.7")

    def test_what_the_visitor_wrote_themselves_is_ignored(self):
        # the visitor sent "1.2.3.4"; our proxy then appended the real address on the right
        self.assertEqual(client_ip(scope(("10.0.0.1", 1), "1.2.3.4, 198.51.100.7"), 1), "198.51.100.7")

    def test_two_proxies_count_from_the_right(self):
        self.assertEqual(client_ip(scope(("10.0.0.1", 1), "6.6.6.6, 198.51.100.7, 10.0.0.2"), 2), "198.51.100.7")

    def test_the_header_may_be_split_over_several_lines(self):
        self.assertEqual(client_ip(scope(("10.0.0.1", 1), "6.6.6.6", "198.51.100.7"), 1), "198.51.100.7")

    def test_too_few_entries_falls_back_to_the_connecting_address(self):
        self.assertEqual(client_ip(scope(("10.0.0.1", 1), "198.51.100.7"), 2), "10.0.0.1")
        self.assertEqual(client_ip(scope(("10.0.0.1", 1)), 1), "10.0.0.1")

    def test_an_entry_that_is_not_an_address_falls_back_and_is_never_used_as_a_key(self):
        self.assertEqual(client_ip(scope(("10.0.0.1", 1), "not-an-address"), 1), "10.0.0.1")
        self.assertEqual(client_ip(scope(("10.0.0.1", 1), "6.6.6.6, <script>"), 1), "10.0.0.1")
        self.assertEqual(client_ip(scope(("10.0.0.1", 1), "6.6.6.6, , "), 1), "6.6.6.6")

    def test_ipv6_visitors_are_counted_by_their_64_block(self):
        one = client_ip(scope(("2001:db8:1:2:aaaa:bbbb:cccc:dddd", 1)))
        two = client_ip(scope(("2001:db8:1:2:1111:2222:3333:4444", 1)))
        other = client_ip(scope(("2001:db8:1:3::1", 1)))
        self.assertEqual(one, two)
        self.assertEqual(one, "2001:db8:1:2::/64")
        self.assertNotEqual(one, other)

    def test_ipv6_in_the_header_is_grouped_too(self):
        self.assertEqual(client_ip(scope(("10.0.0.1", 1), "2001:db8:1:2:9::9"), 1), "2001:db8:1:2::/64")

    def test_an_ipv4_address_written_in_ipv6_is_the_ipv4_address(self):
        self.assertEqual(client_ip(scope(("::ffff:203.0.113.9", 1))), "203.0.113.9")

    def test_a_peer_that_is_not_an_address_is_kept_as_text(self):
        self.assertEqual(client_ip(scope(("testclient", 1))), "testclient")

    def test_no_peer_at_all_is_one_shared_key(self):
        self.assertEqual(client_ip({"client": None, "headers": []}), "unknown")
        self.assertEqual(client_ip({}), "unknown")


if __name__ == "__main__":
    unittest.main()