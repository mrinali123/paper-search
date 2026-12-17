import unittest

from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from paper_search.limits import Limits, RateLimiter, Rule
from paper_search.rate_limit import RateLimitMiddleware, check_llm, refusal, wait_text


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def scope(forwarded=None):
    headers = [(b"x-forwarded-for", forwarded.encode())] if forwarded else []
    return {"client": ("203.0.113.9", 1), "headers": headers}


class WaitTextTests(unittest.TestCase):
    def test_it_rounds_up_and_is_never_zero(self):
        self.assertEqual(wait_text(0.2), "1 second")
        self.assertEqual(wait_text(1), "1 second")
        self.assertEqual(wait_text(1.01), "2 seconds")
        self.assertEqual(wait_text(119), "119 seconds")
        self.assertEqual(wait_text(120), "2 minutes")
        self.assertEqual(wait_text(121), "3 minutes")
        self.assertEqual(wait_text(1200), "20 minutes")


class RefusalTests(unittest.TestCase):
    def test_the_answer_says_how_long_to_wait_and_is_not_kept_by_caches(self):
        response = refusal(429, "Too many requests.", 7.2)
        self.assertEqual(response.status_code, 429)
        self.assertEqual(response.headers["retry-after"], "8")
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertEqual(response.body, b'{"error":"Too many requests. Try again in 8 seconds."}')


class CheckLlmTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.limiter = RateLimiter(clock=self.clock)
        self.limits = Limits(ask=Rule(2, 60.0), llm_minute=Rule(3, 60.0), llm_day=Rule(4, 3600.0), trusted_proxy_hops=1)

    def check(self, visitor="198.51.100.1"):
        return check_llm(self.limiter, self.limits, scope(visitor))

    def test_the_first_calls_go_ahead(self):
        self.assertIsNone(self.check())
        self.assertIsNone(self.check())

    def test_a_visitor_over_their_own_limit_gets_429(self):
        self.check()
        self.check()
        response = self.check()
        self.assertEqual(response.status_code, 429)
        self.assertIn(b"You are asking too quickly. Try again in", response.body)
        self.assertEqual(response.headers["retry-after"], "60")

    def test_another_visitor_is_not_affected(self):
        for _ in range(5):
            self.check("198.51.100.1")
        self.assertIsNone(self.check("198.51.100.2"))

    def test_when_the_whole_site_is_busy_it_is_503_not_the_visitors_fault(self):
        self.check("198.51.100.1")
        self.check("198.51.100.1")
        self.check("198.51.100.2")                          # three calls in the minute: the site limit
        response = self.check("198.51.100.2")
        self.assertEqual(response.status_code, 503)
        self.assertIn(b"busy right now", response.body)

    def test_a_visitor_over_their_limit_cannot_use_up_the_sites_allowance(self):
        for _ in range(50):
            self.check("198.51.100.1")                      # hammering: only the first two reach the shared limits
        self.assertIsNone(self.check("198.51.100.2"))       # one shared token is still left
        self.assertEqual(self.check("198.51.100.3").status_code, 503)

    def test_the_daily_allowance_has_its_own_message(self):
        limits = Limits(ask=Rule(10, 1.0), llm_minute=Rule(10, 1.0), llm_day=Rule(2, 3600.0))
        for _ in range(2):
            self.assertIsNone(check_llm(self.limiter, limits, scope()))
        response = check_llm(self.limiter, limits, scope())
        self.assertEqual(response.status_code, 503)
        self.assertIn(b"Searching still works", response.body)
        self.assertEqual(response.headers["retry-after"], "3600")

    def test_it_works_again_after_the_wait(self):
        self.check()
        self.check()
        self.assertIsNotNone(self.check())
        self.clock.now += 60
        self.assertIsNone(self.check())

    def test_the_visitors_forged_header_does_not_help_them(self):
        for _ in range(2):
            check_llm(self.limiter, self.limits, scope("9.9.9.9, 198.51.100.1"))
        self.assertEqual(check_llm(self.limiter, self.limits, scope("8.8.8.8, 198.51.100.1")).status_code, 429)


def build(limits, clock=None):
    app = Starlette(routes=[Route(path, lambda request: PlainTextResponse("ok"), methods=["GET", "POST"])
                            for path in ("/", "/health", "/search", "/session", "/session/index", "/other")])
    limiter = RateLimiter(clock=clock or Clock())
    app.add_middleware(RateLimitMiddleware, limiter=limiter, limits=limits)
    return TestClient(app), limiter


class MiddlewareTests(unittest.TestCase):
    def test_any_request_counts_against_the_general_limit(self):
        client, _ = build(Limits(general=Rule(3, 60.0)))
        self.assertEqual([client.get(path).status_code for path in ("/", "/health", "/other", "/")], [200, 200, 200, 429])

    def test_a_refusal_says_how_long_to_wait(self):
        client, _ = build(Limits(general=Rule(1, 60.0)))
        client.get("/")
        response = client.get("/")
        self.assertEqual(response.status_code, 429)
        self.assertEqual(response.headers["retry-after"], "60")
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertEqual(response.json(), {"error": "Too many requests. Try again in 60 seconds."})

    def test_the_expensive_routes_have_their_own_limit_too(self):
        client, _ = build(Limits(search=Rule(2, 60.0), new_session=Rule(1, 3600.0), index=Rule(1, 3600.0)))
        self.assertEqual([client.post("/search").status_code for _ in range(3)], [200, 200, 429])
        self.assertEqual([client.post("/session").status_code for _ in range(2)], [200, 429])
        self.assertEqual([client.post("/session/index").status_code for _ in range(2)], [200, 429])

    def test_the_route_limit_belongs_to_that_method_and_path_only(self):
        client, _ = build(Limits(search=Rule(1, 3600.0)))
        client.post("/search")
        self.assertEqual(client.post("/search").status_code, 429)
        self.assertEqual(client.get("/search").status_code, 200)            # a GET is not the search
        self.assertEqual(client.post("/other").status_code, 200)

    def test_one_visitor_going_too_fast_does_not_block_another(self):
        client, _ = build(Limits(general=Rule(1, 3600.0), trusted_proxy_hops=1))
        self.assertEqual(client.get("/", headers={"X-Forwarded-For": "198.51.100.1"}).status_code, 200)
        self.assertEqual(client.get("/", headers={"X-Forwarded-For": "198.51.100.1"}).status_code, 429)
        self.assertEqual(client.get("/", headers={"X-Forwarded-For": "198.51.100.2"}).status_code, 200)

    def test_a_refused_request_never_reaches_the_app(self):
        calls = []
        app = Starlette(routes=[Route("/", lambda request: (calls.append(1), PlainTextResponse("ok"))[1])])
        app.add_middleware(RateLimitMiddleware, limiter=RateLimiter(clock=Clock()), limits=Limits(general=Rule(1, 60.0)))
        client = TestClient(app)
        client.get("/")
        client.get("/")
        self.assertEqual(len(calls), 1)

    def test_nothing_the_visitor_sent_is_repeated_in_the_refusal(self):
        client, _ = build(Limits(general=Rule(1, 60.0)))
        client.get("/")
        body = client.get("/?secret=abc", headers={"User-Agent": "sneaky", "Authorization": "Bearer tok"}).text
        for word in ("secret", "abc", "sneaky", "tok"):
            self.assertNotIn(word, body)

    def test_things_that_are_not_requests_pass_through(self):
        events = []

        async def app(scope, receive, send):
            events.append(scope["type"])

        import asyncio
        middleware = RateLimitMiddleware(app, RateLimiter(clock=Clock()), Limits(general=Rule(1, 60.0)))
        for _ in range(3):
            asyncio.run(middleware({"type": "lifespan"}, None, None))
        self.assertEqual(events, ["lifespan"] * 3)


if __name__ == "__main__":
    unittest.main()