import asyncio
import unittest

from paper_search.body_limit import TOO_LARGE, BodyLimitMiddleware


class Reading:
    """An app that reads the whole body, then answers 200."""
    async def __call__(self, scope, receive, send):
        while True:
            message = await receive()
            if message["type"] != "http.request" or not message.get("more_body"):
                break
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})


async def call(path, size, declare=True, limits=None, small=10):
    middleware = BodyLimitMiddleware(Reading(), small, path_limits=limits)
    headers = [(b"content-length", str(size).encode())] if declare else []
    chunks = [b"x" * size]
    sent = []

    async def receive():
        if not chunks:
            return {"type": "http.disconnect"}
        return {"type": "http.request", "body": chunks.pop(), "more_body": False}

    async def send(message):
        sent.append(message)

    await middleware({"type": "http", "path": path, "headers": headers}, receive, send)
    return sent[0]["status"]


def status(*args, **kwargs):
    return asyncio.run(call(*args, **kwargs))


LIMITS = {"/big": 100}


class PathLimitTests(unittest.TestCase):
    def test_a_listed_path_gets_its_own_bigger_limit(self):
        self.assertEqual(status("/big", 100, limits=LIMITS), 200)
        self.assertEqual(status("/big", 101, limits=LIMITS), 413)

    def test_other_paths_keep_the_small_limit(self):
        self.assertEqual(status("/other", 10, limits=LIMITS), 200)
        self.assertEqual(status("/other", 11, limits=LIMITS), 413)

    def test_only_an_exact_path_matches(self):
        for path in ("/big/x", "/bi", "/big/", "/BIG", "//big", "/big?x=1"):
            self.assertEqual(status(path, 11, limits=LIMITS), 413, path)

    def test_the_counting_limit_applies_without_a_length_header(self):
        self.assertEqual(status("/big", 100, declare=False, limits=LIMITS), 200)
        self.assertEqual(status("/big", 101, declare=False, limits=LIMITS), 413)
        self.assertEqual(status("/other", 11, declare=False, limits=LIMITS), 413)

    def test_a_limit_can_also_be_smaller(self):
        self.assertEqual(status("/small", 6, limits={"/small": 5}, small=50), 413)
        self.assertEqual(status("/other", 6, limits={"/small": 5}, small=50), 200)

    def test_no_limits_given_works_as_before(self):
        self.assertEqual(status("/x", 10), 200)
        self.assertEqual(status("/x", 11), 413)

    def test_a_scope_without_a_path_uses_the_default(self):
        async def run():
            middleware = BodyLimitMiddleware(Reading(), 10, path_limits=LIMITS)
            sent = []

            async def send(m):
                sent.append(m)

            async def receive():
                return {"type": "http.request", "body": b"", "more_body": False}
            await middleware({"type": "http", "headers": [(b"content-length", b"11")]}, receive, send)
            return sent[0]["status"]
        self.assertEqual(asyncio.run(run()), 413)

    def test_every_limit_must_be_a_positive_whole_number(self):
        for bad in (0, -1, 1.5, "5", None, True):
            with self.assertRaises(ValueError, msg=repr(bad)):
                BodyLimitMiddleware(Reading(), 10, path_limits={"/x": bad})
        with self.assertRaises(ValueError):
            BodyLimitMiddleware(Reading(), 0, path_limits={"/x": 5})

    def test_the_limits_are_copied(self):
        limits = {"/big": 100}
        middleware = BodyLimitMiddleware(Reading(), 10, path_limits=limits)
        limits["/big"] = 1
        self.assertEqual(middleware.path_limits, {"/big": 100})

    def test_the_refusal_is_the_usual_fixed_sentence(self):
        self.assertIn("too large", TOO_LARGE)


if __name__ == "__main__":
    unittest.main()