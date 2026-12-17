"""Step 28, piece 2: refuse request bodies that are too big, before the app reads them.

Why: a question is at most 1000 characters, so a body of several megabytes is never honest. Without a limit one
client could make the server hold a huge body in memory. This is plain ASGI code (no library) because the size must
be counted on the bytes that really arrive:

  * A request that DECLARES a size over the limit (Content-Length header) is refused at once, without reading it.
  * A request with no Content-Length (chunked upload) or a lying one is counted while it arrives. The moment the
    total passes the limit we stop feeding it to the app and answer 413 ourselves.
  * A Content-Length that is not a plain number, or that appears twice, is refused with 400.

How the 413 is sent: FastAPI turns any error raised while it reads the body into its own 400 response, so raising an
error from here would not work. Instead, once the limit is passed we tell the app the client went away (it then
fails by itself), throw away whatever the app tries to answer, and send our own 413 when the app is done.

The 413 body is a fixed sentence and never repeats anything the client sent.

Some routes legitimately take bigger bodies (uploading a file). path_limits={"/session/files": 2_000_000} gives an exact
path its own limit; every other path keeps max_bytes. Only an exact match counts ("/session/files/x" does not), so a
small route can never inherit a big limit by accident.
"""
import json

TOO_LARGE = "The request body is too large."
BAD_LENGTH = "The Content-Length header is not valid."


def _json_response(status, message):
    body = json.dumps({"error": message}).encode()
    start = {"type": "http.response.start", "status": status,
             "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]}
    return [start, {"type": "http.response.body", "body": body}]


class BodyLimitMiddleware:
    def __init__(self, app, max_bytes, path_limits=None):
        path_limits = dict(path_limits or {})
        for value in [max_bytes, *path_limits.values()]:
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError("every limit must be a positive whole number")
        self.app = app
        self.max_bytes = max_bytes
        self.path_limits = path_limits

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        limit = self.path_limits.get(scope.get("path"), self.max_bytes)
        lengths = [value for name, value in scope["headers"] if name == b"content-length"]
        if len(lengths) > 1 or any(not value.isdigit() for value in lengths):
            await self._reply(send, 400, BAD_LENGTH)
            return
        declared = int(lengths[0]) if lengths else None
        if declared is not None and declared > limit:
            await self._reply(send, 413, TOO_LARGE)
            return

        received = 0
        exceeded = False

        async def limited_receive():
            nonlocal received, exceeded
            if exceeded:
                return {"type": "http.disconnect"}
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    exceeded = True
                    return {"type": "http.disconnect"}
            return message

        async def guarded_send(message):
            if not exceeded:
                await send(message)

        await self.app(scope, limited_receive, guarded_send)
        if exceeded:
            await self._reply(send, 413, TOO_LARGE)

    @staticmethod
    async def _reply(send, status, message):
        for part in _json_response(status, message):
            await send(part)