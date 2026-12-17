"""Step 32, piece 3a: put the rate limits (limits.py) in front of the web requests.

Two places use the limits, for a reason:

  1. EVERY request passes through RateLimitMiddleware first, before its body is read or any work is done:
         * the visitor's "general" limit (any request at all, the page files included),
         * plus the limit of the route, for the three expensive ones: /search, POST /session, POST /session/index.
     A request over a limit is answered 429 with a Retry-After header and the number of seconds to wait.

  2. A question that calls Gemini (/ask and /session/ask) is checked by check_llm(), called from inside those routes,
     and not here. Why: a saved answer from the cache costs no Gemini call, so it must not use up the allowance. The
     route can only know that after it looked in the cache. check_llm() takes, in this order:
         the visitor's own "ask" limit  ->  everybody's per-minute limit  ->  everybody's per-day limit.
     The visitor's own limit goes FIRST on purpose: a visitor who is already over their limit is turned away before
     they can touch the shared limits, so one person cannot use up the whole site's allowance by hammering.
     429 = "you are going too fast". 503 = "the whole site has used its Gemini allowance" (not the visitor's fault).

Every refusal is a fixed sentence plus a number of seconds. It never repeats anything the visitor sent. Refusals
carry Cache-Control: no-store so a browser or proxy does not keep them.
"""
import math

from starlette.responses import JSONResponse

from paper_search.limits import ALL, client_ip

# which route (method, path) also has a limit of its own, besides "general": the name of the field in Limits
ROUTE_LIMITS = {
    ("POST", "/search"): "search",
    ("POST", "/session"): "new_session",
    ("POST", "/session/index"): "index",
}


def wait_text(seconds):
    """'5 seconds', '1 second', '3 minutes': always rounded UP, never 0."""
    seconds = max(1, math.ceil(seconds))
    if seconds < 120:
        return f"{seconds} second" + ("" if seconds == 1 else "s")
    return f"{math.ceil(seconds / 60)} minutes"


def refusal(status, sentence, wait):
    """The answer for a refused request: `sentence` plus how long to wait, and the Retry-After header."""
    return JSONResponse(status_code=status, content={"error": f"{sentence} Try again in {wait_text(wait)}."},
                        headers={"Retry-After": str(max(1, math.ceil(wait))), "Cache-Control": "no-store"})


def check_llm(limiter, limits, scope):
    """None if a call to Gemini may go ahead now, otherwise the refusal to send back (see the top of this file)."""
    who = client_ip(scope, limits.trusted_proxy_hops)
    wait = limiter.take("ask", who, limits.ask)
    if wait > 0:
        return refusal(429, "You are asking too quickly.", wait)
    wait = limiter.take("llm_minute", ALL, limits.llm_minute)
    if wait > 0:
        return refusal(503, "The answer service is busy right now.", wait)
    wait = limiter.take("llm_day", ALL, limits.llm_day)
    if wait > 0:
        return refusal(503, "The free allowance for written answers is used up for now. Searching still works.", wait)
    return None


class RateLimitMiddleware:
    def __init__(self, app, limiter, limits):
        self.app = app
        self.limiter = limiter
        self.limits = limits

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        who = client_ip(scope, self.limits.trusted_proxy_hops)
        names = ["general"]
        specific = ROUTE_LIMITS.get((scope.get("method"), scope.get("path")))
        if specific is not None:
            names.append(specific)
        for name in names:
            wait = self.limiter.take(name, who, getattr(self.limits, name))
            if wait > 0:
                await refusal(429, "Too many requests.", wait)(scope, receive, send)
                return
        await self.app(scope, receive, send)