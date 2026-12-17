"""Step 32, piece 1: rate limits. Decide who has asked too often, and how long they must wait.

Why this exists: once the server is online, anyone can call it. /ask and /session/ask spend the free Gemini quota,
POST /session takes one of only 10 session slots, and indexing is slow. Without limits one person (or one script)
can use everything up for everybody else. This file holds the logic only. It does not know about web requests;
api.py (piece 3) asks it "may this visitor do this now?".

The method is a TOKEN BUCKET, the usual way to do this:
    * A bucket holds up to `burst` tokens. It starts full.
    * Every request takes one token. If the bucket is empty the request is refused.
    * One token drops back in every `refill_seconds`, until the bucket is full again.
  So a visitor can do a short burst (up to `burst` at once), but over a longer time no more than the refill rate
  allows. It needs only two numbers per visitor (tokens, last time), so memory stays small however long it runs.

Who is "a visitor"? The network address the request came from (client_ip below). That is a weak identity: a person
can change address, and many people can share one (a university). So these limits stop accidents and lazy abuse,
NOT a determined attacker with many addresses. Say so honestly in the README.

Behind a proxy (Render, a load balancer) the connecting address is the proxy's, the same for everybody, and the real
visitor is in the X-Forwarded-For header. That header can be forged by the visitor, so it is only believed in one
exact way: `trusted_proxy_hops` says how many proxies of OURS sit in front, and we read the entry that the LAST of
them added (counting from the right). Whatever the visitor wrote sits to the left of it and is ignored. With 0 hops
(the default, and right for running on your own computer) the header is never read at all.

IPv6 note: one visitor usually owns a whole /64 block (about 18 quintillion addresses) and could rotate through them,
so every IPv6 address is reduced to its /64 block before it is used as the key.

Memory: at most `max_keys` buckets are kept. If more arrive, the one used longest ago is dropped (that visitor then
simply gets a fresh full bucket).
"""
import ipaddress
import math
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass

EPSILON = 1e-9
ALL = "all"             # the key for limits that count everybody together


@dataclass(frozen=True)
class Rule:
    """A bucket of `burst` tokens; one token comes back every `refill_seconds`."""
    burst: int
    refill_seconds: float

    def __post_init__(self):
        if not isinstance(self.burst, int) or isinstance(self.burst, bool) or self.burst < 1:
            raise ValueError("burst must be a whole number of at least 1")
        if isinstance(self.refill_seconds, bool) or not isinstance(self.refill_seconds, (int, float)) \
                or not math.isfinite(self.refill_seconds) or self.refill_seconds <= 0:
            raise ValueError("refill_seconds must be a number above 0")

    @classmethod
    def _per(cls, seconds, count, burst):
        if not isinstance(count, int) or isinstance(count, bool) or count < 1:
            raise ValueError("the count must be a whole number of at least 1")
        return cls(count if burst is None else burst, seconds / count)

    @classmethod
    def per_minute(cls, count, burst=None):
        return cls._per(60, count, burst)

    @classmethod
    def per_hour(cls, count, burst=None):
        return cls._per(3600, count, burst)

    @classmethod
    def per_day(cls, count, burst=None):
        return cls._per(86400, count, burst)


@dataclass(frozen=True)
class Limits:
    """Every limit in one place. The first five count each visitor on their own; the last two count everybody together.

    Defaults are for a small free demo and are meant to be tuned. The two llm_ limits protect the free Gemini quota:
    check the real numbers for your key in Google AI Studio and keep these below them."""
    general: Rule = Rule.per_minute(120, burst=40)      # any request at all (the page and its files count too)
    search: Rule = Rule.per_minute(30, burst=10)        # /search: cheap, but not free
    ask: Rule = Rule.per_minute(6, burst=3)             # a question that really calls Gemini
    new_session: Rule = Rule.per_hour(3)                # POST /session: only 10 session slots exist
    index: Rule = Rule.per_hour(6, burst=3)             # /session/index: slow and memory hungry
    llm_minute: Rule = Rule.per_minute(10)              # all visitors together, calls to Gemini per minute
    llm_day: Rule = Rule.per_day(500)                   # all visitors together, calls to Gemini per day
    trusted_proxy_hops: int = 0

    def __post_init__(self):
        if not isinstance(self.trusted_proxy_hops, int) or isinstance(self.trusted_proxy_hops, bool) \
                or not 0 <= self.trusted_proxy_hops <= 5:
            raise ValueError("trusted_proxy_hops must be a whole number from 0 to 5")


class RateLimiter:
    """Many token buckets, found by (what, who). Safe to use from several threads at once."""

    def __init__(self, clock=time.monotonic, max_keys=10_000):
        if not isinstance(max_keys, int) or isinstance(max_keys, bool) or max_keys < 1:
            raise ValueError("max_keys must be a whole number of at least 1")
        self._clock = clock
        self._max_keys = max_keys
        self._buckets = OrderedDict()           # (what, who) -> [tokens, time of last update]
        self._lock = threading.Lock()

    def take(self, what, who, rule):
        """Try to use one token. Returns 0.0 if the request may go ahead, otherwise the seconds to wait.

        A refused request uses nothing up, so retrying after the wait always works."""
        key = (what, who)
        with self._lock:
            now = self._clock()
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = [float(rule.burst), now]
                self._buckets[key] = bucket
                while len(self._buckets) > self._max_keys:
                    self._buckets.popitem(last=False)
            else:
                self._buckets.move_to_end(key)
                earned = max(0.0, now - bucket[1]) / rule.refill_seconds
                bucket[0] = min(float(rule.burst), bucket[0] + earned)
                bucket[1] = now
            if bucket[0] >= 1.0 - EPSILON:
                bucket[0] -= 1.0
                return 0.0
            return (1.0 - bucket[0]) * rule.refill_seconds

    def size(self):
        with self._lock:
            return len(self._buckets)


def _group(address):
    """The key for one parsed address: IPv4 as it is, IPv6 reduced to its /64 block."""
    if isinstance(address, ipaddress.IPv6Address):
        if address.ipv4_mapped is not None:
            return str(address.ipv4_mapped)
        return str(ipaddress.ip_network(f"{address}/64", strict=False))
    return str(address)


def _parse(text):
    try:
        return ipaddress.ip_address(text.strip())
    except ValueError:
        return None


def client_ip(scope, trusted_proxy_hops=0):
    """Who sent this request? The key to count it under (see the top of this file for the rules).

    scope is the ASGI request scope: scope["client"] is (address, port) of whoever connected to us."""
    peer = scope.get("client")
    host = str(peer[0]) if peer and peer[0] else "unknown"
    if trusted_proxy_hops > 0:
        entries = []
        for name, value in scope.get("headers", []):
            if name == b"x-forwarded-for":
                entries.extend(part.strip() for part in value.decode("latin-1").split(","))
        entries = [entry for entry in entries if entry]
        if len(entries) >= trusted_proxy_hops:
            parsed = _parse(entries[-trusted_proxy_hops])
            if parsed is not None:
                return _group(parsed)
    parsed = _parse(host)
    return _group(parsed) if parsed is not None else host