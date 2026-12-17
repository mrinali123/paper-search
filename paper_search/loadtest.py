"""Load test: how many searches per second can this server handle?

WHAT IT DOES
    Starts several worker threads. Each worker sends POST /search over and
    over for a fixed number of seconds, using one kept-open connection, and
    records the HTTP status and how long every reply took. At the end it
    prints requests per second, how many failed, and the slow-end timings
    (median, 95th and 99th percentile).

WHY THESE CHOICES
    * Only /search is tested. /search never calls Gemini, so a load test
      costs nothing and cannot use up the free answer allowance. /ask is
      deliberately left out: hammering it would spend real quota.
    * Standard library only (threading and http.client): no new dependency.
    * Percentiles, not just the average. An average hides the few slow
      replies that real users notice. p95 = 95 of every 100 replies were
      at least this fast.
    * By default it refuses any address except this computer. Sending
      heavy traffic to a server you do not own is abuse. To test your own
      deployed server, you must say so with --allow-remote.
    * The server's own rate limits would answer 429 almost at once and
      make the numbers meaningless. For a local test, start the server with
      --no-rate-limit (the server refuses that flag together with
      --allow-public, so it cannot be left on by accident in public).
      Replies other than 200 are counted as failures, and the status
      codes are listed, so a forgotten limit is obvious.

HONEST LIMITS
    The test program and the server run on the same machine and share its
    CPU, so the numbers describe THIS computer under THIS test, not the
    cloud machine. Quote them as "measured on my laptop, N workers".

Run (server already running with --no-rate-limit):
    python -m paper_search.loadtest --seconds 20 --workers 8
"""

import argparse
import http.client
import json
import threading
import time
from urllib.parse import urlsplit

LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")

# Plain topic questions. Different words each time so the server does real
# work instead of repeating one query.
QUERIES = [
    "BRCA1 mutation and breast cancer risk",
    "aspirin and cardiovascular disease",
    "vitamin D and bone health",
    "gene expression in tumor cells",
    "insulin resistance and type 2 diabetes",
    "statins and cholesterol levels",
    "influenza vaccine effectiveness",
    "antibiotic resistance in bacteria",
    "smoking and lung cancer",
    "obesity and inflammation",
    "mitochondria and aging",
    "stem cells and tissue repair",
    "HIV treatment and viral load",
    "blood pressure and kidney function",
    "autoimmune disease and T cells",
    "DNA methylation in cancer",
]


def percentile(sorted_values, p):
    """Nearest-rank percentile of an already sorted list (p from 0 to 100)."""
    if not sorted_values:
        return 0.0
    rank = max(1, -(-len(sorted_values) * p // 100))  # ceiling, at least 1
    return sorted_values[int(rank) - 1]


def summarize(results, seconds):
    """results is a list of (status, seconds_taken); status 0 means the
    connection itself failed. Returns a plain dict of the headline numbers."""
    statuses = {}
    for status, _ in results:
        statuses[status] = statuses.get(status, 0) + 1
    good = sorted(taken for status, taken in results if status == 200)
    total = len(results)
    ok = statuses.get(200, 0)
    return {
        "requests": total,
        "ok": ok,
        "failed": total - ok,
        "statuses": dict(sorted(statuses.items())),
        "per_second": ok / seconds if seconds > 0 else 0.0,
        "p50_ms": percentile(good, 50) * 1000,
        "p95_ms": percentile(good, 95) * 1000,
        "p99_ms": percentile(good, 99) * 1000,
        "max_ms": (good[-1] * 1000) if good else 0.0,
    }


def _worker(host, port, stop_at, offset, out, clock):
    """Send searches until stop_at, saving (status, seconds) for each."""
    conn = http.client.HTTPConnection(host, port, timeout=30)
    headers = {"Content-Type": "application/json"}
    n = offset
    while clock() < stop_at:
        body = json.dumps({"query": QUERIES[n % len(QUERIES)], "top_k": 10})
        n += 1
        started = clock()
        try:
            conn.request("POST", "/search", body, headers)
            reply = conn.getresponse()
            reply.read()  # must read it all so the connection can be reused
            out.append((reply.status, clock() - started))
        except (OSError, http.client.HTTPException):
            out.append((0, clock() - started))
            conn.close()  # the next request opens a fresh connection
            conn = http.client.HTTPConnection(host, port, timeout=30)
            time.sleep(0.05)  # a dead server should not be hammered in a tight loop
    conn.close()


def run_load(host, port, seconds, workers, clock=time.monotonic):
    """Run the test and return the summary dict."""
    stop_at = clock() + seconds
    per_worker = [[] for _ in range(workers)]
    threads = [
        threading.Thread(
            target=_worker,
            args=(host, port, stop_at, i, per_worker[i], clock),
            daemon=True,
        )
        for i in range(workers)
    ]
    began = clock()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = clock() - began
    everything = [item for part in per_worker for item in part]
    return summarize(everything, elapsed)


def parse_target(url, allow_remote):
    """Return (host, port) from a URL, or raise ValueError if not allowed."""
    parts = urlsplit(url)
    if parts.scheme != "http" or not parts.hostname:
        raise ValueError("Use a plain http address, like http://127.0.0.1:8000")
    if parts.hostname not in LOCAL_HOSTS and not allow_remote:
        raise ValueError(
            "That is not this computer. Only test a server you own, and "
            "add --allow-remote to confirm."
        )
    return parts.hostname, parts.port or 80


def _positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


def main(argv=None):
    ap = argparse.ArgumentParser(description="Load test for /search")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--seconds", type=_positive, default=20)
    ap.add_argument("--workers", type=_positive, default=8)
    ap.add_argument("--allow-remote", action="store_true")
    args = ap.parse_args(argv)
    if args.workers > 64 or args.seconds > 300:
        ap.error("keep it to 64 workers and 300 seconds")
    try:
        host, port = parse_target(args.url, args.allow_remote)
    except ValueError as problem:
        ap.error(str(problem))

    print(f"Sending searches to {host}:{port} for {args.seconds}s "
          f"with {args.workers} workers...")
    r = run_load(host, port, args.seconds, args.workers)
    print(f"Requests sent:      {r['requests']}")
    print(f"Succeeded (200):    {r['ok']}")
    print(f"Failed:             {r['failed']}   status counts: {r['statuses']}")
    print(f"Searches per second: {r['per_second']:.1f}")
    print(f"Reply time (ms):    median {r['p50_ms']:.0f}, "
          f"p95 {r['p95_ms']:.0f}, p99 {r['p99_ms']:.0f}, "
          f"slowest {r['max_ms']:.0f}")
    if r["statuses"].get(429):
        print("Some replies were 429: the server's rate limits are on. "
              "Restart it with --no-rate-limit for this test.")
    return 0 if r["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())