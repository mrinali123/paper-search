"""Step 28, piece 2: start the web API on your own computer.

Run from the project root (needs the dataset, the model and your GEMINI_API_KEY in .env, see earlier steps):
    python -m paper_search.serve
    python -m paper_search.serve --port 9000
    python -m paper_search.serve --docs          (turns on the interactive /docs page, for you while developing)
    python -m paper_search.serve --uploads       (turns on private per-visitor uploads, see below)
    python -m paper_search.serve --no-ui         (API only: no web page)
    python -m paper_search.serve --llm-per-day 300 --llm-per-minute 8   (the whole site's Gemini allowance, see below)
    python -m paper_search.serve --trusted-proxy-hops 1   (only when a proxy of yours sits in front, see limits.py)
    python -m paper_search.serve --no-rate-limit  (this computer only, e.g. for a load test) / --no-cache

Open the web page at http://127.0.0.1:8000/ once it says "Ready" (the page is served by ui.py from the files in
paper_search/web/, read once at start-up; a missing or broken page file stops the start with a clear message).

What happens, in this order (so a mistake fails in a moment, before the slow part):
    1. the options and the key are checked,
    2. the SciFact papers, the search index and the model are loaded ONCE (this takes a little while),
    3. the server starts and prints its address. Stop it with Ctrl+C.

Safety defaults:
    * It listens on 127.0.0.1 only, so only this computer can reach it. Any other address (for example 0.0.0.0, which
      means "everyone on the network") is refused unless you add --allow-public.
    * Rate limits are ON (limits.py, rate_limit.py): each visitor is limited per address, and the whole site together
      is limited in Gemini calls per minute and per day (--llm-per-minute, --llm-per-day; keep them BELOW your real
      free quota, which you can read in Google AI Studio). --no-rate-limit turns them off and is refused together
      with --allow-public. Behind a proxy every visitor looks the same unless you give --trusted-proxy-hops.
      uvicorn's own habit of believing X-Forwarded-For from 127.0.0.1 is switched off (proxy_headers=False below), so
      the ONLY code that reads that header is limits.client_ip, with the exact rules written there.
    * Answers to public questions are cached for 24 hours (answer_cache.py): a repeated question costs no Gemini call.
      Answers about a visitor's own files are never cached. --no-cache turns it off.
    * The interactive docs are off unless you pass --docs.
    * Private uploads are off unless you pass --uploads. When on, each visitor gets a session of their own (api.py):
      their files and index live only in memory, are never written to disk, and are deleted after 15 idle minutes
      (60 in all) or when the visitor ends the session. A timer here removes expired sessions every 30 seconds. At most
      10 sessions exist at once. When a visitor asks a question, the best passages of THEIR files are sent to Google
      Gemini; a page must tell the visitor so. The server holds a second copy of the embedding model for this.
"""
import argparse
import sys
from pathlib import Path

from paper_search.answer_cache import AnswerCache
from paper_search.api import UploadSupport, create_app
from paper_search.data import DatasetError, load_split
from paper_search.download_model import MODEL_DIR
from paper_search.embed_corpus import CACHE_DIR
from paper_search.embedder import Embedder, ModelNotFoundError
from paper_search.limits import Limits, Rule
from paper_search.llm import LlmError, make_client
from paper_search.search_cli import DEFAULT_ENGINE, ENGINES, build_engine
from paper_search.sessions import SessionStore, start_reaper
from paper_search.ui import UiError, add_ui_routes, load_pages

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "data" / "scifact"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")


def _port(text):
    try:
        port = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError("the port must be a whole number") from None
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("the port must be from 1 to 65535")
    return port


def _positive(text):
    try:
        number = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError("this must be a whole number") from None
    if number < 1:
        raise argparse.ArgumentTypeError("this must be at least 1")
    return number


def _hops(text):
    number = _positive(text) if text != "0" else 0
    if number > 5:
        raise argparse.ArgumentTypeError("this must be from 0 to 5")
    return number


def build_limits(args):
    """The Limits the options ask for, or None when rate limiting is switched off."""
    if args.no_rate_limit:
        return None
    return Limits(llm_minute=Rule.per_minute(args.llm_per_minute), llm_day=Rule.per_day(args.llm_per_day),
                  trusted_proxy_hops=args.trusted_proxy_hops)


def build_app(args, llm=None):
    """Load everything once and return the FastAPI app. Raises the same errors as ask.py."""
    if llm is None:
        llm = make_client()
    split = load_split(args.dir, "test")
    engine = build_engine(args.engine, split.corpus, args.model_dir, args.cache_dir)
    uploads = None
    if args.uploads:
        uploads = UploadSupport(SessionStore(), Embedder.from_directory(args.model_dir, query_prefix=""))
    cache = None if args.no_cache else AnswerCache()
    app = create_app(engine, split.corpus, llm, enable_docs=args.docs, uploads=uploads, limits=build_limits(args), cache=cache)
    if not args.no_ui:
        add_ui_routes(app)
    return app


def main(argv=None, llm=None, run=None):
    parser = argparse.ArgumentParser(description="Start the paper-search web API.", allow_abbrev=False)
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"address to listen on (default {DEFAULT_HOST}, this computer only)")
    parser.add_argument("--port", type=_port, default=DEFAULT_PORT, help=f"port (default {DEFAULT_PORT})")
    parser.add_argument("--allow-public", action="store_true", help="allow a host other than this computer (read the docstring first)")
    parser.add_argument("--docs", action="store_true", help="turn on the interactive /docs page")
    parser.add_argument("--uploads", action="store_true", help="turn on private per-visitor file uploads (read the docstring first)")
    parser.add_argument("--no-rate-limit", action="store_true", help="turn rate limiting off (this computer only)")
    parser.add_argument("--no-cache", action="store_true", help="do not save answers to public questions")
    parser.add_argument("--llm-per-minute", type=_positive, default=10, help="Gemini calls per minute, all visitors together (default 10)")
    parser.add_argument("--llm-per-day", type=_positive, default=500, help="Gemini calls per day, all visitors together (default 500)")
    parser.add_argument("--trusted-proxy-hops", type=_hops, default=0, help="how many of your own proxies sit in front, 0 to 5 (default 0)")
    parser.add_argument("--no-ui", action="store_true", help="do not serve the web page (API only)")
    parser.add_argument("--engine", choices=ENGINES, default=DEFAULT_ENGINE, help="search method (default: hybrid)")
    parser.add_argument("--dir", default=str(DEFAULT_DIR), help="dataset folder")
    parser.add_argument("--model-dir", default=str(MODEL_DIR), help="folder with the model files")
    parser.add_argument("--cache-dir", default=str(CACHE_DIR), help="where the document embeddings are kept")
    args = parser.parse_args(argv)

    if args.host not in LOCAL_HOSTS and not args.allow_public:
        print(f"ERROR: --host {args.host} would let other computers reach this server. "
              "Use the default (this computer only), or add --allow-public if you really mean it.", file=sys.stderr)
        return 1
    if args.no_rate_limit and args.allow_public:
        print("ERROR: --no-rate-limit cannot be used together with --allow-public: a server others can reach needs its "
              "limits.", file=sys.stderr)
        return 1
    try:
        if not args.no_ui:
            load_pages()          # a missing or broken page file stops the start now, before the slow loading
        app = build_app(args, llm)
    except (ValueError, LlmError, DatasetError, ModelNotFoundError, UiError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    if run is None:
        import uvicorn
        run = uvicorn.run
    print(f"Ready. Listening on http://{args.host}:{args.port}  (Ctrl+C to stop)")
    if not args.no_ui:
        print(f"Web page: http://{args.host}:{args.port}/")
    if args.docs:
        print(f"Interactive docs: http://{args.host}:{args.port}/docs")
    if getattr(app.state, "limiter", None) is not None:
        print(f"Rate limits are ON (whole site: {args.llm_per_minute} written answers a minute, {args.llm_per_day} a day).")
    else:
        print("Rate limits are OFF (--no-rate-limit): use this on your own computer only.")
    if getattr(app.state, "cache", None) is not None:
        print("Answer cache is ON: repeated public questions cost no Gemini call.")
    store = getattr(app.state, "sessions", None)
    reaper = start_reaper(store) if store is not None else None
    if store is not None:
        print("Private uploads are ON: files stay in memory only; the best passages of a visitor's own files are sent "
              "to Google Gemini when they ask a question.")
    try:
        run(app, host=args.host, port=args.port, server_header=False, proxy_headers=False)
    finally:
        if reaper is not None:
            reaper[1].set()
    return 0


if __name__ == "__main__":
    sys.exit(main())