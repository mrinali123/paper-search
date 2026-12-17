"""Step 31, piece 1: hand out the web page, safely.

The page is three plain files that live in paper_search/web/:
    index.html   the structure (what is on the page)
    app.css      the look
    app.js       the behaviour (talks to the API with fetch)
There is no framework, no build step and nothing is fetched from another website.

How they are handed out (each point is tested):
  * Only these three addresses exist: /  /app.css  /app.js. The file to send is chosen from this fixed table, never
    from anything in the request, so there is no way to ask for another file (no "../" tricks, no /index.html).
  * Each file is read ONCE when the server starts and kept in memory. A missing, empty, oversized or non-UTF-8 file
    stops the server at start-up with a clear message, instead of failing later in front of a visitor.
  * Every answer carries strict security headers:
      Content-Security-Policy   the browser may run ONLY scripts and styles that come from this same server, may
                                talk ONLY to this same server, and may not be shown inside another site's frame.
                                There is no 'unsafe-inline' and no 'unsafe-eval', so even if some text from an upload
                                slipped into the page as HTML, it could not run as code.
      X-Content-Type-Options    the browser must trust our content types and not guess.
      Referrer-Policy           no address is sent to other sites.
      Permissions-Policy        the page may not ask for camera, microphone or location.
      Cross-Origin-Opener-Policy  other sites' windows get no handle on this one.
      Cache-Control no-cache    the browser re-checks the files, so an update shows up at once.
  * Only GET (and HEAD, which uptime checkers use) are accepted; anything else is refused by the framework with 405.

Fonts: the page uses fonts already on the visitor's computer. Loading fonts from Google would tell Google about every
visitor, which does not fit a page whose point is privacy.
"""
from pathlib import Path

from fastapi import Response

WEB_DIR = Path(__file__).resolve().parent / "web"
PAGES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
MAX_PAGE_BYTES = 256 * 1024

CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; "
       "form-action 'none'; base-uri 'none'; frame-ancestors 'none'")
HEADERS = {
    "Content-Security-Policy": CSP,
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cache-Control": "no-cache",
}


class UiError(Exception):
    """A page file is missing or unusable. The message says which one and why."""


def load_pages(web_dir=WEB_DIR):
    """{address: (bytes, content type)} for the three files, or raises UiError."""
    web_dir = Path(web_dir)
    pages = {}
    for address, (name, media_type) in PAGES.items():
        path = web_dir / name
        try:
            data = path.read_bytes()
        except OSError:
            raise UiError(f"The page file {name} could not be read (looked in {web_dir}).") from None
        if not data.strip():
            raise UiError(f"The page file {name} is empty.")
        if len(data) > MAX_PAGE_BYTES:
            raise UiError(f"The page file {name} is larger than {MAX_PAGE_BYTES // 1024} KB.")
        try:
            data.decode("utf-8")
        except UnicodeDecodeError:
            raise UiError(f"The page file {name} is not valid UTF-8 text.") from None
        pages[address] = (data, media_type)
    return pages


def add_ui_routes(app, web_dir=WEB_DIR):
    """Add GET / , /app.css and /app.js to a FastAPI app. Raises UiError (before serving anything) if a file is bad."""
    pages = load_pages(web_dir)
    for address, (data, media_type) in pages.items():
        def handler(data=data, media_type=media_type):
            return Response(content=data, media_type=media_type, headers=HEADERS)
        app.add_api_route(address, handler, methods=["GET", "HEAD"], include_in_schema=False)