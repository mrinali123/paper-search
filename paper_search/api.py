"""Step 28, piece 1: the web API (FastAPI). Search and ask over HTTP, with every input checked.

Three endpoints, all JSON:
    GET  /health   {"status": "ok", "documents": N}
    POST /search   {"query": "...", "top_k": 5}      -> the best papers (title, short snippet, score)
    POST /ask      {"question": "...", "top_k": 5}   -> the answer, its sources, and the citation check

Step 30 adds PRIVATE UPLOADS, only when create_app is given an `uploads` object (off by default). Each visitor gets
a session (sessions.py) and everything below is addressed by that session's token, sent as  Authorization: Bearer <token>:
    POST   /session         start a session -> {"token": ...}; the token is shown once, keep it
    PUT    /session/files?name=notes.pdf   the raw bytes of ONE file as the body (.txt .md .pdf, 2 MB, at most 5 files)
    POST   /session/index   read, cut up and index the files that were added (slow: seconds to a minute)
    POST   /session/ask     {"question": "...", "top_k": 5}  -> like /ask, but only over THIS session's files
    DELETE /session         delete the session and everything in it now
A session also deletes itself after 15 idle minutes or 60 minutes in all. A token that is missing, wrong, expired or
deleted always gets the same 401, so answers reveal nothing about other sessions. Uploaded text is never written to
disk and never logged (not the text, not the file names, not the token).

The app is built by create_app(engine, corpus, llm), so tests give it fakes and never touch the internet. The real
engine, corpus and Gemini client are loaded once at start-up by serve.py.

Safety rules, each of them tested:
  * Nothing from the client is trusted. Unknown fields, a wrong type, an empty or over-long text, a top_k outside
    its range, or a body that is not JSON all give 422 with a short message.
  * The 422 message names the field and the problem but NEVER repeats what the client sent.
  * Errors never leak internals: a failing LLM gives 502 and any other bug gives 500, both with a fixed sentence.
    The details go to the server log only (without the question text, which can be private).
  * Answers carry "sent_to": "Google Gemini" when the sources left this computer, null otherwise, so a page can tell
    the visitor.
  * No CORS headers are added, so other websites cannot call this API from a visitor's browser.
  * The interactive docs (/docs, /openapi.json) are off unless create_app(enable_docs=True).
  * Request bodies over MAX_BODY_BYTES get 413 before they are read (body_limit.py).
  * Searches run one at a time (a lock around the engine): the search code was never proven safe for two threads at
    once, and a search takes milliseconds, so waiting is cheap. The slow part, the LLM call, still runs in parallel.

Step 32 adds PROTECTION, only when create_app is given `limits` (off by default, so tests and tools can use a plain app):
  * Rate limits per visitor and for the whole site (limits.py, rate_limit.py). A request over a limit gets 429 (or 503
    when the whole site has used its Gemini allowance) with a Retry-After header.
  * An answer cache (answer_cache.py) for the PUBLIC /ask only: the same question again costs no Gemini call and uses
    none of the allowance. /session/ask never touches the cache, because those answers are private. /ask answers say
    "X-Cache: hit" or "X-Cache: miss" in a header when a cache is on.
Do not put this on the internet without them. The server command is serve.py.
"""
import dataclasses
import logging
import threading
from dataclasses import dataclass

from fastapi import FastAPI, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator

from paper_search.answer_cache import cache_key, cacheable
from paper_search.body_limit import BodyLimitMiddleware
from paper_search.checked_answer import answer_and_check
from paper_search.limits import RateLimiter
from paper_search.llm import LlmError
from paper_search.rag import clean_question
from paper_search.rate_limit import RateLimitMiddleware, check_llm
from paper_search.rag_prompt import DEFAULT_PASSAGES, MAX_PASSAGES, MAX_QUESTION_CHARS
from paper_search.sessions import (IDLE_SECONDS, MAX_AGE_SECONDS, SessionLimitError, SessionNotFound, SessionStateError,
                                   StoreFull)
from paper_search.upload_check import MAX_FILE_BYTES, MAX_FILES, MAX_NAME_IN, MAX_TOTAL_BYTES, UploadError, read_upload
from paper_search.upload_index import TooManyPassages, build_upload_index

MAX_BODY_BYTES = 16 * 1024      # a question is at most 1000 characters; even escaped as \uXXXX pairs that is about 12 KB
MAX_RESULTS = 20
DEFAULT_RESULTS = 5
SNIPPET_CHARS = 300
LLM_NAME = "Google Gemini"
LLM_FAILED = "The answer service failed. Try again later."
INTERNAL_ERROR = "Something went wrong on the server."
NO_SESSION = "This session does not exist or has expired. Start a new session."
BUSY = "Too many sessions are open right now. Try again in a few minutes."
INDEXING_BUSY = "Another set of files is being indexed. Try again in a minute."
INDEX_FAILED = "The files could not be indexed. The session was deleted; start a new one."
UPLOAD_PATH = "/session/files"

log = logging.getLogger("paper_search.api")


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(max_length=MAX_QUESTION_CHARS)
    top_k: int = Field(default=DEFAULT_RESULTS, ge=1, le=MAX_RESULTS, strict=True)

    @field_validator("query")
    @classmethod
    def _clean(cls, value):
        return clean_question(value)


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(max_length=MAX_QUESTION_CHARS)
    top_k: int = Field(default=DEFAULT_PASSAGES, ge=1, le=MAX_PASSAGES, strict=True)

    @field_validator("question")
    @classmethod
    def _clean(cls, value):
        return clean_question(value)


class SearchHit(BaseModel):
    rank: int
    doc_id: str
    title: str
    snippet: str
    score: float


class SearchResponse(BaseModel):
    query: str
    results: list[SearchHit]


class Source(BaseModel):
    number: int
    doc_id: str
    title: str


class Problem(BaseModel):
    sentence: str
    code: str
    support: float | None


class CitationCheck(BaseModel):
    checked: bool
    ok: bool
    threshold: float
    problems: list[Problem]


class AskResponse(BaseModel):
    question: str
    answer: str
    refused: bool
    truncated: bool
    sent_to: str | None
    sources: list[Source]
    citation_check: CitationCheck


def _snippet(text):
    text = " ".join(text.split())
    return text if len(text) <= SNIPPET_CHARS else text[:SNIPPET_CHARS].rstrip() + " ..."


class _OneAtATime:
    """Lets only one search run at a time (see the module docstring)."""

    def __init__(self, engine):
        self._engine = engine
        self._lock = threading.Lock()

    def search(self, query, top_k):
        with self._lock:
            return self._engine.search(query, top_k)


@dataclass(frozen=True)
class UploadSupport:
    """What private uploads need: a SessionStore and the embedding model (anything with embed_documents/embed_queries)."""
    store: object
    embedder: object


def _ask_response(checked):
    answer, report = checked.answer, checked.report
    problems = [Problem(sentence=check.text, code=code, support=check.support)
                for check in report.sentences for code in check.problems]
    return AskResponse(
        question=answer.question, answer=answer.text, refused=answer.refused, truncated=answer.truncated,
        sent_to=LLM_NAME if answer.llm_called else None,
        sources=[Source(number=p.number, doc_id=p.doc_id, title=p.title) for p in answer.passages],
        citation_check=CitationCheck(checked=report.checked, ok=report.ok, threshold=report.threshold, problems=problems))


def _bearer(request):
    """The token from  Authorization: Bearer <token>, or None."""
    header = request.headers.get("authorization", "")
    if header[:7].lower() != "bearer ":
        return None
    return header[7:].strip() or None


def _private(status_code, content=None):
    """A JSON answer that must not be cached by the browser or a proxy (it may hold a private answer or a token)."""
    return JSONResponse(status_code=status_code, content=content, headers={"Cache-Control": "no-store"})


def _session_error(error):
    """The fixed answer for a problem with the session itself, or None if it is not one."""
    if isinstance(error, SessionNotFound):
        return _private(401, {"error": NO_SESSION})
    if isinstance(error, SessionStateError):
        return _private(409, {"error": str(error)})
    if isinstance(error, SessionLimitError):
        return _private(422, {"error": str(error)})
    return None


def _add_upload_routes(app, support, llm, llm_guard):
    store, embedder = support.store, support.embedder
    index_slot = threading.Semaphore(1)         # one indexing run at a time: it uses the model and a lot of time

    @app.post("/session")
    def start_session():
        try:
            token = store.create()
        except StoreFull:
            return _private(503, {"error": BUSY})
        return _private(201, {"token": token, "idle_seconds": IDLE_SECONDS, "max_age_seconds": MAX_AGE_SECONDS,
                              "max_files": MAX_FILES, "max_file_bytes": MAX_FILE_BYTES, "max_total_bytes": MAX_TOTAL_BYTES})

    @app.put(UPLOAD_PATH)
    async def add_file(request: Request, name: str = Query(max_length=MAX_NAME_IN)):
        token = _bearer(request)
        data = await request.body()
        try:
            store.check_open(token)             # refuse a bad token or a closed session BEFORE the slow PDF work
            upload = await run_in_threadpool(read_upload, name, data)
            number = store.add_file(token, upload, len(data))
        except UploadError as e:
            return _private(422, {"error": str(e)})
        except (SessionNotFound, SessionStateError, SessionLimitError) as e:
            return _session_error(e)
        return _private(200, {"file_number": number, "name": upload.name})

    @app.post("/session/index")
    def index_files(request: Request):
        token = _bearer(request)
        if not index_slot.acquire(blocking=False):
            return _private(429, {"error": INDEXING_BUSY})
        try:
            try:
                uploads = store.begin_index(token)
            except (SessionNotFound, SessionStateError) as e:
                return _session_error(e)
            try:
                index = build_upload_index(uploads, embedder)
            except TooManyPassages as e:
                store.fail_index(token)
                return _private(422, {"error": str(e)})
            except Exception as e:
                store.fail_index(token)
                log.error("indexing failed: %s", type(e).__name__)
                return _private(500, {"error": INDEX_FAILED})
            index = dataclasses.replace(index, engine=_OneAtATime(index.engine))
            if not store.finish_index(token, index):
                return _private(401, {"error": NO_SESSION})
            return _private(200, {"files": len(index.names), "passages": index.chunks, "duplicates": index.duplicates,
                                  "names": list(index.names)})
        finally:
            index_slot.release()

    @app.post("/session/ask")
    def ask_files(request: AskRequest, http: Request):
        try:
            index = store.get_index(_bearer(http))
        except (SessionNotFound, SessionStateError) as e:
            return _session_error(e)
        refused = llm_guard(http)               # only after the session is known to be real: bad tokens use up nothing
        if refused is not None:
            return refused
        try:
            checked = answer_and_check(request.question, index.engine, index.corpus, llm, max_passages=request.top_k)
        except LlmError as e:
            log.warning("the LLM call failed: %s", type(e).__name__)
            return _private(502, {"error": LLM_FAILED})
        return JSONResponse(content=_ask_response(checked).model_dump(), headers={"Cache-Control": "no-store"})

    @app.delete("/session")
    def end_session(request: Request):
        try:
            store.delete(_bearer(request))
        except SessionNotFound as e:
            return _session_error(e)
        return Response(status_code=204, headers={"Cache-Control": "no-store"})


def create_app(engine, corpus, llm, enable_docs=False, max_body_bytes=MAX_BODY_BYTES, uploads=None,
               limits=None, limiter=None, cache=None):
    """The FastAPI app. engine.search(query, k) -> [(doc_id, score)]; llm.generate(prompt) -> reply with .text.

    uploads: an UploadSupport to switch on private per-visitor uploads (see the module docstring); None leaves them off.
    limits: a limits.Limits to switch on rate limiting; None leaves it off. limiter: the RateLimiter to count with
            (a new one if not given; tests pass one with their own clock).
    cache: an answer_cache.AnswerCache for the public /ask; None leaves caching off."""
    if limiter is not None and limits is None:
        raise ValueError("a limiter needs limits")
    if limits is not None and limiter is None:
        limiter = RateLimiter()
    engine = _OneAtATime(engine)
    app = FastAPI(title="paper-search", docs_url="/docs" if enable_docs else None, redoc_url=None,
                  openapi_url="/openapi.json" if enable_docs else None)

    app.add_middleware(BodyLimitMiddleware, max_bytes=max_body_bytes,
                       path_limits={UPLOAD_PATH: MAX_FILE_BYTES} if uploads is not None else None)
    if limits is not None:                      # added last, so it is the outermost: floods are turned away first
        app.add_middleware(RateLimitMiddleware, limiter=limiter, limits=limits)
        app.state.limiter = limiter
    if cache is not None:
        app.state.cache = cache

    def llm_guard(http):
        """None if a call to Gemini may go ahead, otherwise the refusal to send (rate_limit.check_llm)."""
        return None if limits is None else check_llm(limiter, limits, http.scope)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError):
        details = [{"field": ".".join(str(part) for part in e["loc"][1:]) or "body", "message": str(e["msg"])}
                   for e in error.errors()]
        return JSONResponse(status_code=422, content={"error": "invalid request", "details": details})

    @app.exception_handler(Exception)
    async def server_error(request: Request, error: Exception):
        log.error("unhandled %s on %s", type(error).__name__, request.url.path)
        return JSONResponse(status_code=500, content={"error": INTERNAL_ERROR})

    @app.get("/health")
    def health():
        answer = {"status": "ok", "documents": len(corpus)}
        if uploads is not None:
            answer["uploads"] = True
        return answer

    @app.post("/search", response_model=SearchResponse)
    def search(request: SearchRequest):
        hits = engine.search(request.query, request.top_k)
        results = []
        for rank, (doc_id, score) in enumerate(hits[: request.top_k], start=1):
            doc = corpus[doc_id]
            results.append(SearchHit(rank=rank, doc_id=doc_id, title=doc.title, snippet=_snippet(doc.text), score=score))
        return SearchResponse(query=request.query, results=results)

    @app.post("/ask", response_model=AskResponse)
    def ask(request: AskRequest, http: Request, response: Response):
        key = cache_key(request.question, request.top_k)
        if cache is not None:
            saved = cache.get(key)
            if saved is not None:               # no Gemini call, so nothing is taken from anybody's allowance
                saved["question"] = request.question
                response.headers["X-Cache"] = "hit"
                return saved
        refused = llm_guard(http)
        if refused is not None:
            return refused
        try:
            checked = answer_and_check(request.question, engine, corpus, llm, max_passages=request.top_k)
        except LlmError as e:
            log.warning("the LLM call failed: %s", type(e).__name__)
            return JSONResponse(status_code=502, content={"error": LLM_FAILED})
        answer = _ask_response(checked)
        if cache is not None:
            response.headers["X-Cache"] = "miss"
            data = answer.model_dump()
            if cacheable(data):
                cache.put(key, data)
        return answer

    if uploads is not None:
        app.state.sessions = uploads.store
        _add_upload_routes(app, uploads, llm, llm_guard)

    return app