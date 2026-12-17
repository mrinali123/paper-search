"""Step 28, piece 1: the web API (FastAPI). Search and ask over HTTP, with every input checked.

Three endpoints, all JSON:
    GET  /health   {"status": "ok", "documents": N}
    POST /search   {"query": "...", "top_k": 5}      -> the best papers (title, short snippet, score)
    POST /ask      {"question": "...", "top_k": 5}   -> the answer, its sources, and the citation check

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

NOT done here yet (later steps, do not put this on the internet before them): rate limiting (step 32: /ask spends
the free Gemini quota), per-visitor documents (step 30). The server command is serve.py.
"""
import logging
import threading

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from paper_search.body_limit import BodyLimitMiddleware
from paper_search.checked_answer import answer_and_check
from paper_search.llm import LlmError
from paper_search.rag import clean_question
from paper_search.rag_prompt import DEFAULT_PASSAGES, MAX_PASSAGES, MAX_QUESTION_CHARS

MAX_BODY_BYTES = 16 * 1024      # a question is at most 1000 characters; even escaped as \uXXXX pairs that is about 12 KB
MAX_RESULTS = 20
DEFAULT_RESULTS = 5
SNIPPET_CHARS = 300
LLM_NAME = "Google Gemini"
LLM_FAILED = "The answer service failed. Try again later."
INTERNAL_ERROR = "Something went wrong on the server."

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


def create_app(engine, corpus, llm, enable_docs=False, max_body_bytes=MAX_BODY_BYTES):
    """The FastAPI app. engine.search(query, k) -> [(doc_id, score)]; llm.generate(prompt) -> reply with .text."""
    engine = _OneAtATime(engine)
    app = FastAPI(title="paper-search", docs_url="/docs" if enable_docs else None, redoc_url=None,
                  openapi_url="/openapi.json" if enable_docs else None)

    app.add_middleware(BodyLimitMiddleware, max_bytes=max_body_bytes)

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
        return {"status": "ok", "documents": len(corpus)}

    @app.post("/search", response_model=SearchResponse)
    def search(request: SearchRequest):
        hits = engine.search(request.query, request.top_k)
        results = []
        for rank, (doc_id, score) in enumerate(hits[: request.top_k], start=1):
            doc = corpus[doc_id]
            results.append(SearchHit(rank=rank, doc_id=doc_id, title=doc.title, snippet=_snippet(doc.text), score=score))
        return SearchResponse(query=request.query, results=results)

    @app.post("/ask", response_model=AskResponse)
    def ask(request: AskRequest):
        try:
            checked = answer_and_check(request.question, engine, corpus, llm, max_passages=request.top_k)
        except LlmError as e:
            log.warning("the LLM call failed: %s", type(e).__name__)
            return JSONResponse(status_code=502, content={"error": LLM_FAILED})
        answer, report = checked.answer, checked.report
        problems = [Problem(sentence=check.text, code=code, support=check.support)
                    for check in report.sentences for code in check.problems]
        return AskResponse(
            question=answer.question, answer=answer.text, refused=answer.refused, truncated=answer.truncated,
            sent_to=LLM_NAME if answer.llm_called else None,
            sources=[Source(number=p.number, doc_id=p.doc_id, title=p.title) for p in answer.passages],
            citation_check=CitationCheck(checked=report.checked, ok=report.ok, threshold=report.threshold, problems=problems))

    return app