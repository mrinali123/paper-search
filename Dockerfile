# Container image for the paper-search server (step 34).
#
# Build:   docker build -t paper-search .
# Run:     docker run --rm -p 8000:8000 --env-file .env paper-search
#
# WHY THESE CHOICES (also see the notes in .dockerignore)
#   * python:3.12-slim: the same Python minor version the project is developed on, without the big extras.
#   * Dependencies are installed BEFORE the code is copied, so editing a .py file does not re-download them
#     (Docker re-uses every layer above the first thing that changed).
#   * The model, the SciFact dataset and the document embeddings are fetched / computed while the image is
#     BUILT, so the server starts in seconds instead of redoing that work on every start. The dataset is
#     downloaded from its official host; it is never in git. SciFact is CC BY-NC 2.0, so keep this image
#     PRIVATE: do not push it to a public registry.
#   * No secret is in the image. The Gemini key is given when the container is run (--env-file or -e).
#   * The server runs as a normal user, not as root.
#   * The C++ library is NOT built here: the web server never uses it (only the benchmark scripts do).
#   * The container listens on 0.0.0.0 (it must, to be reachable from outside the container) so it needs
#     --allow-public. Rate limits stay ON. Behind a platform proxy, add --trusted-proxy-hops through the
#     SERVE_ARGS variable (decided in step 35, once the platform's real header has been checked).
#   * ONE server process only: the rate limits and the answer cache live in that process's memory.

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN useradd --create-home --uid 10001 app \
    && mkdir /app \
    && chown app:app /app
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

USER app
COPY --chown=app:app paper_search ./paper_search

# Slow, one-time work, done at build time.
RUN python -m paper_search.download_model \
    && python -m paper_search.download_scifact \
    && python -m paper_search.embed_corpus

ENV PORT=8000 \
    SERVE_ARGS=""
EXPOSE 8000

# "Is the server answering?" Platforms and `docker ps` use this to show healthy / unhealthy.
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ['PORT'], timeout=4)"]

# sh -c lets the port come from $PORT (hosting platforms set it); exec makes Python the main process so it
# receives the stop signal directly.
CMD ["sh", "-c", "exec python -m paper_search.serve --host 0.0.0.0 --allow-public --port \"$PORT\" $SERVE_ARGS"]