"""Load a BEIR-format dataset (corpus, queries, relevance judgments).

BEIR layout on disk:
    corpus.jsonl       one JSON object per line: {"_id", "title", "text"}
    queries.jsonl      one JSON object per line: {"_id", "text"}
    qrels/<split>.tsv  tab-separated: query-id, corpus-id, score (with a header)

Every check in this file exists so that a bad or half-downloaded file fails
loudly now, instead of silently producing wrong evaluation numbers later.
"""
import csv
import json
from dataclasses import dataclass
from pathlib import Path

# "utf-8-sig" reads normal UTF-8 and also files that start with a BOM, which
# some Windows editors add. Never rely on the platform default encoding:
# on Windows it is not UTF-8 and would corrupt non-English characters.
ENCODING = "utf-8-sig"

QRELS_HEADER = ["query-id", "corpus-id", "score"]


class DatasetError(ValueError):
    """Raised when a dataset file is missing, malformed or inconsistent."""


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str

    @property
    def full_text(self):
        """Title and body joined: this is what we index and embed."""
        return (self.title + " " + self.text).strip()


@dataclass(frozen=True)
class Split:
    name: str
    corpus: dict   # doc_id -> Document
    queries: dict  # query_id -> query text (only queries judged in this split)
    qrels: dict    # query_id -> {doc_id: relevance score}


def _read_jsonl(path):
    """Return a list of (line_number, dict) for every non-blank line."""
    path = Path(path)
    if not path.is_file():
        raise DatasetError(f"missing file: {path}")
    rows = []
    with path.open(encoding=ENCODING) as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise DatasetError(
                    f"{path.name} line {line_number}: invalid JSON ({e.msg})"
                ) from e
            if not isinstance(row, dict):
                raise DatasetError(
                    f"{path.name} line {line_number}: expected a JSON object"
                )
            rows.append((line_number, row))
    return rows


def _identifier(row, where):
    value = row.get("_id")
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise DatasetError(f"{where}: '_id' must be a string or an integer")
    value = str(value).strip()
    if not value:
        raise DatasetError(f"{where}: '_id' is empty")
    return value


def _string_field(row, key, where, required):
    value = row.get(key)
    if value is None:
        if required:
            raise DatasetError(f"{where}: missing '{key}'")
        return ""
    if not isinstance(value, str):
        raise DatasetError(f"{where}: '{key}' must be a string")
    return value.strip()


def load_corpus(path):
    """Return {doc_id: Document}. Fails on duplicate ids or empty documents."""
    name = Path(path).name
    corpus = {}
    for line_number, row in _read_jsonl(path):
        where = f"{name} line {line_number}"
        doc_id = _identifier(row, where)
        if doc_id in corpus:
            raise DatasetError(f"{where}: duplicate document id '{doc_id}'")
        title = _string_field(row, "title", where, required=False)
        text = _string_field(row, "text", where, required=True)
        if not title and not text:
            raise DatasetError(f"{where}: document '{doc_id}' has no title and no text")
        corpus[doc_id] = Document(doc_id, title, text)
    if not corpus:
        raise DatasetError(f"{name}: no documents found")
    return corpus


def load_queries(path):
    """Return {query_id: text}. Fails on duplicate ids or blank queries."""
    name = Path(path).name
    queries = {}
    for line_number, row in _read_jsonl(path):
        where = f"{name} line {line_number}"
        query_id = _identifier(row, where)
        if query_id in queries:
            raise DatasetError(f"{where}: duplicate query id '{query_id}'")
        text = _string_field(row, "text", where, required=True)
        if not text:
            raise DatasetError(f"{where}: query '{query_id}' is blank")
        queries[query_id] = text
    if not queries:
        raise DatasetError(f"{name}: no queries found")
    return queries


def load_qrels(path, corpus, queries):
    """Return {query_id: {doc_id: score}}.

    Every query id and document id must exist, every pair must appear once,
    and every score must be a non-negative integer.
    """
    path = Path(path)
    if not path.is_file():
        raise DatasetError(f"missing file: {path}")
    qrels = {}
    with path.open(encoding=ENCODING, newline="") as f:
        reader = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        header = next(reader, None)
        if header != QRELS_HEADER:
            raise DatasetError(
                f"{path.name}: expected header {QRELS_HEADER}, got {header}"
            )
        for line_number, row in enumerate(reader, start=2):
            if not row:
                continue
            where = f"{path.name} line {line_number}"
            if len(row) != 3:
                raise DatasetError(f"{where}: expected 3 columns, got {len(row)}")
            query_id, doc_id, raw_score = (cell.strip() for cell in row)
            if query_id not in queries:
                raise DatasetError(f"{where}: unknown query id '{query_id}'")
            if doc_id not in corpus:
                raise DatasetError(f"{where}: unknown document id '{doc_id}'")
            try:
                score = int(raw_score)
            except ValueError:
                raise DatasetError(f"{where}: score '{raw_score}' is not an integer") from None
            if score < 0:
                raise DatasetError(f"{where}: score {score} is negative")
            judged = qrels.setdefault(query_id, {})
            if doc_id in judged:
                raise DatasetError(
                    f"{where}: duplicate judgment for query '{query_id}' and document '{doc_id}'"
                )
            judged[doc_id] = score
    if not qrels:
        raise DatasetError(f"{path.name}: no judgments found")
    return qrels


def load_split(dataset_dir, split="test"):
    """Load the corpus plus the queries and judgments of one split.

    queries.jsonl holds the queries of every split, so we keep only the ones
    that have judgments in this split. That is the set we evaluate on.
    """
    if not split.isalpha():
        raise DatasetError(f"invalid split name: {split!r}")
    root = Path(dataset_dir)
    corpus = load_corpus(root / "corpus.jsonl")
    all_queries = load_queries(root / "queries.jsonl")
    qrels = load_qrels(root / "qrels" / f"{split}.tsv", corpus, all_queries)
    queries = {query_id: all_queries[query_id] for query_id in qrels}
    return Split(split, corpus, queries, qrels)