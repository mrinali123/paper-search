"""Step 29, piece 1: cut a long text into chunks, and drop duplicate chunks.

Why chunks. A user's file can be 50 pages long. Searching it as ONE document is useless: the best match is "the file",
and the LLM cannot be sent 50 pages. So the file is cut into passages of about 180 words. Search then finds the
passage that answers the question, and only that passage goes into the prompt.

Limits of one chunk (both are enforced, whichever is hit first):
    MAX_WORDS = 180    the embedding model reads at most 512 tokens, so a chunk must stay well under that
    MAX_CHARS = 1400   a source longer than 1500 characters is cut by the prompt builder (rag_prompt.MAX_PASSAGE_CHARS)

How the cutting works:
  1. The text is split into sentences (after . ! ? followed by space, and at blank lines).
  2. A sentence that is too long on its own (no punctuation, a table dump) is split by words. A single "word"
     longer than MAX_CHARS (a base64 blob, a long URL) is split by characters. So no chunk can break the limits.
  3. Sentences are packed one after another into a chunk until the next one would not fit.
  4. The next chunk starts with the last sentence(s) of the previous one (up to OVERLAP_WORDS words), so a fact that
     sits on a border is whole in at least one chunk. If the overlap would leave no room, it is dropped.
  Chunks with no letter or digit at all (a line of dashes) are thrown away. The work is linear in the text size.

Why dedupe. The same file uploaded twice (or the same paragraph copied into two files) would give identical chunks.
They would fill the 5 source slots in the prompt with copies of one thing. dedupe() keeps the first copy of each
chunk. Two chunks count as the same if they have the same words, ignoring case, punctuation and spacing.
Limits: only EXACT repeats are found. A chunk that differs by one word is a different chunk. A page header that is
glued into the same chunk as different page text is not found either, because the chunk as a whole is different.
"""
import hashlib
import re
import unicodedata

MAX_WORDS = 180
MAX_CHARS = 1400
OVERLAP_WORDS = 30

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n\s*\n")
_WORD = re.compile(r"[^\W_]+")


def _check(name, value, low, high):
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"{name} must be a whole number from {low} to {high}, not {value!r}")


def _fit(words, max_words, max_chars):
    """Group words into pieces that obey both limits. Yields (text, word_count)."""
    group, length = [], 0
    for word in words:
        for start in range(0, len(word), max_chars):
            part = word[start : start + max_chars]
            extra = len(part) + (1 if group else 0)
            if group and (len(group) >= max_words or length + extra > max_chars):
                yield " ".join(group), len(group)
                group, length, extra = [], 0, len(part)
            group.append(part)
            length += extra
    if group:
        yield " ".join(group), len(group)


def _units(text, max_words, max_chars):
    for sentence in _SENTENCE_END.split(text):
        yield from _fit(sentence.split(), max_words, max_chars)


def _size(units):
    """(words, characters) of the units joined with single spaces."""
    return sum(n for _, n in units), sum(len(u) for u, _ in units) + max(len(units) - 1, 0)


def _overlap(units, overlap_words):
    """The last whole units whose words add up to at most overlap_words."""
    tail, words = [], 0
    for unit, n in reversed(units):
        if words + n > overlap_words:
            break
        tail.append((unit, n))
        words += n
    tail.reverse()
    return tail


def chunk_text(text, max_words=MAX_WORDS, max_chars=MAX_CHARS, overlap_words=OVERLAP_WORDS):
    """Cut a text into a list of chunk strings (see the module docstring)."""
    if not isinstance(text, str):
        raise TypeError(f"the text must be a string, got {type(text).__name__}")
    _check("max_words", max_words, 1, 10_000)
    _check("max_chars", max_chars, 1, 100_000)
    _check("overlap_words", overlap_words, 0, max_words - 1)

    chunks = []
    current = []
    words = chars = 0
    for unit, n in _units(text, max_words, max_chars):
        if current and (words + n > max_words or chars + 1 + len(unit) > max_chars):
            chunks.append(" ".join(u for u, _ in current))
            current = _overlap(current, overlap_words)
            while current and (_size(current)[0] + n > max_words or _size(current)[1] + 1 + len(unit) > max_chars):
                current.pop(0)
            words, chars = _size(current)
        chars += len(unit) + (1 if current else 0)
        words += n
        current.append((unit, n))
    if current:
        chunks.append(" ".join(u for u, _ in current))
    return [chunk for chunk in chunks if any(ch.isalnum() for ch in chunk)]


def chunk_key(text):
    """A fingerprint of the words of a text, ignoring case, punctuation and spacing."""
    words = _WORD.findall(unicodedata.normalize("NFKC", text).casefold())
    return hashlib.sha256(" ".join(words).encode("utf-8")).digest()


def dedupe(items, text=lambda item: item):
    """Keep the first of every group of identical chunks. Returns (kept items in order, how many were dropped)."""
    seen = set()
    kept = []
    for item in items:
        key = chunk_key(text(item))
        if key not in seen:
            seen.add(key)
            kept.append(item)
    return kept, len(items) - len(kept)