"""Turn text into a list of tokens (lowercase words) for keyword search (BM25).

The same function must be used for documents and for queries. If they were
tokenized differently, a query word would never match the same word in a
document.

Rules, in order:
  1. Normalise the text with Unicode NFKC, so look-alike characters become the
     plain character (for example the "fi" ligature becomes "f" + "i", and
     full-width digits become normal digits).
  2. Lowercase it with casefold().
  3. Keep runs of letters and digits (any language). Everything else, including
     punctuation, hyphens and underscores, separates tokens.
  4. Optionally drop very common English words ("the", "of", ...).

Consequences you should know about:
  * "IL-6" becomes "il" and "6"; "p53" stays "p53"; "0.05" becomes "0" and "05".
    This is applied the same way to documents and queries, so they still match.
  * No stemming yet ("cells" and "cell" are different tokens). It is added later
    as its own measured step, so we can see exactly what it changes.
  * Negations ("no", "not", "nor") are deliberately NOT stop words. The queries
    are scientific claims, and "not" can flip their meaning.
"""
import re
import unicodedata

_TOKEN = re.compile(r"[^\W_]+")

STOP_WORDS = frozenset(
    """
    a about above after again all also am an and any are as at be because been
    before being below between both but by can could did do does doing down
    during each few for from further had has have having he her here hers
    herself him himself his how i if in into is it its itself just me more most
    my myself of off on once only or other our ours ourselves out over own same
    she should so some such than that the their theirs them themselves then
    there these they this those through to too under until up very was we were
    what when where which while who whom why will with would you your yours
    yourself yourselves
    """.split()
)


def tokenize(text, remove_stopwords=True):
    """Return the list of tokens in text, in order. Repeats are kept."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    tokens = _TOKEN.findall(unicodedata.normalize("NFKC", text).casefold())
    if remove_stopwords:
        tokens = [token for token in tokens if token not in STOP_WORDS]
    return tokens