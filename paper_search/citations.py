"""Step 27, piece 1: check the citations in an answer written by the LLM.

The LLM was told to cite sources like [1] after every claim. Nothing guarantees it did, or that the cited source
says what the sentence says. This file checks three things with plain code (no second LLM, no internet):

    1. Every number in brackets is a real source (not [9] when there are 5 sources).
    2. Every sentence that makes a claim has a citation.
    3. The cited sources contain most of the sentence's content words (a rough test of support).

A sentence with fewer than MIN_CONTENT_TOKENS content words (after removing the citation marks, common words like
"the", and stemming), such as "Yes.", is too short to need a citation. But if it does carry one, checks 1 and 3
still apply, because a short sentence like "It cures cancer [1]." is exactly where an invented claim hides.

Check 3 in plain words: take the sentence's content words, take all words of the cited sources (title and text, as
the LLM saw them), and measure the share of the sentence's words that appear in those sources. If that share is
below SUPPORT_THRESHOLD the sentence is flagged "weak_support".

LIMITS (please read):
  * Check 3 is lexical. It cannot tell whether a source says the OPPOSITE ("does not lower" vs "lowers": both
    contain the same words). It can miss a wrong claim that reuses the source's words, and it can flag a correct
    paraphrase that uses different words. It catches the common failures: a citation to the wrong source, a
    sentence that is mostly invented, and a missing or fake citation. It does not prove an answer is true.
  * SUPPORT_THRESHOLD (0.80) was chosen on 60 real TRAIN answers by a rule fixed beforehand (evaluate_citations.py:
    the largest value whose alert rate on real answers is at most 10%) and checked once on 60 TEST answers (1 of 34
    real citations flagged, 34 of 34 swapped citations flagged). It is strict: it suits answers that reuse the
    sources' own words, as this LLM does. An answer that paraphrases a lot will be flagged more often. The numbers
    come from few sentences (34 on test), one LLM and one dataset.
  * Sentences are split at . ! ? and at line breaks. An abbreviation like "e.g." can split a sentence in two, which
    can produce a false "uncited" flag.
  * Citations are read as [3], [1][2] and [1, 2]. A range like [1-3] is not understood, so that sentence counts as
    uncited (the checker fails on the safe side).
"""
import re
from dataclasses import dataclass

from paper_search.rag import is_refusal
from paper_search.tokenizer import tokenize_stemmed

SUPPORT_THRESHOLD = 0.80         # calibrated on train, see above
MIN_CONTENT_TOKENS = 3
UNCITED = "uncited"
INVALID = "invalid_citation"
WEAK = "weak_support"

_MARK = r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]"
_CITATION = re.compile(r"\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]")
_LEADING_MARKS = re.compile(rf"^(?:{_MARK}\s*)+")
_BULLET = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s+")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class SentenceCheck:
    text: str            # the sentence as written, with its citation marks
    cited: tuple         # the valid source numbers it cites, sorted
    invalid: tuple       # the cited numbers that are not a source, sorted
    support: object      # share of content words found in the cited sources (0 to 1), or None if not computed
    problems: tuple      # any of "uncited", "invalid_citation", "weak_support"


@dataclass(frozen=True)
class CitationReport:
    sentences: tuple
    checked: bool        # False when there was nothing to check (the LLM refused to answer)
    ok: bool             # True when no sentence has a problem
    threshold: float

    @property
    def problems(self):
        """[(sentence text, problem code), ...] in order."""
        return [(s.text, code) for s in self.sentences for code in s.problems]


def parse_citations(sentence):
    """The set of numbers cited in a sentence: [3], [1][2] and [1, 2] are understood."""
    return {int(number) for group in _CITATION.findall(sentence) for number in re.split(r"\s*,\s*", group)}


def split_sentences(text):
    """Split an answer into sentences. A citation that comes after the full stop stays with the sentence before it."""
    sentences = []
    for line in text.splitlines():
        line = _BULLET.sub("", line).strip()
        if not line:
            continue
        for piece in _SENTENCE_END.split(line):
            marks = _LEADING_MARKS.match(piece)
            if marks and sentences:
                sentences[-1] += " " + marks.group(0).strip()
                piece = piece[marks.end():]
            piece = piece.strip()
            if piece:
                sentences.append(piece)
    return sentences


def _content_tokens(text):
    return set(tokenize_stemmed(_CITATION.sub(" ", text)))


def _check_threshold(threshold):
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
        raise ValueError(f"threshold must be a number from 0 to 1, not {threshold!r}")


def check_citations(answer_text, passages, threshold=SUPPORT_THRESHOLD):
    """Check an answer against the numbered passages it was given. Returns a CitationReport."""
    _check_threshold(threshold)
    if not isinstance(answer_text, str) or not answer_text.strip():
        raise ValueError("the answer must be non-empty text")
    tokens_of = {}
    for passage in passages:
        if passage.number in tokens_of:
            raise ValueError(f"two sources are numbered {passage.number}")
        tokens_of[passage.number] = _content_tokens(passage.title + " " + passage.text)
    if is_refusal(answer_text):
        return CitationReport((), False, True, threshold)

    checks = []
    for sentence in split_sentences(answer_text):
        claim_words = _content_tokens(sentence)
        numbers = parse_citations(sentence)
        cited = tuple(sorted(n for n in numbers if n in tokens_of))
        invalid = tuple(sorted(n for n in numbers if n not in tokens_of))
        problems, support = [], None
        if not numbers:
            if len(claim_words) >= MIN_CONTENT_TOKENS:
                problems.append(UNCITED)            # a short sentence like "Yes." needs no citation
        else:
            if invalid:
                problems.append(INVALID)
            if cited and claim_words:
                found = set().union(*(tokens_of[n] for n in cited))
                support = len(claim_words & found) / len(claim_words)
                if support < threshold:
                    problems.append(WEAK)
        checks.append(SentenceCheck(sentence, cited, invalid, support, tuple(problems)))
    return CitationReport(tuple(checks), True, not any(c.problems for c in checks), threshold)