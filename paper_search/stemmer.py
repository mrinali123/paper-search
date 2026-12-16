"""The Porter stemmer: cut English words down to a common stem.

    cells, cell      -> cell
    regulated, regulation, regulating -> regul

Why: a query for "regulating" should find an abstract that says "regulated".
Without stemming those are different tokens and never match.

This is the algorithm from M. F. Porter, "An algorithm for suffix stripping"
(1980), written from the paper. A stem is not always a real word ("studies"
becomes "studi"); that does not matter, because documents and queries are
stemmed the same way and only need to meet at the same string.

Vocabulary used in the rules:
  consonant   a letter other than a, e, i, o, u, and other than a "y" that
              follows a consonant ("y" in "toy" is a consonant, in "sky" a vowel)
  measure m   how many vowel-then-consonant groups a word has:
              "tree" m=0, "trouble" m=1, "troubles" m=2 (roughly: syllables)
  *v*         the stem contains a vowel
  *d          the stem ends in a double consonant ("hopp")
  *o          the stem ends consonant-vowel-consonant, last one not w, x or y ("hop")

Each step looks for the LONGEST suffix that matches. If its condition (usually
on the measure of what is left) fails, the word is left alone by that step; the
shorter suffixes are not tried.

Only lowercase English words (letters a-z) are stemmed. Anything else, like
"p53" or "müller" or "6", is returned unchanged. Words of one or two letters
are also left alone ("as" must not become "a").
"""
from functools import lru_cache


def _is_consonant(word, i):
    letter = word[i]
    if letter in "aeiou":
        return False
    if letter == "y":
        return i == 0 or not _is_consonant(word, i - 1)
    return True


def _measure(stem):
    groups = 0
    previous_was_vowel = False
    for i in range(len(stem)):
        is_vowel = not _is_consonant(stem, i)
        if previous_was_vowel and not is_vowel:
            groups += 1
        previous_was_vowel = is_vowel
    return groups


def _has_vowel(stem):
    return any(not _is_consonant(stem, i) for i in range(len(stem)))


def _ends_double_consonant(word):
    return len(word) >= 2 and word[-1] == word[-2] and _is_consonant(word, len(word) - 1)


def _ends_cvc(word):
    n = len(word)
    return (
        n >= 3
        and _is_consonant(word, n - 3)
        and not _is_consonant(word, n - 2)
        and _is_consonant(word, n - 1)
        and word[-1] not in "wxy"
    )


def _replace_longest(word, rules, min_measure):
    """Apply the rule with the longest matching suffix, if the measure allows it."""
    matching = [(suffix, new) for suffix, new in rules if word.endswith(suffix)]
    if not matching:
        return word
    suffix, new = max(matching, key=lambda rule: len(rule[0]))
    stem = word[: len(word) - len(suffix)]
    if _measure(stem) > min_measure:
        return stem + new
    return word


def _step_1a(word):
    if word.endswith("sses"):
        return word[:-2]
    if word.endswith("ies"):
        return word[:-2]
    if word.endswith("ss"):
        return word
    if word.endswith("s"):
        return word[:-1]
    return word


def _step_1b(word):
    if word.endswith("eed"):
        if _measure(word[:-3]) > 0:
            return word[:-1]
        return word
    for suffix in ("ed", "ing"):
        if word.endswith(suffix) and _has_vowel(word[: -len(suffix)]):
            word = word[: -len(suffix)]
            if word.endswith(("at", "bl", "iz")):
                return word + "e"
            if _ends_double_consonant(word) and word[-1] not in "lsz":
                return word[:-1]
            if _measure(word) == 1 and _ends_cvc(word):
                return word + "e"
            return word
    return word


def _step_1c(word):
    if word.endswith("y") and _has_vowel(word[:-1]):
        return word[:-1] + "i"
    return word


_STEP_2 = (
    ("ational", "ate"), ("tional", "tion"), ("enci", "ence"), ("anci", "ance"),
    ("izer", "ize"), ("abli", "able"), ("alli", "al"), ("entli", "ent"),
    ("eli", "e"), ("ousli", "ous"), ("ization", "ize"), ("ation", "ate"),
    ("ator", "ate"), ("alism", "al"), ("iveness", "ive"), ("fulness", "ful"),
    ("ousness", "ous"), ("aliti", "al"), ("iviti", "ive"), ("biliti", "ble"),
)

_STEP_3 = (
    ("icate", "ic"), ("ative", ""), ("alize", "al"), ("iciti", "ic"),
    ("ical", "ic"), ("ful", ""), ("ness", ""),
)

_STEP_4 = (
    "al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement", "ment",
    "ent", "ion", "ou", "ism", "ate", "iti", "ous", "ive", "ize",
)


def _step_4(word):
    matching = [suffix for suffix in _STEP_4 if word.endswith(suffix)]
    if not matching:
        return word
    suffix = max(matching, key=len)
    stem = word[: len(word) - len(suffix)]
    if suffix == "ion" and not stem.endswith(("s", "t")):
        return word
    if _measure(stem) > 1:
        return stem
    return word


def _step_5(word):
    if word.endswith("e"):
        stem = word[:-1]
        measure = _measure(stem)
        if measure > 1 or (measure == 1 and not _ends_cvc(stem)):
            word = stem
    if _measure(word) > 1 and _ends_double_consonant(word) and word.endswith("l"):
        word = word[:-1]
    return word


@lru_cache(maxsize=200_000)
def stem(word):
    """Return the Porter stem of a lowercase English word; other input is returned unchanged."""
    if len(word) <= 2 or not (word.isascii() and word.isalpha() and word.islower()):
        return word
    word = _step_1a(word)
    word = _step_1b(word)
    word = _step_1c(word)
    word = _replace_longest(word, _STEP_2, 0)
    word = _replace_longest(word, _STEP_3, 0)
    word = _step_4(word)
    return _step_5(word)