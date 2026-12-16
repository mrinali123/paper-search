"""An inverted index: for every word, the list of documents that contain it.

Without an index, answering "which documents contain 'cholesterol'?" means
reading all 5,183 documents. With an index it is one dictionary lookup that
returns exactly the documents that matter.

What is stored (everything BM25 needs, nothing else):
  postings[term]   tuple of (doc_id, term_frequency) pairs, one per document
                   that contains the term, in corpus order
  doc_length[doc]  how many tokens the document has
  num_docs         number of documents
  avg_doc_length   mean of the document lengths
  tokenizer        the function that turned the documents into tokens

The index keeps its tokenizer because queries must be tokenized the same way
the documents were. BM25 reads it from here, so the two cannot differ.

Document frequency (df) is the number of documents that contain the term, which
is simply the length of its postings.

A document that has no tokens at all (for example one made only of stop words)
still counts in num_docs, with length 0. It never appears in any postings.
"""
from collections import Counter

from paper_search.tokenizer import tokenize


class InvertedIndex:
    def __init__(self, postings, doc_lengths, tokenizer=tokenize):
        self._postings = postings
        self._doc_lengths = doc_lengths
        self.tokenizer = tokenizer
        total = sum(doc_lengths.values())
        self.avg_doc_length = total / len(doc_lengths)

    @classmethod
    def build(cls, corpus, tokenizer=tokenize):
        """Build an index from {doc_id: Document}. Uses doc.full_text (title + abstract)."""
        if not corpus:
            raise ValueError("cannot build an index from an empty corpus")
        postings = {}
        doc_lengths = {}
        for doc_id, doc in corpus.items():
            tokens = tokenizer(doc.full_text)
            doc_lengths[doc_id] = len(tokens)
            for term, frequency in Counter(tokens).items():
                postings.setdefault(term, []).append((doc_id, frequency))
        frozen = {term: tuple(entries) for term, entries in postings.items()}
        return cls(frozen, doc_lengths, tokenizer)

    @property
    def num_docs(self):
        return len(self._doc_lengths)

    @property
    def vocabulary_size(self):
        return len(self._postings)

    def terms(self):
        return self._postings.keys()

    def postings(self, term):
        """(doc_id, term_frequency) pairs for the term; empty if the term is unknown."""
        return self._postings.get(term, ())

    def doc_freq(self, term):
        return len(self._postings.get(term, ()))

    def doc_length(self, doc_id):
        return self._doc_lengths[doc_id]