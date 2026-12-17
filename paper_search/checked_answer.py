"""Step 27, piece 3: an answer from the LLM together with the result of the citation check.

rag.answer_question writes the answer (and says plainly that it is unverified). citations.check_citations looks at
the sentences and the numbers in brackets. This file puts the two together, so that every caller (the ask command
now, the web API later) gets both in one object and cannot forget the check.

    answer_and_check(question, engine, corpus, llm)  ->  CheckedAnswer(answer, report)

Order of work: the answer first (the question, the search and the LLM call all happen in answer_question; an
LlmError or ValueError from there is not caught here), then the check, which is plain code and never calls the
LLM or the internet.

What the report means:
    report.checked False   the LLM refused (or nothing was found), so there was no claim to check
    report.ok True         no sentence has a problem: every claim sentence cites a real source and the cited
                           sources contain at least 80% of its content words
    report.problems        the flagged sentences, each with its reason (uncited, invalid_citation, weak_support)
"ok" is NOT "true". The check compares words, not meaning; read the limits in citations.py.
"""
from dataclasses import dataclass

from paper_search.citations import SUPPORT_THRESHOLD, CitationReport, check_citations
from paper_search.rag import RagAnswer, answer_question
from paper_search.rag_prompt import DEFAULT_PASSAGES


@dataclass(frozen=True)
class CheckedAnswer:
    answer: RagAnswer
    report: CitationReport


def answer_and_check(question, engine, corpus, llm, max_passages=DEFAULT_PASSAGES, threshold=SUPPORT_THRESHOLD):
    """Answer a question and check the citations of the answer. Returns a CheckedAnswer."""
    answer = answer_question(question, engine, corpus, llm, max_passages=max_passages)
    return CheckedAnswer(answer, check_citations(answer.text, answer.passages, threshold))