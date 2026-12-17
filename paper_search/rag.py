"""Step 26, piece 3: answer a question from the search results, with the LLM.

The steps, in order:
    1. clean and check the question (before anything is searched or sent anywhere)
    2. search for the best passages (hybrid search from the earlier steps)
    3. no passages found -> answer "I can't answer this from the provided sources." WITHOUT calling the LLM
    4. build the prompt (rag_prompt.py) and ask the LLM (llm.py)
    5. return the answer together with the sources it was given

The answer is NOT checked here. The LLM was told to cite sources like [1], but nothing has verified that the
citations are real or that they support what is said. That is step 27. Until then treat `text` as unverified.

The two things this file talks to are passed in, so tests can use fakes and never touch the internet:
    engine.search(query, top_k) -> [(doc_id, score), ...]       (any searcher from the earlier steps)
    llm.generate(prompt)        -> object with .text and .truncated   (llm.GeminiClient)
"""
from dataclasses import dataclass

from paper_search.rag_prompt import (
    DEFAULT_PASSAGES,
    MAX_PASSAGES,
    MAX_QUESTION_CHARS,
    NO_ANSWER,
    build_prompt,
    make_passages,
)


@dataclass(frozen=True)
class RagAnswer:
    question: str        # the cleaned question
    text: str            # the answer; unverified (see above). NO_ANSWER if nothing could be answered
    passages: tuple      # the numbered sources the LLM was given (empty if nothing was found)
    refused: bool        # True: nothing found, or the LLM said the sources do not contain the answer
    truncated: bool      # True: the LLM hit its length limit, so the answer may be cut off
    llm_called: bool     # False when nothing was found, so no text left this computer


def clean_question(question):
    """The question with whitespace flattened. Raises ValueError if it is not text, empty or too long."""
    if not isinstance(question, str):
        raise ValueError("the question must be text")
    question = " ".join(question.split())
    if not question:
        raise ValueError("the question is empty")
    if len(question) > MAX_QUESTION_CHARS:
        raise ValueError(f"the question is longer than {MAX_QUESTION_CHARS} characters")
    return question


def is_refusal(text):
    """True if the LLM's whole answer is the agreed refusal sentence (ignoring case, spaces, quotes, final dot)."""
    def normal(value):
        return " ".join(value.split()).strip(" \t\r\n\"'`*").rstrip(".").casefold()
    return normal(text) == normal(NO_ANSWER)


def answer_question(question, engine, corpus, llm, max_passages=DEFAULT_PASSAGES):
    """Search, build the prompt, ask the LLM. Returns a RagAnswer. LlmError from the LLM is not caught here."""
    question = clean_question(question)
    if isinstance(max_passages, bool) or not isinstance(max_passages, int) or not 1 <= max_passages <= MAX_PASSAGES:
        raise ValueError(f"max_passages must be a whole number from 1 to {MAX_PASSAGES}, not {max_passages!r}")
    results = engine.search(question, max_passages)
    if not results:
        return RagAnswer(question, NO_ANSWER, (), True, False, False)
    passages = make_passages(results, corpus, max_passages)
    reply = llm.generate(build_prompt(question, passages))
    return RagAnswer(question, reply.text, tuple(passages), is_refusal(reply.text), reply.truncated, True)