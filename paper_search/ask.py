"""Step 26, piece 4: ask a question and get an answer written by the LLM from the best SciFact papers.

Run from the project root (needs the dataset, the model and your GEMINI_API_KEY in .env, see earlier steps):
    python -m paper_search.ask "Does vitamin D help bones?"
    python -m paper_search.ask --top 8 "What lowers cholesterol?"
    python -m paper_search.ask --engine bm25 "aspirin PGE2"

What is printed: the answer, then the numbered sources it was built from. The answer cites them as [1], [2] ...
Two honest notes are printed with it: the sources were sent to Google (when the LLM was called), and the
citations are not verified yet (step 27), so check an important claim against the source yourself.

Order of work: the question, --top and the key are checked first, so a typo fails in a moment and not after the
search index has been built.
"""
import argparse
import sys
from pathlib import Path

from paper_search.data import DatasetError, load_split
from paper_search.download_model import MODEL_DIR
from paper_search.embed_corpus import CACHE_DIR
from paper_search.embedder import ModelNotFoundError
from paper_search.llm import LlmError, make_client
from paper_search.rag import answer_question, clean_question
from paper_search.rag_prompt import DEFAULT_PASSAGES, MAX_PASSAGES
from paper_search.search_cli import DEFAULT_ENGINE, ENGINES, build_engine

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "data" / "scifact"
TITLE_WIDTH = 90


def format_answer(answer):
    """The text printed for a RagAnswer (plain ASCII punctuation, one line per source)."""
    lines = [f"Question: {answer.question}", "", "Answer:", answer.text, ""]
    if answer.passages:
        lines.append("Sources:")
        for passage in answer.passages:
            title = passage.title if len(passage.title) <= TITLE_WIDTH else passage.title[: TITLE_WIDTH - 3] + "..."
            lines.append(f"[{passage.number}] [{passage.doc_id}] {title}")
        lines.append("")
    if not answer.llm_called:
        lines.append("No source was found for this question, so nothing was sent to the LLM.")
    else:
        if answer.refused:
            lines.append("Note: the LLM says the sources above do not contain the answer.")
        if answer.truncated:
            lines.append("Note: the answer reached the length limit and may be cut off.")
        lines.append("Note: the sources above were sent to Google Gemini to write this answer.")
        lines.append("Note: citations are not verified yet (step 27). Check important claims in the source.")
    return "\n".join(lines)


def main(argv=None, llm=None):
    parser = argparse.ArgumentParser(description="Ask a question about the SciFact papers.", allow_abbrev=False)
    parser.add_argument("question", nargs="+", help="your question")
    parser.add_argument("--top", type=int, default=DEFAULT_PASSAGES, help=f"how many sources to use (1 to {MAX_PASSAGES})")
    parser.add_argument("--engine", choices=ENGINES, default=DEFAULT_ENGINE, help="search method (default: hybrid)")
    parser.add_argument("--dir", default=str(DEFAULT_DIR), help="dataset folder")
    parser.add_argument("--model-dir", default=str(MODEL_DIR), help="folder with the model files")
    parser.add_argument("--cache-dir", default=str(CACHE_DIR), help="where the document embeddings are kept")
    args = parser.parse_args(argv)

    # The console on Windows cannot show every character the LLM may write. Show "?" instead of crashing.
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(errors="replace")

    try:
        question = clean_question(" ".join(args.question))
        if not 1 <= args.top <= MAX_PASSAGES:
            raise ValueError(f"--top must be from 1 to {MAX_PASSAGES}")
        if llm is None:
            llm = make_client()
        split = load_split(args.dir, "test")
        engine = build_engine(args.engine, split.corpus, args.model_dir, args.cache_dir)
        answer = answer_question(question, engine, split.corpus, llm, max_passages=args.top)
    except (ValueError, LlmError, DatasetError, ModelNotFoundError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(format_answer(answer))
    return 0


if __name__ == "__main__":
    sys.exit(main())