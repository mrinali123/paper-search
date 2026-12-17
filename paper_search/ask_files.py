"""Step 29, piece 4b: ask a question about YOUR OWN files (.txt, .md, .pdf).

Run from the project root (needs the model and your GEMINI_API_KEY in .env; the SciFact data is NOT needed):
    python -m paper_search.ask_files notes.txt paper.pdf -q "What dose was used?"
    python -m paper_search.ask_files --top 8 report.md -q "Who wrote the summary?"

Order of work (so a mistake fails in a moment, before the slow part):
    1. the question, --top, the number of files and the key are checked,
    2. the files are read and validated (upload_check.py: type, size, binary and PDF checks),
    3. the model is loaded, the files are cut into passages, repeats are dropped, the passages are embedded
       (this is the slow part),
    4. the best passages are found and sent to the LLM, the answer is checked (checked_answer.py).

Privacy: your files are read into memory only; nothing is written to disk. Only the few best passages (not the whole
files) are sent to Google Gemini to write the answer. The sources are listed as [number] [file.part] name:
"2.3" means part 3 of file 2.

The citation check is strict. It was tuned on answers that copy words from the sources. An answer that paraphrases
your files may be flagged even when it is right, so a flag means "look at the source", not "this is wrong".
"""
import argparse
import sys
from pathlib import Path

from paper_search.ask import format_answer
from paper_search.checked_answer import answer_and_check
from paper_search.download_model import MODEL_DIR
from paper_search.embedder import Embedder, ModelNotFoundError
from paper_search.llm import LlmError, make_client
from paper_search.rag import clean_question
from paper_search.rag_prompt import DEFAULT_PASSAGES, MAX_PASSAGES
from paper_search.upload_check import MAX_FILE_BYTES, MAX_FILES, UploadError, read_uploads
from paper_search.upload_index import build_upload_index


def read_files(paths):
    """Read the files from disk (at most MAX_FILE_BYTES + 1 bytes of each) and validate them. Returns a list of Upload."""
    if len(paths) > MAX_FILES:
        raise UploadError(f"Too many files (the limit is {MAX_FILES}).")
    files = []
    for text in paths:
        path = Path(text)
        if not path.is_file():
            raise ValueError(f"not a file: {text}")
        try:
            with path.open("rb") as handle:
                data = handle.read(MAX_FILE_BYTES + 1)
        except OSError as e:
            raise ValueError(f"cannot read {text}: {e.strerror or 'error'}") from None
        files.append((path.name, data))
    return read_uploads(files)


def summary_lines(index, checked):
    lines = [f"Searched {index.chunks} passage{'' if index.chunks == 1 else 's'} from {len(index.names)} "
             f"file{'' if len(index.names) == 1 else 's'}"
             + (f" ({index.duplicates} exact repeat{'' if index.duplicates == 1 else 's'} skipped)." if index.duplicates else ".")]
    lines.append("Files: " + ", ".join(f"{number} = {name}" for number, name in enumerate(index.names, start=1)))
    lines.append("Note: your files were read into memory only. Only the passages listed above (not the whole files) "
                 "were sent to Google Gemini.")
    report = checked.report
    if report.checked and not report.ok:
        lines.append("Note: the citation check is strict and was tuned on answers that copy the sources' words. "
                     "An answer that rephrases your files can be flagged even when it is right: read the source.")
    return lines


def main(argv=None, llm=None, embedder=None):
    parser = argparse.ArgumentParser(description="Ask a question about your own files.", allow_abbrev=False)
    parser.add_argument("files", nargs="+", help=f"the files to search (.txt, .md, .pdf; at most {MAX_FILES})")
    parser.add_argument("-q", "--question", required=True, help="your question")
    parser.add_argument("--top", type=int, default=DEFAULT_PASSAGES, help=f"how many passages to use (1 to {MAX_PASSAGES})")
    parser.add_argument("--model-dir", default=str(MODEL_DIR), help="folder with the model files")
    args = parser.parse_args(argv)

    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(errors="replace")

    def progress(done, total):
        print(f"Embedding passages: {done}/{total}", file=sys.stderr)

    try:
        question = clean_question(args.question)
        if not 1 <= args.top <= MAX_PASSAGES:
            raise ValueError(f"--top must be from 1 to {MAX_PASSAGES}")
        if len(args.files) > MAX_FILES:
            raise ValueError(f"too many files (the limit is {MAX_FILES})")
        if llm is None:
            llm = make_client()
        uploads = read_files(args.files)
        if embedder is None:
            embedder = Embedder.from_directory(args.model_dir, query_prefix="")
        index = build_upload_index(uploads, embedder, progress=progress)
        checked = answer_and_check(question, index.engine, index.corpus, llm, max_passages=args.top)
    except (ValueError, LlmError, ModelNotFoundError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(format_answer(checked))
    print()
    print("\n".join(summary_lines(index, checked)))
    return 0


if __name__ == "__main__":
    sys.exit(main())