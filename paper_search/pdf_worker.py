"""Step 29, piece 3: the program that reads ONE pdf. It runs in its own process, started by pdf_text.py.

Why a separate process: a PDF is a complicated file from a stranger, and the library that reads it (pypdf) is
complicated code. Libraries like it sometimes have bugs that a crafted file can trigger: an endless loop, or a file that
swallows all the memory. In its own process, such a file can only hurt this small worker: the parent kills it after
a time limit, and gives it no secrets (an empty environment, so it cannot read GEMINI_API_KEY).

Protocol (nothing else is ever sent back, so no text from a bad file can leak into an error):
    run:     python -I pdf_worker.py MAX_PAGES MAX_CHARS      (the PDF bytes arrive on standard input)
    output:  the text of the pages, joined by blank lines, as UTF-8 on standard output
    exit 0   fine
    exit 2   the file could not be read (damaged, or anything unexpected)
    exit 3   the PDF is encrypted (never decrypted: we do not try passwords)
    exit 4   it has more than MAX_PAGES pages
    exit 5   its text is longer than MAX_CHARS characters
On Linux and macOS the worker also caps its own memory at 1 GB. Windows has no such simple cap, so there the time
limit and the size limits are the protection.
"""
import io
import sys

EXIT_FAILED = 2
EXIT_ENCRYPTED = 3
EXIT_PAGES = 4
EXIT_TEXT = 5
MEMORY_LIMIT_BYTES = 1024 * 1024 * 1024


def _limit_memory():
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (MEMORY_LIMIT_BYTES, MEMORY_LIMIT_BYTES))
    except (ImportError, ValueError, OSError):
        pass


def main(argv):
    try:
        max_pages, max_chars = int(argv[1]), int(argv[2])
    except (IndexError, ValueError):
        return EXIT_FAILED
    _limit_memory()
    try:
        data = sys.stdin.buffer.read()
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            return EXIT_ENCRYPTED
        if len(reader.pages) > max_pages:
            return EXIT_PAGES
        parts = []
        total = 0
        for page in reader.pages:
            text = page.extract_text() or ""
            total += len(text)
            if total > max_chars:
                return EXIT_TEXT
            parts.append(text)
        sys.stdout.buffer.write("\n\n".join(parts).encode("utf-8", errors="replace"))
        sys.stdout.buffer.flush()
        return 0
    except Exception:
        return EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main(sys.argv))