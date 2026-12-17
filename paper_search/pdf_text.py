"""Step 29, piece 3: get the text out of a PDF, safely.

extract_pdf_text(data) starts pdf_worker.py in a separate process (see that file for why), gives it the bytes, waits at
most TIMEOUT_SECONDS, and returns the text. Every failure becomes a PdfError with a fixed sentence that is safe to
show a visitor. Nothing from inside the PDF is ever put in an error message.

What the parent adds on top of the worker:
  * the bytes must start with %PDF- (a file that merely CALLS itself a PDF is refused at once),
  * the process is started with an empty environment (only what Windows needs to start Python), in Python's
    isolated mode (-I), never through a shell,
  * if the worker takes longer than TIMEOUT_SECONDS it is killed. On Windows the python.exe of a virtual
    environment is a small launcher that starts the real Python as a CHILD process; killing only the launcher would
    leave the child running (and our wait would never end), so there the whole process tree is killed (taskkill /T),
    and we never wait more than a few seconds for the dead worker's pipes to close,
  * the output is capped, and a PDF with no text at all (a scan: a picture of text) is refused,
    because we do not do OCR.
Limits: only PDFs with real text inside work. Complicated layouts (columns, tables) may come out in a strange
order. That is a limit of text extraction, not something this file can fix.
"""
import os
import subprocess
import sys
from pathlib import Path

WORKER = Path(__file__).with_name("pdf_worker.py")
MAX_PAGES = 100
MAX_CHARS = 2_000_000
MAX_OUTPUT_BYTES = 4 * MAX_CHARS + 1024
TIMEOUT_SECONDS = 20

NOT_A_PDF = "This file is not a PDF."
UNREADABLE = "This PDF could not be read. It may be damaged."
ENCRYPTED = "This PDF is password-protected. Remove the password and try again."
TOO_LONG = "This PDF contains too much text."
TOO_SLOW = "Reading this PDF took too long."
NO_TEXT = "This PDF has no readable text. It may be a scan (a picture of text), which is not supported."
UNAVAILABLE = "PDF files cannot be read right now."

_WINDOWS = sys.platform == "win32"
_CLEANUP_SECONDS = 5


class PdfError(ValueError):
    """A PDF was refused. The message is fixed text, safe to show."""


def _too_many_pages():
    return f"This PDF has too many pages (the limit is {MAX_PAGES})."


def _worker_environment():
    """Nothing from our environment (it holds the API key), except what Windows needs to start Python."""
    return {key: os.environ[key] for key in ("SYSTEMROOT", "SYSTEMDRIVE") if key in os.environ}


def _kill(process):
    """Stop the worker and anything it started."""
    if _WINDOWS:
        try:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True, timeout=_CLEANUP_SECONDS)
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        process.kill()
    except OSError:
        pass
    try:
        process.communicate(timeout=_CLEANUP_SECONDS)
    except (subprocess.SubprocessError, OSError, ValueError):
        pass


def extract_pdf_text(data, timeout=TIMEOUT_SECONDS):
    """The text of a PDF as a string, or PdfError."""
    if not isinstance(data, bytes):
        raise TypeError(f"the PDF data must be bytes, got {type(data).__name__}")
    if not data.startswith(b"%PDF-"):
        raise PdfError(NOT_A_PDF)
    if not sys.executable:
        raise PdfError(UNAVAILABLE)
    try:
        process = subprocess.Popen(
            [sys.executable, "-I", str(WORKER), str(MAX_PAGES), str(MAX_CHARS)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_worker_environment(), shell=False,
        )
    except OSError:
        raise PdfError(UNAVAILABLE) from None
    try:
        output, _ = process.communicate(data, timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill(process)
        raise PdfError(TOO_SLOW) from None
    except BaseException:
        _kill(process)
        raise
    if process.returncode == 3:
        raise PdfError(ENCRYPTED)
    if process.returncode == 4:
        raise PdfError(_too_many_pages())
    if process.returncode == 5:
        raise PdfError(TOO_LONG)
    if process.returncode != 0:
        raise PdfError(UNREADABLE)
    if len(output) > MAX_OUTPUT_BYTES:
        raise PdfError(TOO_LONG)
    text = output.decode("utf-8", errors="replace")
    if not any(ch.isalnum() for ch in text):
        raise PdfError(NO_TEXT)
    return text