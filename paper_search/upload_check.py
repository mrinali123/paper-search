"""Step 29, piece 2: decide whether an uploaded file is acceptable, and turn it into clean text.

Everything about an upload comes from a stranger: its name, its size, its "type" and its bytes. Nothing is trusted.
This file never touches the disk (a file name is never used as a path, so "../../x" can do nothing), never runs
anything, and never shows a stranger's text in an error message.

Checks, in this order (the cheap ones first):
  1. How many files and how many bytes in total (MAX_FILES, MAX_TOTAL_BYTES), and each file's size (MAX_FILE_BYTES).
  2. The NAME. Only the last part is kept ("a/b\\c.txt" -> "c.txt"). A name with a control character (NUL, a newline, a
     right-to-left override that makes "txt.exe" look like "exe.txt") is refused. Characters other than letters,
     digits, space and . _ - ( ) become "_". At most 255 characters in, 100 out.
  3. The TYPE. Decided by the last extension of the name only, from the whitelist ALLOWED_TYPES (.txt .md .pdf).
     "x.txt.exe" is an .exe. Case does not matter. The extension is only a first filter: the bytes are checked as well.
  4. The BYTES. For .txt and .md: a file that starts like a PDF, a zip/Office file, a program or an image is refused.
     The bytes must decode as UTF-8 (a BOM is fine) or as UTF-16 with a BOM (Windows Notepad's "Unicode"). A NUL
     character, or more than 1% other control characters, means it is binary: refused.
     For .pdf: the bytes must start with %PDF-, and the text is read by pdf_text.py in a separate process
     (time limit, page limit, no password-protected files, no scans). A PDF's text may hold stray control
     characters, so the binary-file rules above are not applied to it; control characters are still turned into spaces.
  5. CLEANING. Other control characters become a space. Invisible "format" characters are removed: they can hide
     instructions inside a document that no person can see ("tag" characters U+E0000..) or fake how a text reads.
     Line and paragraph separators become newlines.
  6. The text must contain at least one letter or digit.

Markdown is kept as plain text. It is never rendered here. Whoever shows it later must escape it.
Limits to remember: the 1% rule and the whitelist are filters, not proof that a file is harmless.
"""
import unicodedata
from dataclasses import dataclass

from paper_search.pdf_text import PdfError, extract_pdf_text

MAX_FILES = 5
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_TOTAL_BYTES = 5 * 1024 * 1024
MAX_NAME_IN = 255
MAX_NAME_OUT = 100
ALLOWED_TYPES = (".txt", ".md", ".pdf")
CONTROL_LIMIT = 0.01

BINARY_STARTS = (b"%PDF-", b"PK\x03\x04", b"MZ\x90\x00", b"\x7fELF", b"\x89PNG", b"\xff\xd8\xff", b"GIF87a", b"GIF89a",
                 b"\xd0\xcf\x11\xe0", b"Rar!\x1a\x07")
_KEEP_IN_NAME = " ._-()"


class UploadError(ValueError):
    """An upload was refused. The message is safe to show: it never contains the file's content."""


@dataclass(frozen=True)
class Upload:
    name: str      # cleaned display name, never used as a path
    text: str      # cleaned text


def _type_list():
    return ", ".join(ALLOWED_TYPES[:-1]) + " or " + ALLOWED_TYPES[-1]


def clean_name(name):
    """The safe display name for an uploaded file name, or UploadError."""
    if not isinstance(name, str):
        raise UploadError("The file name is missing.")
    if len(name) > MAX_NAME_IN:
        raise UploadError("The file name is too long.")
    if any(unicodedata.category(ch) in ("Cc", "Cf") for ch in name):
        raise UploadError("The file name contains characters that are not allowed.")
    last = name.replace("\\", "/").split("/")[-1]
    cleaned = "".join(ch if (ch.isalnum() or ch in _KEEP_IN_NAME) else "_" for ch in last)
    cleaned = " ".join(cleaned.split())
    if not cleaned.strip(". _-"):
        raise UploadError("The file name is not valid.")
    if len(cleaned) > MAX_NAME_OUT:
        dot = cleaned.rfind(".")
        extension = cleaned[dot:] if 0 < dot and len(cleaned) - dot <= 10 else ""
        cleaned = cleaned[: MAX_NAME_OUT - len(extension)] + extension
    return cleaned


def file_type(clean):
    """The lower-case extension of a cleaned name if it is allowed, else UploadError."""
    dot = clean.rfind(".")
    extension = clean[dot:].lower() if dot > 0 else ""
    if extension not in ALLOWED_TYPES:
        raise UploadError(f"This file type is not allowed. Use {_type_list()}.")
    return extension


def _decode(data):
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return data.decode("utf-16")
        except UnicodeDecodeError:
            raise UploadError("The file is not valid text. Save it as UTF-8 and try again.") from None
    if data.startswith(BINARY_STARTS):
        raise UploadError("This looks like a binary file, not plain text.")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise UploadError("The file is not valid UTF-8 text. Save it as UTF-8 and try again.") from None


def _clean_text(text, from_pdf=False):
    if "\x00" in text and not from_pdf:
        raise UploadError("This looks like a binary file, not plain text.")
    kept = []
    controls = 0
    for ch in text:
        category = unicodedata.category(ch)
        if category == "Cf":
            continue
        if category == "Cc" and ch not in "\t\n\r":
            controls += 1
            kept.append(" ")
        elif ch in "\u2028\u2029":
            kept.append("\n")
        else:
            kept.append(ch)
    if controls > CONTROL_LIMIT * len(text) and not from_pdf:
        raise UploadError("This looks like a binary file, not plain text.")
    return "".join(kept)


def read_upload(filename, data):
    """Check one file and return Upload(name, text). Raises UploadError with a message that is safe to show."""
    if not isinstance(data, bytes):
        raise TypeError(f"the file data must be bytes, got {type(data).__name__}")
    if not data:
        raise UploadError("The file is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise UploadError(f"The file is too large (the limit is {MAX_FILE_BYTES // (1024 * 1024)} MB).")
    name = clean_name(filename)
    if file_type(name) == ".pdf":
        try:
            text = _clean_text(extract_pdf_text(data), from_pdf=True)
        except PdfError as e:
            raise UploadError(str(e)) from None
    else:
        text = _clean_text(_decode(data))
    if not any(ch.isalnum() for ch in text):
        raise UploadError("The file has no readable text.")
    return Upload(name, text)


def read_uploads(files):
    """Check a batch of (filename, bytes) pairs. Returns a list of Upload. One bad file refuses the whole batch."""
    files = list(files)
    if not files:
        raise UploadError("No files were uploaded.")
    if len(files) > MAX_FILES:
        raise UploadError(f"Too many files (the limit is {MAX_FILES}).")
    total = sum(len(data) for _, data in files if isinstance(data, bytes))
    if total > MAX_TOTAL_BYTES:
        raise UploadError(f"The files are too large together (the limit is {MAX_TOTAL_BYTES // (1024 * 1024)} MB).")
    uploads = []
    for number, (filename, data) in enumerate(files, start=1):
        try:
            uploads.append(read_upload(filename, data))
        except UploadError as e:
            raise UploadError(f"File {number}: {e}") from None
    return uploads