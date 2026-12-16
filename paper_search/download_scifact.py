"""Download and unpack the SciFact dataset (BEIR format) into data/scifact.

Run from the project root:
    python -m paper_search.download_scifact

If your computer cannot reach the server securely, download scifact.zip with
your browser and point the script at it:
    python -m paper_search.download_scifact --file path\\to\\scifact.zip

Either way, the zip is checked against a known checksum before anything is
unpacked, so a wrong or damaged file is never installed.
"""
import argparse
import hashlib
import ssl
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
# MD5 as published in the BEIR project's README. It is an integrity check
# (did the file arrive intact?), not a security feature.
EXPECTED_MD5 = "5f7d1de60b170fc8027bb7898e2efca1"

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
REQUIRED_FILES = ("corpus.jsonl", "queries.jsonl", "qrels/test.tsv")

CHUNK_SIZE = 1024 * 1024


class ChecksumError(RuntimeError):
    """The downloaded file does not match the expected checksum."""


class UnsafeArchiveError(RuntimeError):
    """The zip contains a path that would be written outside the target folder."""


def file_md5(path):
    digest = hashlib.md5(usedforsecurity=False)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_md5(path, expected):
    actual = file_md5(path)
    if actual != expected:
        raise ChecksumError(
            f"checksum mismatch: expected {expected}, got {actual}"
        )


def download(url, dest, opener=None, timeout=60):
    """Stream url into the file dest. An opener can be passed in for tests."""
    opener = opener or urllib.request.build_opener()
    request = urllib.request.Request(url, headers={"User-Agent": "paper-search-student-project"})
    with opener.open(request, timeout=timeout) as response, open(dest, "wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        received = 0
        while True:
            chunk = response.read(CHUNK_SIZE)
            if not chunk:
                break
            out.write(chunk)
            received += len(chunk)
            if total:
                print(f"\r  downloaded {received / 1e6:.1f} of {total / 1e6:.1f} MB", end="", flush=True)
        print()


def safe_extract(zip_path, dest):
    """Unzip, refusing any entry that would land outside dest ("zip slip")."""
    dest = Path(dest).resolve()
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            target = (dest / member.filename).resolve()
            if not target.is_relative_to(dest):
                raise UnsafeArchiveError(f"unsafe path in archive: {member.filename}")
        archive.extractall(dest)


def is_complete(dataset_dir):
    return all((Path(dataset_dir) / name).is_file() for name in REQUIRED_FILES)


def explain_download_failure(error):
    """Tell the user what went wrong and how to continue safely."""
    reason = getattr(error, "reason", error)
    print(f"ERROR: could not download the file ({reason}).", file=sys.stderr)
    if isinstance(reason, ssl.SSLCertVerificationError):
        print(
            "Your computer does not trust this server's certificate. "
            "Do NOT switch certificate checking off.",
            file=sys.stderr,
        )
    print("Safe workaround: open this link in your browser and save the file:", file=sys.stderr)
    print(f"  {URL}", file=sys.stderr)
    print("Then run (use the real path to the saved file):", file=sys.stderr)
    print("  python -m paper_search.download_scifact --file <path to scifact.zip>", file=sys.stderr)
    print("The checksum is still verified, so the file is checked either way.", file=sys.stderr)


def install(zip_path):
    """Check the zip's checksum, then unpack it. Returns an exit code."""
    try:
        verify_md5(zip_path, EXPECTED_MD5)
    except ChecksumError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        print("Nothing was unpacked. Do not continue: send me this message.", file=sys.stderr)
        return 1
    print("Checksum OK. Unpacking...")
    safe_extract(zip_path, DATA_DIR)
    dataset_dir = DATA_DIR / "scifact"
    if not is_complete(dataset_dir):
        print(f"ERROR: expected files are missing in {dataset_dir}", file=sys.stderr)
        return 1
    print(f"Done: {dataset_dir}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Download the SciFact dataset.")
    parser.add_argument("--force", action="store_true", help="download again even if the files exist")
    parser.add_argument("--file", help="use a scifact.zip you already downloaded, for example with your browser")
    args = parser.parse_args(argv)

    if args.file:
        zip_path = Path(args.file)
        if not zip_path.is_file():
            print(f"ERROR: file not found: {zip_path}", file=sys.stderr)
            return 1
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        return install(zip_path)

    dataset_dir = DATA_DIR / "scifact"
    if is_complete(dataset_dir) and not args.force:
        print(f"Already downloaded: {dataset_dir}")
        return 0

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DATA_DIR) as tmp:
        zip_path = Path(tmp) / "scifact.zip"
        print(f"Downloading {URL}")
        try:
            download(URL, zip_path)
        except (urllib.error.URLError, TimeoutError) as e:
            explain_download_failure(e)
            return 1
        return install(zip_path)


if __name__ == "__main__":
    sys.exit(main())