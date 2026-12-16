"""Download the embedding model and check every file before it is used.

Run from the project root:
    python -m paper_search.download_model

The model is BAAI/bge-small-en-v1.5 (MIT license, 33 million parameters, 384
numbers per text). It is pinned to one exact commit of its Hugging Face
repository, so everybody gets byte-for-byte the same model, today and in a year.

Only two files are needed, and each is checked against a known fingerprint:
  onnx/model.onnx   the network itself (about 133 MB), checked with SHA-256
  tokenizer.json    turns text into numbers (about 0.7 MB), checked with the
                    "git blob" SHA-1 that Hugging Face publishes for small files

A file that fails the check is never kept. If the download fails (for example
the certificate problem you saw in step 1), the script prints the web addresses
so you can save the files with your browser into the models folder, and then
you simply run the script again: it checks the files you saved.

The model file is ONNX, a plain data format. Unlike Python "pickle" files
(pytorch_model.bin), loading it cannot run code hidden inside the file.
"""
import argparse
import hashlib
import os
import ssl
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from paper_search.download_scifact import CHUNK_SIZE, download

REPO = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
BASE_URL = "https://huggingface.co"
MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "bge-small-en-v1.5"


class ModelFileError(RuntimeError):
    """A model file is the wrong size or does not match its fingerprint."""


@dataclass(frozen=True)
class ModelFile:
    name: str      # file name inside the local model folder
    remote: str    # path inside the Hugging Face repository
    size: int      # exact size in bytes
    kind: str      # "sha256" or "git-sha1"
    digest: str    # expected fingerprint (hex)


FILES = (
    ModelFile(
        name="model.onnx",
        remote="onnx/model.onnx",
        size=133093490,
        kind="sha256",
        digest="828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
    ),
    ModelFile(
        name="tokenizer.json",
        remote="tokenizer.json",
        size=711396,
        kind="git-sha1",
        digest="688882a79f44442ddc1f60d70334a7ff5df0fb47",
    ),
)


def file_url(model_file, base_url=BASE_URL, repo=REPO, revision=REVISION):
    return f"{base_url}/{repo}/resolve/{revision}/{model_file.remote}"


def fingerprint(path, kind):
    """Hex fingerprint of a file: "sha256", or "git-sha1" (what `git hash-object` prints)."""
    size = os.path.getsize(path)
    if kind == "sha256":
        digest = hashlib.sha256()
    elif kind == "git-sha1":
        digest = hashlib.sha1(usedforsecurity=False)
        digest.update(b"blob %d\0" % size)
    else:
        raise ValueError(f"unknown fingerprint kind: {kind}")
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_file(path, model_file):
    """Raise ModelFileError unless the file has the expected size and fingerprint."""
    actual_size = os.path.getsize(path)
    if actual_size != model_file.size:
        raise ModelFileError(
            f"{model_file.name}: expected {model_file.size} bytes, found {actual_size}"
        )
    actual = fingerprint(path, model_file.kind)
    if actual != model_file.digest:
        raise ModelFileError(
            f"{model_file.name}: fingerprint mismatch (expected {model_file.digest}, got {actual})"
        )


def is_verified(path, model_file):
    if not Path(path).is_file():
        return False
    try:
        verify_file(path, model_file)
    except ModelFileError:
        return False
    return True


def print_manual_instructions(missing, model_dir, base_url):
    print("Safe workaround: save these files with your browser:", file=sys.stderr)
    for model_file in missing:
        print(f"  {file_url(model_file, base_url)}", file=sys.stderr)
        print(f"     save it as: {Path(model_dir) / model_file.name}", file=sys.stderr)
    print("Then run this command again. It checks the files you saved.", file=sys.stderr)


def fetch_all(model_dir=MODEL_DIR, files=FILES, base_url=BASE_URL, opener=None, timeout=60):
    """Make sure every model file is present and verified. Returns an exit code."""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    problems = []
    for model_file in files:
        target = model_dir / model_file.name
        if is_verified(target, model_file):
            print(f"ok       {model_file.name} (already here, fingerprint matches)")
            continue
        partial = model_dir / (model_file.name + ".part")
        print(f"fetching {model_file.name} ({model_file.size / 1e6:.1f} MB)")
        try:
            download(file_url(model_file, base_url), partial, opener=opener, timeout=timeout)
            verify_file(partial, model_file)
        except ModelFileError as e:
            partial.unlink(missing_ok=True)
            print(f"ERROR: {e}", file=sys.stderr)
            print("The downloaded file was thrown away. Do not use it: send me this message.", file=sys.stderr)
            return 1
        except (urllib.error.URLError, TimeoutError) as e:
            partial.unlink(missing_ok=True)
            reason = getattr(e, "reason", e)
            print(f"ERROR: could not download {model_file.name} ({reason}).", file=sys.stderr)
            if isinstance(reason, ssl.SSLCertVerificationError):
                print(
                    "Your computer does not trust this server's certificate. "
                    "Do NOT switch certificate checking off.",
                    file=sys.stderr,
                )
            problems.append(model_file)
            continue
        os.replace(partial, target)
        print(f"ok       {model_file.name} (downloaded, fingerprint matches)")
    if problems:
        print_manual_instructions(problems, model_dir, base_url)
        return 1
    print(f"Model ready in {model_dir}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Download and verify the embedding model.")
    parser.add_argument("--dir", default=str(MODEL_DIR), help="folder to put the model in")
    args = parser.parse_args(argv)
    return fetch_all(args.dir)


if __name__ == "__main__":
    sys.exit(main())