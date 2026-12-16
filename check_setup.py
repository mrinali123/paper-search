"""Run this after setup to confirm your environment is ready."""
import sys

MIN_PYTHON = (3, 10)


def main():
    ok = True

    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    if (version.major, version.minor) < MIN_PYTHON:
        print(f"FAIL: need Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]} or newer")
        ok = False

    in_venv = sys.prefix != sys.base_prefix
    print(f"Inside virtual environment: {in_venv}")
    if not in_venv:
        print("FAIL: activate the virtual environment first (.venv)")
        ok = False

    try:
        import numpy as np
        a = np.array([1.0, 0.0])
        b = np.array([1.0, 1.0])
        cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
        print(f"numpy {np.__version__} works (cosine test = {cos:.4f}, expected 0.7071)")
    except ImportError:
        print("FAIL: numpy is not installed. Run: pip install -r requirements.txt")
        ok = False

    print("READY" if ok else "NOT READY")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()