"""Compile the C++ library: python -m paper_search.build_native

Finds a C++ compiler on this computer, compiles paper_search/native/paper_search_native.cpp into a
shared library (.dll on Windows, .so on Linux, .dylib on macOS) inside the build/ folder, and prints
where it put it. Run it once, and again whenever the C++ source changes.

Which compiler: the CXX environment variable if you set it, otherwise the first of g++, clang++,
c++ (GNU-style) or cl (Microsoft Visual C++) found on the PATH. On Windows, cl only works from a
"Developer PowerShell for Visual Studio" window (that is what puts it on the PATH).

The build/ folder gets a .gitignore containing "*", so nothing built can be committed by accident.
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE = PROJECT_ROOT / "paper_search" / "native" / "paper_search_native.cpp"
BUILD_DIR = PROJECT_ROOT / "build"
LIBRARY_STEM = "paper_search_native"
GNU_COMPILERS = ("g++", "clang++", "c++")
MSVC_COMPILER = "cl"


class BuildError(Exception):
    """The library could not be built (no compiler, compile error, or no output)."""


def library_filename(platform=None):
    platform = platform or sys.platform
    if platform.startswith("win"):
        return f"{LIBRARY_STEM}.dll"
    if platform == "darwin":
        return f"lib{LIBRARY_STEM}.dylib"
    return f"lib{LIBRARY_STEM}.so"


def _kind_of(path):
    name = Path(path).name.lower()
    stem = name[:-4] if name.endswith(".exe") else name
    return "msvc" if stem == MSVC_COMPILER else "gnu"


def find_compiler(env=None, which=shutil.which):
    """Return (kind, path) for the compiler to use; kind is "gnu" or "msvc". Raises BuildError if none."""
    env = os.environ if env is None else env
    requested = env.get("CXX", "").strip()
    if requested:
        found = which(requested)
        if not found:
            raise BuildError(f"the CXX environment variable names {requested!r}, which was not found on the PATH")
        return _kind_of(found), found
    for name in GNU_COMPILERS:
        found = which(name)
        if found:
            return "gnu", found
    found = which(MSVC_COMPILER)
    if found:
        return "msvc", found
    raise BuildError(
        "no C++ compiler found (looked for g++, clang++, c++ and cl). Install one, or on Windows open a "
        "Developer PowerShell for Visual Studio, or set the CXX environment variable to your compiler."
    )


def compile_command(kind, compiler, source, output, platform=None):
    """The command line that builds `source` into the shared library `output`."""
    platform = platform or sys.platform
    source, output = str(source), str(output)
    if kind == "msvc":
        # /LD builds a DLL, /MT links the runtime in (so the DLL needs no extra files),
        # /Fo keeps the intermediate .obj next to the output.
        object_dir = str(Path(output).parent) + os.sep
        return [compiler, "/nologo", "/std:c++17", "/O2", "/W4", "/EHsc", "/MT", "/LD",
                f"/Fo{object_dir}", f"/Fe{output}", source]
    command = [compiler, "-std=c++17", "-O3", "-Wall", "-Wextra", "-shared", "-fvisibility=hidden"]
    if platform.startswith("win"):
        # link the compiler's runtime in, so Python does not have to find extra DLLs
        command += ["-static-libgcc", "-static-libstdc++"]
    else:
        command += ["-fPIC"]
    return command + ["-o", output, source]


def build(output_dir=BUILD_DIR, source=SOURCE, env=None, which=shutil.which, runner=subprocess.run, platform=None):
    """Compile the library and return the path to it. Raises BuildError on any failure."""
    source = Path(source)
    if not source.is_file():
        raise BuildError(f"C++ source not found: {source}")
    kind, compiler = find_compiler(env, which)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / ".gitignore").write_text("*\n", encoding="utf-8")
    output = output_dir / library_filename(platform)
    if output.exists():
        output.unlink()  # never mistake an old build for the result of this one
    command = compile_command(kind, compiler, source, output, platform)
    try:
        result = runner(command, capture_output=True, text=True, cwd=str(output_dir))
    except OSError as e:
        raise BuildError(f"could not run the compiler {compiler}: {e}") from e
    if result.returncode != 0:
        raise BuildError(f"compiling failed ({' '.join(command)}):\n{result.stderr or result.stdout}")
    if not output.is_file():
        raise BuildError(f"the compiler finished without errors but {output} was not created")
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compile the C++ library.")
    parser.add_argument("--output-dir", default=str(BUILD_DIR), help="where to put the library")
    args = parser.parse_args(argv)
    try:
        kind, compiler = find_compiler()
        print(f"compiler: {compiler} ({kind})")
        path = build(args.output_dir)
    except BuildError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(f"built: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())