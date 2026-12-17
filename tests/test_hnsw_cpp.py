"""Compile and run the standalone C++ tests for hnsw.hpp (paper_search/native/hnsw_tests.cpp).

The C++ tests are a small program of their own (no test library). This file builds it with the same
compiler that build_native finds, runs it, and fails if the build prints any warning, if the program
fails, or if it did not run the expected number of tests.

Set the environment variable PS_SANITIZE=1 to build with AddressSanitizer and UndefinedBehaviorSanitizer
(g++ or clang++ on Linux or macOS; MinGW on Windows does not have them).
"""
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from paper_search.build_native import BuildError, find_compiler

NATIVE_DIR = Path(__file__).resolve().parent.parent / "paper_search" / "native"
TEST_SOURCE = NATIVE_DIR / "hnsw_tests.cpp"
MINIMUM_TESTS = 26


def compiler_available():
    try:
        find_compiler()
        return True
    except BuildError:
        return False


def compile_command(kind, compiler, source, output, sanitize=False):
    if kind == "msvc":
        return [compiler, "/nologo", "/std:c++17", "/O2", "/W4", "/EHsc",
                f"/Fo{Path(output).parent}{os.sep}", f"/Fe{output}", str(source)]
    command = [compiler, "-std=c++17", "-O2", "-g", "-Wall", "-Wextra", "-Wpedantic"]
    if sanitize:
        command += ["-fsanitize=address,undefined", "-fno-sanitize-recover=undefined"]
    return command + ["-o", str(output), str(source)]


@unittest.skipUnless(compiler_available(), "no C++ compiler on this computer")
class HnswCppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.addClassCleanup(cls.folder.cleanup)
        kind, compiler = find_compiler()
        suffix = ".exe" if sys.platform.startswith("win") else ""
        cls.exe = Path(cls.folder.name) / f"hnsw_tests{suffix}"
        command = compile_command(kind, compiler, TEST_SOURCE, cls.exe, sanitize=os.environ.get("PS_SANITIZE") == "1")
        cls.compile_result = subprocess.run(command, capture_output=True, text=True, cwd=cls.folder.name)
        cls.compile_command = command
        cls.run_result = None
        if cls.compile_result.returncode == 0:
            cls.run_result = subprocess.run([str(cls.exe)], capture_output=True, text=True, timeout=600)

    def test_the_tests_compile(self):
        self.assertEqual(self.compile_result.returncode, 0,
                         msg=f"{' '.join(self.compile_command)}\n{self.compile_result.stderr}")

    def test_compiling_prints_no_warnings(self):
        output = self.compile_result.stdout + self.compile_result.stderr
        self.assertNotIn("warning", output.lower(), msg=output)

    def test_all_cpp_tests_pass(self):
        self.assertIsNotNone(self.run_result, "the C++ tests did not compile")
        report = f"stdout:\n{self.run_result.stdout}\nstderr:\n{self.run_result.stderr}"
        self.assertEqual(self.run_result.returncode, 0, msg=report)
        match = re.search(r"RESULT tests=(\d+) checks=(\d+) failures=(\d+)", self.run_result.stdout)
        self.assertIsNotNone(match, msg=report)
        tests, checks, failures = (int(x) for x in match.groups())
        self.assertEqual(failures, 0, msg=report)
        self.assertGreaterEqual(tests, MINIMUM_TESTS, msg="some C++ tests are no longer being run")
        self.assertGreater(checks, 1000, msg=report)


if __name__ == "__main__":
    unittest.main()