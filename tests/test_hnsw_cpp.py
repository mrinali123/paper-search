"""Compile and run the standalone C++ test programs in paper_search/native/.

  hnsw_tests.cpp     tests for hnsw.hpp, the HNSW index itself
  c_api_tests.cpp    tests for hnsw_c_api.hpp, the plain-C interface that Python calls

Each is a small program of its own (no test library). This file builds each with the same compiler that
build_native finds, runs it, and fails if the build prints any warning, if the program fails, or if it
did not run the expected number of tests.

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
# program source -> the fewest tests it must report (so that tests cannot silently stop being run)
PROGRAMS = {
    "hnsw_tests.cpp": 26,
    "c_api_tests.cpp": 13,
}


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
class CppProgramTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.addClassCleanup(cls.folder.cleanup)
        kind, compiler = find_compiler()
        suffix = ".exe" if sys.platform.startswith("win") else ""
        sanitize = os.environ.get("PS_SANITIZE") == "1"
        cls.compiled = {}
        cls.ran = {}
        for name in PROGRAMS:
            exe = Path(cls.folder.name) / f"{Path(name).stem}{suffix}"
            command = compile_command(kind, compiler, NATIVE_DIR / name, exe, sanitize)
            compile_result = subprocess.run(command, capture_output=True, text=True, cwd=cls.folder.name)
            cls.compiled[name] = (command, compile_result)
            cls.ran[name] = None
            if compile_result.returncode == 0:
                cls.ran[name] = subprocess.run([str(exe)], capture_output=True, text=True, timeout=600)

    def test_the_programs_compile(self):
        for name, (command, result) in self.compiled.items():
            with self.subTest(program=name):
                self.assertEqual(result.returncode, 0, msg=f"{' '.join(command)}\n{result.stderr}")

    def test_compiling_prints_no_warnings(self):
        for name, (_, result) in self.compiled.items():
            with self.subTest(program=name):
                output = result.stdout + result.stderr
                self.assertNotIn("warning", output.lower(), msg=output)

    def test_all_cpp_tests_pass(self):
        for name, minimum in PROGRAMS.items():
            with self.subTest(program=name):
                result = self.ran[name]
                self.assertIsNotNone(result, "the program did not compile")
                report = f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
                self.assertEqual(result.returncode, 0, msg=report)
                match = re.search(r"RESULT tests=(\d+) checks=(\d+) failures=(\d+)", result.stdout)
                self.assertIsNotNone(match, msg=report)
                tests, checks, failures = (int(x) for x in match.groups())
                self.assertEqual(failures, 0, msg=report)
                self.assertGreaterEqual(tests, minimum, msg="some C++ tests are no longer being run")
                self.assertGreater(checks, 100, msg=report)


if __name__ == "__main__":
    unittest.main()