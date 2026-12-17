import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from paper_search import build_native as module
from paper_search.build_native import (
    BuildError,
    build,
    compile_command,
    find_compiler,
    library_filename,
    main,
)


def fake_which(*available):
    paths = {name: f"/bin/{name}" for name in available}
    return lambda name: paths.get(name)


class LibraryNameTests(unittest.TestCase):
    def test_name_depends_on_the_platform(self):
        self.assertEqual(library_filename("win32"), "paper_search_native.dll")
        self.assertEqual(library_filename("linux"), "libpaper_search_native.so")
        self.assertEqual(library_filename("darwin"), "libpaper_search_native.dylib")


class FindCompilerTests(unittest.TestCase):
    def test_prefers_gnu_compilers_in_order(self):
        self.assertEqual(find_compiler({}, fake_which("g++", "clang++", "cl")), ("gnu", "/bin/g++"))
        self.assertEqual(find_compiler({}, fake_which("clang++", "c++", "cl")), ("gnu", "/bin/clang++"))
        self.assertEqual(find_compiler({}, fake_which("c++")), ("gnu", "/bin/c++"))

    def test_falls_back_to_msvc(self):
        self.assertEqual(find_compiler({}, fake_which("cl")), ("msvc", "/bin/cl"))

    def test_nothing_found_explains_what_to_do(self):
        with self.assertRaises(BuildError) as caught:
            find_compiler({}, fake_which())
        self.assertIn("no C++ compiler", str(caught.exception))
        self.assertIn("CXX", str(caught.exception))

    def test_cxx_variable_overrides_the_search(self):
        which = lambda name: {"mycc": "/opt/mycc", "cl": "/x/cl.EXE"}.get(name)  # noqa: E731
        self.assertEqual(find_compiler({"CXX": "mycc"}, which), ("gnu", "/opt/mycc"))
        self.assertEqual(find_compiler({"CXX": "cl"}, which), ("msvc", "/x/cl.EXE"))

    def test_cxx_variable_naming_a_missing_program_is_an_error(self):
        with self.assertRaises(BuildError) as caught:
            find_compiler({"CXX": "nope"}, fake_which("g++"))
        self.assertIn("nope", str(caught.exception))

    def test_blank_cxx_variable_is_ignored(self):
        self.assertEqual(find_compiler({"CXX": "  "}, fake_which("g++")), ("gnu", "/bin/g++"))


class CompileCommandTests(unittest.TestCase):
    def test_gnu_on_linux(self):
        command = compile_command("gnu", "/bin/g++", "src.cpp", "out/lib.so", "linux")
        self.assertEqual(command[0], "/bin/g++")
        for flag in ("-std=c++17", "-O3", "-Wall", "-Wextra", "-shared", "-fPIC", "-fvisibility=hidden"):
            self.assertIn(flag, command)
        self.assertNotIn("-static-libgcc", command)
        self.assertEqual(command[-3:], ["-o", "out/lib.so", "src.cpp"])

    def test_gnu_on_windows_links_the_runtime_in_and_has_no_fpic(self):
        command = compile_command("gnu", "g++.exe", "src.cpp", "out/x.dll", "win32")
        self.assertIn("-static-libgcc", command)
        self.assertIn("-static-libstdc++", command)
        self.assertNotIn("-fPIC", command)
        self.assertIn("-shared", command)

    def test_msvc(self):
        command = compile_command("msvc", "cl.exe", "src.cpp", str(Path("out") / "x.dll"), "win32")
        for flag in ("/LD", "/MT", "/EHsc", "/O2", "/std:c++17"):
            self.assertIn(flag, command)
        self.assertIn(f"/Fe{Path('out') / 'x.dll'}", command)
        self.assertIn(f"/Fo{'out' + os.sep}", command)
        self.assertEqual(command[-1], "src.cpp")


class BuildWithFakeCompilerTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.source = Path(self.folder.name) / "x.cpp"
        self.source.write_text("// source")
        self.out_dir = Path(self.folder.name) / "build"

    def run_build(self, runner, **kwargs):
        return build(self.out_dir, self.source, env={}, which=fake_which("g++"), runner=runner, platform="linux", **kwargs)

    def test_success_returns_the_library_path_and_protects_the_folder_from_git(self):
        calls = []

        def runner(command, **kwargs):
            calls.append((command, kwargs))
            Path(command[command.index("-o") + 1]).write_text("binary")
            return SimpleNamespace(returncode=0, stderr="", stdout="")

        path = self.run_build(runner)
        self.assertEqual(path, self.out_dir / "libpaper_search_native.so")
        self.assertTrue(path.is_file())
        self.assertEqual((self.out_dir / ".gitignore").read_text(), "*\n")
        self.assertEqual(calls[0][1]["cwd"], str(self.out_dir))
        self.assertTrue(calls[0][1]["capture_output"])

    def test_compile_errors_are_reported_with_the_compilers_message(self):
        runner = lambda command, **kw: SimpleNamespace(returncode=1, stderr="error: boom", stdout="")  # noqa: E731
        with self.assertRaises(BuildError) as caught:
            self.run_build(runner)
        self.assertIn("compiling failed", str(caught.exception))
        self.assertIn("error: boom", str(caught.exception))

    def test_compiler_that_produces_nothing_is_an_error(self):
        runner = lambda command, **kw: SimpleNamespace(returncode=0, stderr="", stdout="")  # noqa: E731
        with self.assertRaises(BuildError) as caught:
            self.run_build(runner)
        self.assertIn("was not created", str(caught.exception))

    def test_an_old_build_is_never_mistaken_for_a_new_one(self):
        self.out_dir.mkdir()
        (self.out_dir / "libpaper_search_native.so").write_text("old")
        runner = lambda command, **kw: SimpleNamespace(returncode=0, stderr="", stdout="")  # noqa: E731
        with self.assertRaises(BuildError):
            self.run_build(runner)

    def test_missing_source(self):
        with self.assertRaises(BuildError) as caught:
            build(self.out_dir, Path(self.folder.name) / "none.cpp", env={}, which=fake_which("g++"))
        self.assertIn("source not found", str(caught.exception))

    def test_compiler_that_cannot_be_started(self):
        def runner(command, **kwargs):
            raise OSError("no such file")

        with self.assertRaises(BuildError) as caught:
            self.run_build(runner)
        self.assertIn("could not run the compiler", str(caught.exception))

    def test_no_compiler(self):
        with self.assertRaises(BuildError):
            build(self.out_dir, self.source, env={}, which=fake_which())


class MainTests(unittest.TestCase):
    def test_success_prints_compiler_and_path(self):
        out = io.StringIO()
        with mock.patch.object(module, "find_compiler", lambda: ("gnu", "/bin/g++")), \
                mock.patch.object(module, "build", lambda output_dir: Path("/tmp/x/lib.so")), \
                contextlib.redirect_stdout(out):
            code = main(["--output-dir", "/tmp/x"])
        self.assertEqual(code, 0)
        self.assertIn("compiler: /bin/g++ (gnu)", out.getvalue())
        self.assertIn("built:", out.getvalue())

    def test_failure_prints_an_error_and_returns_1(self):
        def failing():
            raise BuildError("no C++ compiler found")

        err = io.StringIO()
        with mock.patch.object(module, "find_compiler", failing), contextlib.redirect_stderr(err):
            code = main([])
        self.assertEqual(code, 1)
        self.assertIn("ERROR: no C++ compiler found", err.getvalue())


def compiler_available():
    try:
        find_compiler()
        return True
    except BuildError:
        return False


@unittest.skipUnless(compiler_available(), "no C++ compiler on this computer")
class RealBuildTests(unittest.TestCase):
    def test_the_real_source_compiles_without_warnings_into_a_library(self):
        with tempfile.TemporaryDirectory() as folder:
            seen = {}
            real_run = module.subprocess.run

            def spy(command, **kwargs):
                result = real_run(command, **kwargs)
                seen["stderr"] = result.stderr
                return result

            path = build(folder, runner=spy)
            self.assertTrue(path.is_file())
            self.assertGreater(path.stat().st_size, 0)
            self.assertEqual((Path(folder) / ".gitignore").read_text(), "*\n")
            self.assertEqual(seen["stderr"].strip(), "")  # -Wall -Wextra produced no warnings


if __name__ == "__main__":
    unittest.main()