"""Guard tests for the deployment files (step 34): Dockerfile, .dockerignore and the CI workflow.

They read the files as plain text, so they run anywhere without Docker. They cannot prove the image BUILDS
(that needs Docker and the internet); they stop the mistakes that are easy to make later: a secret or the
dataset slipping into the image, the server running as root, or the CI job getting more power than it needs.
"""
import importlib
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def read(*parts):
    return (ROOT.joinpath(*parts)).read_text(encoding="utf-8")


def instructions(text):
    """The Dockerfile lines that matter: comments dropped, backslash-continued lines joined."""
    joined = re.sub(r"\\\n\s*", " ", text)
    return [line.strip() for line in joined.splitlines() if line.strip() and not line.strip().startswith("#")]


class DockerignoreTests(unittest.TestCase):
    def setUp(self):
        self.lines = {line.strip() for line in read(".dockerignore").splitlines() if line.strip()}

    def test_secrets_and_git_are_kept_out(self):
        for name in (".env", ".env.*", ".git"):
            self.assertIn(name, self.lines)

    def test_dataset_and_results_are_kept_out(self):
        for name in ("data", "models", "build", "results", "**/*.jsonl"):
            self.assertIn(name, self.lines)

    def test_example_env_file_is_still_allowed(self):
        self.assertIn("!.env.example", self.lines)


class DockerfileTests(unittest.TestCase):
    def setUp(self):
        self.text = read("Dockerfile")
        self.steps = instructions(self.text)

    def starts(self, word):
        return [s for s in self.steps if s.split()[0].upper() == word]

    def test_one_base_image_with_python_3_12(self):
        froms = self.starts("FROM")
        self.assertEqual(len(froms), 1)
        self.assertIn("python:3.12", froms[0])

    def test_no_secret_is_baked_in(self):
        for step in self.steps:
            self.assertNotIn("API_KEY", step.upper(), step)
            self.assertNotIn("SECRET", step.upper(), step)

    def test_only_what_is_needed_is_copied(self):
        copies = [s for s in self.starts("COPY")]
        self.assertEqual(len(copies), 2)
        for step in copies:
            self.assertNotRegex(step, r"COPY\s+(--\S+\s+)*\.\s")
        self.assertIn("requirements.txt", copies[0])
        self.assertIn("paper_search", copies[1])

    def test_dependencies_are_installed_before_the_code_is_copied(self):
        text = "\n".join(self.steps)
        self.assertLess(text.index("pip install"), text.index("COPY --chown=app:app paper_search"))

    def test_runs_as_a_normal_user_before_any_download(self):
        position = {}
        for number, step in enumerate(self.steps):
            if step.startswith("USER ") and "user" not in position:
                position["user"] = number
                self.assertNotIn(step.split()[1], ("root", "0"))
            if "paper_search.download" in step and "download" not in position:
                position["download"] = number
        self.assertIn("user", position)
        self.assertLess(position["user"], position["download"])

    def test_every_module_it_runs_exists_and_has_main(self):
        modules = set(re.findall(r"python -m (paper_search\.\w+)", self.text))
        self.assertGreaterEqual(len(modules), 4)  # three build steps and the server
        for name in modules:
            self.assertTrue(hasattr(importlib.import_module(name), "main"), name)

    def test_server_command_is_public_but_keeps_the_limits_on(self):
        cmd = self.starts("CMD")[0]
        self.assertIn("--host 0.0.0.0", cmd)
        self.assertIn("--allow-public", cmd)
        self.assertIn("exec python -m paper_search.serve", cmd)
        self.assertNotIn("--no-rate-limit", cmd)
        self.assertNotIn("--no-cache", cmd)
        self.assertNotIn("--uploads", cmd)   # uploads are a deliberate choice for step 35, not a default
        self.assertNotIn("--docs", cmd)

    def test_port_comes_from_the_environment(self):
        self.assertIn('--port \\"$PORT\\"', read("Dockerfile"))

    def test_has_a_health_check(self):
        self.assertEqual(len(self.starts("HEALTHCHECK")), 1)
        self.assertIn("/health", self.starts("HEALTHCHECK")[0])


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.text = read(".github", "workflows", "tests.yml")

    def test_runs_on_push_to_main_and_on_pull_requests(self):
        self.assertIn("push:", self.text)
        self.assertIn("pull_request:", self.text)

    def test_never_uses_the_dangerous_trigger(self):
        self.assertNotIn("pull_request_target", self.text)

    def test_has_read_only_access_and_no_secrets(self):
        self.assertRegex(self.text, r"permissions:\s*\n\s+contents: read")
        self.assertNotIn("secrets.", self.text)

    def test_runs_the_whole_suite(self):
        self.assertIn("python -m unittest discover -s tests -t .", self.text)

    def test_uses_python_3_12_and_a_time_limit(self):
        self.assertIn('python-version: "3.12"', self.text)
        self.assertRegex(self.text, r"timeout-minutes: \d+")


if __name__ == "__main__":
    unittest.main()