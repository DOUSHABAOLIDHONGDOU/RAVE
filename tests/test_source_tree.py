import ast
from pathlib import Path
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[1]


class TestSourceTree(unittest.TestCase):
    def test_python_sources_parse(self):
        for source in ("rave", "evaluation", "tests"):
            for path in (ROOT / source).rglob("*.py"):
                ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    @unittest.skipUnless((ROOT / ".git").exists(), "Source archive outside Git")
    def test_release_contains_no_generated_artifacts(self):
        # Check the release, not a local user's datasets, outputs or upstream checkouts.
        files = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT, text=True)
        allowed = {".py", ".md", ".toml", ".txt"}
        exceptions = {".gitignore", "LICENSE", "NOTICE",
                      "docs/assets/fig-method-1.pdf", "docs/assets/fig-method-1.png"}
        unexpected = [p for p in files.split("\0") if p and Path(p).suffix not in allowed
                      and p not in exceptions]
        self.assertEqual(unexpected, [])
