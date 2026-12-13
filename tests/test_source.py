"""Static checks on the package source."""

import pathlib
import unittest
import warnings

PACKAGE_DIR = pathlib.Path(__file__).resolve().parent.parent / "ucb_vs_linucb"


class SourceTest(unittest.TestCase):
    def test_modules_compile_without_warnings(self):
        for path in sorted(PACKAGE_DIR.glob("*.py")):
            with self.subTest(module=path.name), warnings.catch_warnings():
                warnings.simplefilter("error")
                compile(path.read_text(encoding="utf-8"), str(path), "exec")


if __name__ == "__main__":
    unittest.main()
