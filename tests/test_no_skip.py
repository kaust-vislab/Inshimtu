"""The CI job that exists to run every test must fail when one skips."""
import os
import shutil
import subprocess
import sys

import pytest

from conftest import ROOT


@pytest.mark.parametrize("body", [
    "import pytest\n\n\ndef test_s():\n    pytest.skip('x')\n",
    # a module skipped as it is collected (hypothesis missing, say)
    "import pytest\n\nnope = pytest.importorskip('no_such_module_here')\n\n\n"
    "def test_s():\n    pass\n"])
def test_no_skip_fails_a_run_with_a_skip_even_without_the_terminal_reporter(tmp_path, body):
    shutil.copy(os.path.join(ROOT, "tests", "conftest.py"), tmp_path / "conftest.py")
    (tmp_path / "test_s.py").write_text(body)
    env = dict(os.environ, INSHIMTU_TESTS_NO_SKIP="1")
    env.pop("PYTEST_ADDOPTS", None)
    p = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-p", "no:terminal",
                        "test_s.py"], cwd=tmp_path, env=env, capture_output=True, text=True,
                       timeout=120)
    assert p.returncode == 1 and "not allowed here" in p.stdout, p.stdout + p.stderr
