"""`import autoarray` (and its plot module) does not load the heavy packages that only some features use."""

import subprocess
import sys


def test__import_does_not_load_scipy_subpackages_or_matplotlib():
    # A fresh process, because this one has imported all of them already.
    script = (
        "import sys, autoarray, autoarray.plot; "
        "print([name for name in ('scipy.sparse', 'scipy.fft', 'scipy.special', "
        "'matplotlib') if name in sys.modules])"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"
