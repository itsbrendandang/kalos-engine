"""Guard: importing `kalos.api.app` must stay torch-free at portal boot."""
from __future__ import annotations

import subprocess
import sys


def test_kalos_api_app_import_is_torch_free() -> None:
    code = (
        "import sys; "
        "import kalos.api.app; "
        "loaded = [m for m in ('torch', 'gpytorch', 'botorch') if m in sys.modules]; "
        "print(','.join(loaded))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert out == "", f"importing kalos.api.app unexpectedly loaded ML deps: {out}"
