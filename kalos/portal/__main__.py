"""Backward-compatible entrypoint delegating `python -m kalos.portal` to `kalos.api.__main__`."""
from __future__ import annotations

from kalos.api.__main__ import main

if __name__ == "__main__":
    main()
