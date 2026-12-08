"""Pieces of kalos.analysis.run, split out by concern.

Callers keep importing from `kalos.analysis.run`, which re-exports every name
it used to define. Nothing in this package may import `kalos.analysis.run`
(that would be a cycle), and nothing here may import torch at module level: the
portal imports `kalos.analysis.run` at boot (see tests/test_portal.py).
"""
