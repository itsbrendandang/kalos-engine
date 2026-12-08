"""Tests for single-pass Excel zip-bomb validation during multi-sheet packet loading."""
from __future__ import annotations

import io

import pandas as pd

from kalos.ingest import packet, uploads


def test_load_packet_bytes_scans_multisheet_xlsx_once(monkeypatch) -> None:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for i in range(5):
            pd.DataFrame({"pH": [6.5 + i * 0.1, 7.0], "titer": [1.0 + i, 2.0]}).to_excel(
                writer, sheet_name=f"Sheet{i + 1}", index=False
            )
    raw = buf.getvalue()

    calls = 0
    orig_scan = uploads._reject_oversized_xlsx

    def _counting_scan(data: bytes) -> dict[str, int]:
        nonlocal calls
        calls += 1
        return orig_scan(data)

    monkeypatch.setattr(packet, "_reject_oversized_xlsx", _counting_scan)
    monkeypatch.setattr(uploads, "_reject_oversized_xlsx", _counting_scan)

    out = packet.load_packet_bytes({"multi.xlsx": raw})
    assert calls == 1
    assert len(out.tables) == 5
