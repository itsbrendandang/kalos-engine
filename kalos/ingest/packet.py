"""Multi-file and multi-sheet biomanufacturing packet ingestion.

Reuses all safety guards from `kalos.ingest.uploads` (upload byte caps,
zip-bomb extent scanning, header inference, leading-zero preservation, and
non-imputing cell typing) while preserving raw null tokens and censored
strings (`<LOD`, `BLQ`) across multiple CSV/TSV files and Excel sheets.
"""
from __future__ import annotations

import hashlib
import io
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .cho_parsers import parse_cho_export
from .uploads import (
    _ZIP_MAGIC,
    MAX_SHEETS_SCANNED,
    MAX_UPLOAD_BYTES,
    UploadRejected,
    _reject_non_tabular,
    _reject_oversized_xlsx,
    parse_upload,
)

_SUPPORTED_SUFFIXES = frozenset({".csv", ".tsv", ".txt", ".xlsx"})
_ID_CLEAN_RE = re.compile(r"[^A-Za-z0-9_-]+")


@dataclass
class LoadedPacket:
    """Bounded raw dataframes and SHA-256 source hashes for one multi-file packet."""

    tables: dict[str, pd.DataFrame]
    source_hashes: dict[str, str]
    warnings: list[str] = field(default_factory=list)
    detected_instruments: dict[str, str] = field(default_factory=dict)
    instrument_metadata: dict[str, dict[str, str]] = field(default_factory=dict)


def _clean_table_id(stem: str, sheet: str | None = None) -> str:
    base = _ID_CLEAN_RE.sub("_", stem).strip("_") or "table"
    if sheet is None:
        return base
    sheet_clean = _ID_CLEAN_RE.sub("_", sheet).strip("_") or "sheet"
    return f"{base}__{sheet_clean}"


def _unique_id(candidate: str, existing: set[str]) -> str:
    if candidate not in existing:
        return candidate
    idx = 2
    while f"{candidate}_{idx}" in existing:
        idx += 1
    return f"{candidate}_{idx}"


def load_packet_bytes(files: Mapping[str, bytes]) -> LoadedPacket:
    """Load multiple named file payloads (`.csv`, `.tsv`, `.txt`, `.xlsx`) safely."""
    if not files:
        raise UploadRejected("No files provided in packet.", code="empty_packet")

    tables: dict[str, pd.DataFrame] = {}
    source_hashes: dict[str, str] = {}
    warnings: list[str] = []
    detected_instruments: dict[str, str] = {}
    instrument_metadata: dict[str, dict[str, str]] = {}
    total_bytes = 0

    for filename in sorted(files.keys()):
        raw = files[filename]
        if len(raw) > MAX_UPLOAD_BYTES:
            raise UploadRejected("The uploaded file is too large.", code="payload_too_large")
        total_bytes += len(raw)
        if total_bytes > MAX_UPLOAD_BYTES * 4:
            raise UploadRejected("Combined packet size exceeds limit.", code="payload_too_large")
        source_hashes[filename] = hashlib.sha256(raw).hexdigest()
        stem = Path(filename).stem

        if raw[:4] == _ZIP_MAGIC:
            part_sizes = _reject_oversized_xlsx(raw)
            try:
                with pd.ExcelFile(io.BytesIO(raw)) as book:
                    sheet_names = [str(n) for n in book.sheet_names]
            except Exception as exc:  # noqa: BLE001
                raise UploadRejected(
                    "The Excel workbook could not be opened.", code="corrupt_excel"
                ) from exc
            if not sheet_names:
                raise UploadRejected(
                    "The Excel workbook has no sheets.", code="corrupt_excel"
                )
            if len(sheet_names) > MAX_SHEETS_SCANNED:
                warnings.append(
                    f"{filename}: scanned first {MAX_SHEETS_SCANNED} of {len(sheet_names)} sheets"
                )
            single_sheet = len(sheet_names) == 1
            for sheet_name in sheet_names[:MAX_SHEETS_SCANNED]:
                try:
                    parsed = parse_upload(
                        raw, filename=filename, sheet=sheet_name, _part_sizes=part_sizes
                    )
                except UploadRejected as rej:
                    if not single_sheet and rej.code == "empty_file":
                        warnings.append(f"{filename} [{sheet_name}]: skipped empty sheet")
                        continue
                    raise
                if not single_sheet and parsed.df.empty:
                    warnings.append(f"{filename} [{sheet_name}]: skipped empty sheet")
                    continue
                sheet_label = None if single_sheet else sheet_name
                tid = _unique_id(_clean_table_id(stem, sheet_label), set(tables))
                tables[tid] = parsed.df
        else:
            _reject_non_tabular(raw, filename)
            cho = parse_cho_export(raw, filename=filename)
            tid = _unique_id(_clean_table_id(stem), set(tables))
            if cho is not None:
                tables[tid] = cho.df
                detected_instruments[tid] = cho.instrument
                if cho.metadata:
                    instrument_metadata[tid] = cho.metadata
                warnings.extend(f"{filename}: {w}" for w in cho.warnings)
            else:
                parsed = parse_upload(raw, filename=filename)
                tables[tid] = parsed.df

    if not tables:
        raise UploadRejected("Packet contains no usable tables.", code="empty_packet")

    return LoadedPacket(
        tables=tables,
        source_hashes=source_hashes,
        warnings=warnings,
        detected_instruments=detected_instruments,
        instrument_metadata=instrument_metadata,
    )


def load_packet_from_dir(directory: Path) -> LoadedPacket:
    """Load all `.csv`, `.tsv`, `.txt`, and `.xlsx` files in `directory` (sorted by name)."""
    if not directory.is_dir():
        raise FileNotFoundError(f"packet directory not found: {directory}")
    files: dict[str, bytes] = {}
    total_bytes = 0
    for path in sorted(directory.iterdir()):
        if not (path.is_file() and path.suffix.lower() in _SUPPORTED_SUFFIXES):
            continue
        size = path.stat().st_size
        if size > MAX_UPLOAD_BYTES:
            raise UploadRejected("The uploaded file is too large.", code="payload_too_large")
        total_bytes += size
        if total_bytes > MAX_UPLOAD_BYTES * 4:
            raise UploadRejected("Combined packet size exceeds limit.", code="payload_too_large")
        files[path.name] = path.read_bytes()
    return load_packet_bytes(files)


__all__ = ["LoadedPacket", "load_packet_bytes", "load_packet_from_dir"]
