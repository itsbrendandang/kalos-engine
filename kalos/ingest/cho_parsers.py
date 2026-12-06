"""Dedicated parsers and detectors for Top-3 CHO bioprocess instrument exports.

Supports:
  (a) Sartorius Ambr 15 / 250 multi-header/metadata + event/process CSV exports
  (b) Eppendorf DASGIP / Sartorius MFCS `[Header]`/`[Data]` & `;`-delimited exports
  (c) Nova BioProfile FLEX2 / Beckman Vi-CELL BLU sample logs

Explicitly out of scope: Allotrope ASM JSON/RDF and SiLA 2 / OPC-UA live streams.
Reuses `kalos.ingest.uploads` bounds, delimiter sniffing, zero-padded ID
preservation, and strict cell typing (`<LOD`, `BLQ` preserved as text).
"""
from __future__ import annotations

import csv
import io
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import pandas as pd

from .uploads import (
    _LEADING_ZERO_FIELD_RE,
    MAX_COLUMNS,
    MAX_CSV_ROWS,
    MAX_UPLOAD_BYTES,
    UploadRejected,
    _check_frame_caps,
    _decode_text,
    _iter_lines,
    _name_unlabeled,
    _normalize_eu_decimal_commas,
    _reject_non_tabular,
    _restore_zero_padded,
    _sniff_text_delimiter,
    _typed_cells,
)

CHOInstrumentFamily = Literal["ambr", "dasgip_mfcs", "nova_vicell"]
CHOInstrumentName = Literal["ambr", "dasgip_mfcs", "nova_flex2", "vicell_blu"]

_ERR_EMPTY = "The uploaded instrument export is empty."
_ERR_TOO_LARGE = "The uploaded file is too large."
_ERR_TOO_MANY_ROWS = "The uploaded instrument export exceeds the maximum row limit."
_ERR_TOO_MANY_COLS = "The uploaded file has too many columns."
_ERR_NOT_A_TABLE = "The instrument export could not be parsed as a valid table."

_NUMBER_CELL_RE = re.compile(r"^[+-]?(?:[0-9]+(?:[.,][0-9]*)?|[.,][0-9]+)(?:[eE][+-]?[0-9]+)?$")
_UNIT_TOKEN_HINT_RE = re.compile(
    r"^(?:[\[\(]?[A-Za-z0-9\u00b0\u00b5\u03bc/%^\-\.\s]+[\]\)]?)$"
)
_UNIT_KEYWORDS = frozenset(
    {
        "h",
        "hr",
        "hrs",
        "d",
        "day",
        "days",
        "min",
        "s",
        "sec",
        "%",
        "pct",
        "ph",
        "c",
        "f",
        "degc",
        "degf",
        "\u00b0c",
        "\u00b0f",
        "rpm",
        "ml",
        "l",
        "ul",
        "g/l",
        "mg/l",
        "ug/l",
        "ug/ml",
        "mg/ml",
        "ml/h",
        "ml/min",
        "l/min",
        "slpm",
        "vvm",
        "mm",
        "mmol/l",
        "umol/l",
        "mosm/kg",
        "mosm",
        "mmhg",
        "kpa",
        "mbar",
        "bar",
        "ppm",
        "ppb",
        "cells/ml",
        "1e6 cells/ml",
        "e6 cells/ml",
        "10^6 cells/ml",
        "x10^6 cells/ml",
        "10^6/ml",
        "um",
        "microns",
        "\u00b5m",
        "g",
        "kg",
        "mg",
        "-",
        "na",
        "n/a",
        "none",
        "unitless",
    }
)
_BLANK_UNIT_MARKERS = frozenset({"", "-", "--", "na", "n/a", "none", "unitless"})

_AMBR_MARKER_RE = re.compile(r"\b(?:ambr\s*(?:15|250)?|culture\s*station)\b", re.I)
_DASGIP_SECTION_HEADER_RE = re.compile(r"^\[(?:header|info|experiment)\]$", re.I)
_DASGIP_SECTION_DATA_RE = re.compile(r"^\[(?:data|track|values)\]$", re.I)
_MFCS_DASGIP_MARKER_RE = re.compile(r"\b(?:dasgip|bionsight|mfcs(?:/win)?)\b", re.I)
_HISTORIAN_TAG_RE = re.compile(r"\.(?:pv|sp|mv|out|val)(?:\s*[\[\(].*[\]\)])?$", re.I)

_NOVA_MARKER_RE = re.compile(r"\b(?:bioprofile|flex\s*2|nova\s*biomedical)\b", re.I)
_VICELL_MARKER_RE = re.compile(r"\b(?:vi-?cell(?:\s*(?:blu|xr))?|beckman\s*coulter)\b", re.I)

_NOVA_SIGNAL_COLS = frozenset(
    {
        "gln",
        "glutamine",
        "glu",
        "glutamate",
        "gluc",
        "glucose",
        "lac",
        "lactate",
        "nh4",
        "nh4+",
        "ammonia",
        "osm",
        "osmolality",
        "po2",
        "pco2",
        "tcd",
        "vcd",
    }
)
_VICELL_SIGNAL_COLS = frozenset(
    {
        "viable cells/ml",
        "viable cells/ml (x10^6)",
        "viable (10^6) cells/ml",
        "total cells/ml",
        "total cells/ml (x10^6)",
        "viability (%)",
        "viability",
        "average diameter (microns)",
        "average diameter",
        "average circularity",
        "cell count",
        "dilution",
        "cell type",
    }
)

_RUN_COL_HINT_RE = re.compile(
    r"^(?:run_?id|vessel(?:_?id)?|bioreactor(?:_?id)?|reactor(?:_?id)?|unit(?:_?id)?|batch(?:_?id)?)$",
    re.I,
)


def _has_run_id_column(columns: Iterable[object]) -> bool:
    for c in columns:
        text = str(c).strip()
        if _HISTORIAN_TAG_RE.search(text):
            continue
        base = re.sub(r"\s*[\(\[][^)\]]+[\)\]]\s*$", "", text).strip()
        if _RUN_COL_HINT_RE.match(base) or _RUN_COL_HINT_RE.match(base.replace(" ", "_")):
            return True
    return False
_TIME_COL_HINT_RE = re.compile(
    r"(?:^|[_\s])(?:elapsed|day|days|hour|hours|hr|hrs|duration)(?:$|[_\s\[\(])",
    re.I,
)
_SAMPLE_ID_COL_RE = re.compile(r"^(?:sample[\s_]*(?:id|name))$", re.I)
_COMPOSITE_DAY_RE = re.compile(r"^(?P<run>.+?)[_\s-]+(?:d|day)(?P<day>\d+(?:\.\d+)?)$", re.I)
_COMPOSITE_HOUR_RE = re.compile(r"^(?P<run>.+?)[_\s-]+(?P<hr>\d+(?:\.\d+)?)(?:h|hr|hrs)$", re.I)
_EU_DATETIME_RE = re.compile(
    r"^(\d{2})\.(\d{2})\.(\d{4})(?:\s+(\d{2}:\d{2}(?::\d{2})?))?$"
)


@dataclass
class InstrumentParseResult:
    """Normalized dataframe and instrument metadata parsed from a CHO instrument export."""

    instrument: CHOInstrumentName
    family: CHOInstrumentFamily
    df: pd.DataFrame
    metadata: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def _decode_raw(raw: bytes | str, filename: str | None) -> str:
    if isinstance(raw, bytes):
        if len(raw) > MAX_UPLOAD_BYTES:
            raise UploadRejected(_ERR_TOO_LARGE, code="payload_too_large")
        if len(raw) == 0 or raw.strip(b" \t\r\n\x00\xef\xbb\xbf\xff\xfe") == b"":
            raise UploadRejected(_ERR_EMPTY, code="empty_file")
        _reject_non_tabular(raw, filename)
        text = _decode_text(raw)
    else:
        if len(raw.encode("utf-8")) > MAX_UPLOAD_BYTES:
            raise UploadRejected(_ERR_TOO_LARGE, code="payload_too_large")
        text = raw
    if not text or text.isspace():
        raise UploadRejected(_ERR_EMPTY, code="empty_file")
    return text


def _nonempty_lines(text: str) -> list[str]:
    return [ln.rstrip("\r\n") for ln in _iter_lines(text) if ln.strip()]


def _csv_parse_lines(lines: Sequence[str], sep: str) -> list[list[str]]:
    return [row for row in csv.reader(lines, delimiter=sep) if any(c.strip() for c in row)]


def _strip_unit_brackets(tok: str) -> str:
    s = tok.strip()
    if (s.startswith("[") and s.endswith("]")) or (s.startswith("(") and s.endswith(")")):
        return s[1:-1].strip()
    return s


def _looks_like_unit_token(tok: str) -> bool:
    cleaned = _strip_unit_brackets(tok)
    low = cleaned.lower()
    if low in _BLANK_UNIT_MARKERS:
        return True
    if _NUMBER_CELL_RE.fullmatch(cleaned):
        return False
    if low in _UNIT_KEYWORDS:
        return True
    # Bracketed unit tokens such as `[h]`, `[g/L]`, `(%)` are strong unit signals.
    raw_s = tok.strip()
    if (raw_s.startswith("[") and raw_s.endswith("]")) or (raw_s.startswith("(") and raw_s.endswith(")")):
        return 1 <= len(cleaned) <= 20
    return False


def _is_units_row(cells: Sequence[str]) -> bool:
    non_empty = [c.strip() for c in cells if c.strip()]
    if len(non_empty) < 2:
        return False
    if any(_NUMBER_CELL_RE.fullmatch(c) for c in non_empty):
        return False
    unit_hits = sum(1 for c in non_empty if _looks_like_unit_token(c))
    # Every non-empty cell must be short and at least 2 (or >=50%) must match known unit patterns.
    if not all(len(_strip_unit_brackets(c)) <= 24 and _UNIT_TOKEN_HINT_RE.match(c) for c in non_empty):
        return False
    return unit_hits >= max(2, len(non_empty) // 2)


def _merge_header_and_units(headers: Sequence[str], units: Sequence[str]) -> list[str]:
    out: list[str] = []
    padded_units = list(units) + [""] * max(0, len(headers) - len(units))
    for i, raw_h in enumerate(headers):
        h = raw_h.strip() or f"Unnamed: {i}"
        u = _strip_unit_brackets(padded_units[i])
        if u.lower() in _BLANK_UNIT_MARKERS:
            out.append(h)
            continue
        # Do not duplicate if the header already carries a unit suffix in () or [].
        if re.search(r"[\(\[][^)\]]+[\)\]]\s*$", h):
            out.append(h)
        else:
            out.append(f"{h} ({u})")
    return out


def _normalize_eu_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    out = df
    for i, col_raw in enumerate(df.columns):
        col = str(col_raw).lower()
        if not any(tok in col for tok in ("time", "date", "timestamp")):
            continue
        series = df.iloc[:, i]
        if pd.api.types.is_numeric_dtype(series.dtype):
            continue
        vals = series.tolist()
        non_empty = [str(v).strip() for v in vals if isinstance(v, str) and v.strip()]
        if not non_empty:
            continue
        if sum(1 for s in non_empty if _EU_DATETIME_RE.fullmatch(s)) >= max(1, int(0.8 * len(non_empty))):
            converted = []
            for v in vals:
                if isinstance(v, str):
                    m = _EU_DATETIME_RE.fullmatch(v.strip())
                    if m:
                        dd, mm, yyyy, hms = m.groups()
                        converted.append(f"{yyyy}-{mm}-{dd}T{hms}" if hms else f"{yyyy}-{mm}-{dd}")
                        continue
                converted.append(v)
            if out is df:
                out = df.copy()
            out.isetitem(i, pd.Series(converted, index=df.index, dtype=object).to_numpy(dtype=object))
    return out


_MAX_LISTED_ROWS = 10


def _build_dataframe_from_rows(rows: list[list[str]], *, sep: str) -> tuple[pd.DataFrame, list[str]]:
    if not rows:
        raise UploadRejected(_ERR_EMPTY, code="empty_file")
    if len(rows) - 1 > MAX_CSV_ROWS:
        raise UploadRejected(_ERR_TOO_MANY_ROWS, code="too_many_rows", context={"max_rows": MAX_CSV_ROWS})
    warnings: list[str] = []

    headers = [c.strip() if c.strip() else f"Unnamed: {i}" for i, c in enumerate(rows[0])]
    if len(headers) > MAX_COLUMNS:
        raise UploadRejected(_ERR_TOO_MANY_COLS, code="too_many_columns")

    data_start = 1
    if len(rows) > 1 and _is_units_row(rows[1]):
        headers = _merge_header_and_units(headers, rows[1])
        data_start = 2
        warnings.append("merged instrument units sub-row into column headers")

    data_rows = rows[data_start:]
    if len(data_rows) > MAX_CSV_ROWS:
        raise UploadRejected(_ERR_TOO_MANY_ROWS, code="too_many_rows", context={"max_rows": MAX_CSV_ROWS})

    # Re-serialize cleanly to CSV so pandas + _restore_zero_padded + _typed_cells
    # behave identically to uploads._parse_text.
    buf = io.StringIO()
    writer = csv.writer(buf, delimiter=sep, lineterminator="\n")
    writer.writerow(headers)
    width = len(headers)
    extra_rows: list[int] = []
    extra_cols: set[int] = set()
    for i, row in enumerate(data_rows, start=1):
        extra = [j for j, cell in enumerate(row[width:], start=width + 1) if cell.strip()]
        if extra:
            extra_rows.append(i)
            extra_cols.update(extra)
        padded = list(row[:width]) + [""] * max(0, width - len(row))
        writer.writerow(padded)
    if extra_rows:
        shown = ", ".join(map(str, extra_rows[:_MAX_LISTED_ROWS]))
        more = ", ..." if len(extra_rows) > _MAX_LISTED_ROWS else ""
        warnings.append(
            f"{len(extra_rows)} data row(s) had cells beyond the {width} header columns "
            f"(columns {min(extra_cols)}-{max(extra_cols)}) that were not read; "
            f"data rows {shown}{more}"
        )
    csv_text = buf.getvalue()

    try:
        df = pd.read_csv(io.StringIO(csv_text), sep=sep, header=0, keep_default_na=False, na_values=[""])
        if _LEADING_ZERO_FIELD_RE.search(csv_text):
            df = _restore_zero_padded(
                df,
                pd.read_csv(
                    io.StringIO(csv_text),
                    sep=sep,
                    header=0,
                    keep_default_na=False,
                    na_values=[""],
                    dtype=str,
                ),
            )
    except (pd.errors.ParserError, pd.errors.EmptyDataError, csv.Error) as exc:
        raise UploadRejected(_ERR_NOT_A_TABLE, code="not_a_table") from exc

    if sep == ";":
        df = _normalize_eu_decimal_commas(df)
    df = _normalize_eu_timestamps(df)
    df, _named = _name_unlabeled(_typed_cells(df))
    df.columns = df.columns.map(str)
    _check_frame_caps(df)
    return df, warnings


def _preamble_end(parsed: list[list[str]]) -> int:
    """Index of the first table row: metadata preamble rows have <= 2 non-empty cells
    while the dominant (modal) table width is >= 3 columns."""
    if not parsed:
        return 0
    widths = [len([c for c in r if c.strip() != ""]) for r in parsed]
    raw_widths = [len(r) for r in parsed]
    modal_width = max(set(raw_widths), key=lambda w: (raw_widths.count(w), w))
    table_start = 0
    if modal_width >= 3:
        for idx, row in enumerate(parsed):
            non_empty = [c for c in row if c.strip() != ""]
            if len(non_empty) <= 2 and widths[idx] < modal_width:
                table_start = idx + 1
            else:
                break
    return table_start


def _extract_preamble_and_table(
    lines: list[str],
    sep: str,
) -> tuple[dict[str, str], list[list[str]]]:
    """Split optional key-value metadata preamble + optional merged group header
    from the main rectangular table."""
    parsed = _csv_parse_lines(lines, sep)
    if not parsed:
        raise UploadRejected(_ERR_EMPTY, code="empty_file")

    meta: dict[str, str] = {}
    table_start = _preamble_end(parsed)
    for row in parsed[:table_start]:
        non_empty = [c.strip() for c in row if c.strip() != ""]
        if len(non_empty) == 2:
            meta[non_empty[0].rstrip(":")] = non_empty[1]
        elif len(non_empty) == 1 and ":" in non_empty[0]:
            k, _, v = non_empty[0].partition(":")
            meta[k.strip()] = v.strip()

    table_rows = parsed[table_start:]
    # Skip an optional merged-group super-header row above the real header row
    # (e.g. `Process,,Analytics,` where >= 50% of cells are blank).
    if len(table_rows) >= 2:
        row0 = table_rows[0]
        row1 = table_rows[1]
        blank0 = sum(1 for c in row0 if c.strip() == "")
        non_empty1 = sum(1 for c in row1 if c.strip() != "")
        if len(row0) >= 3 and blank0 / len(row0) >= 0.45 and non_empty1 > len(row0) - blank0:
            # Verify row1 looks like text labels, not numeric data.
            labels1 = [c.strip() for c in row1 if c.strip()]
            if labels1 and sum(1 for c in labels1 if not _NUMBER_CELL_RE.fullmatch(c)) / len(labels1) >= 0.5:
                table_rows = table_rows[1:]

    return meta, table_rows


def _normalize_col_set(cells: Sequence[str]) -> set[str]:
    return {" ".join(c.strip().lower().split()) for c in cells if c.strip()}


def detect_cho_instrument(
    text: str, *, filename: str | None = None, markers_only: bool = False
) -> CHOInstrumentName | None:
    """Detect whether `text` matches a Top-3 CHO instrument export format.

    Returns `"ambr"`, `"dasgip_mfcs"`, `"nova_flex2"`, `"vicell_blu"`, or `None`
    for generic CSV/TSV files so standard parsing remains unchanged. With
    `markers_only`, only explicit instrument markers count (DASGIP section tags,
    vendor names in the metadata preamble above the table or in the filename),
    never column shape, table headers or cell values.
    """
    lines = _nonempty_lines(text[:32768])[:45]
    if not lines:
        return None
    head_text = "\n".join(lines)

    # 1. DASGIP / MFCS explicit section tags or historian `.PV`/`.SP` exports
    has_section_header = any(_DASGIP_SECTION_HEADER_RE.match(ln.strip()) for ln in lines)
    has_section_data = any(_DASGIP_SECTION_DATA_RE.match(ln.strip()) for ln in lines)
    if (has_section_header and has_section_data) or has_section_data:
        return "dasgip_mfcs"

    if markers_only:
        parsed = _csv_parse_lines(lines, _sniff_text_delimiter(head_text))
        preamble = "\n".join(" ".join(r) for r in parsed[: _preamble_end(parsed)])
        markers: tuple[tuple[re.Pattern[str], CHOInstrumentName], ...] = (
            (_MFCS_DASGIP_MARKER_RE, "dasgip_mfcs"),
            (_NOVA_MARKER_RE, "nova_flex2"),
            (_VICELL_MARKER_RE, "vicell_blu"),
            (_AMBR_MARKER_RE, "ambr"),
        )
        for marker_re, kind in markers:
            if marker_re.search(preamble) or (filename and marker_re.search(filename)):
                return kind
        return None

    if _MFCS_DASGIP_MARKER_RE.search(head_text) or (
        filename and _MFCS_DASGIP_MARKER_RE.search(filename)
    ):
        return "dasgip_mfcs"

    sep = _sniff_text_delimiter(head_text)
    rows = _csv_parse_lines(lines, sep)
    for row in rows[:15]:
        pv_hits = sum(1 for cell in row if _HISTORIAN_TAG_RE.search(cell.strip()))
        if pv_hits >= 2:
            return "dasgip_mfcs"

    # 2. Nova BioProfile FLEX2 / Beckman Vi-CELL BLU
    if _NOVA_MARKER_RE.search(head_text) or (filename and _NOVA_MARKER_RE.search(filename)):
        return "nova_flex2"
    if _VICELL_MARKER_RE.search(head_text) or (filename and _VICELL_MARKER_RE.search(filename)):
        return "vicell_blu"

    for row in rows[:15]:
        col_set = _normalize_col_set(row)
        has_sample_id = any(_SAMPLE_ID_COL_RE.match(c) for c in row)
        if has_sample_id:
            if len(col_set & _VICELL_SIGNAL_COLS) >= 2:
                return "vicell_blu"
            nova_hits = sum(
                1 for col in col_set if any(tok in col for tok in _NOVA_SIGNAL_COLS)
            )
            if nova_hits >= 2:
                return "nova_flex2"

    # 3. Sartorius Ambr 15 / 250
    if _AMBR_MARKER_RE.search(head_text) or (filename and _AMBR_MARKER_RE.search(filename)):
        return "ambr"

    # Multi-row metadata preamble (>=2 key-value lines) + bioreactor table with units row
    if len(rows) >= 4:
        max_w = max(len(r) for r in rows)
        if max_w >= 3:
            kv_lines = 0
            header_idx = 0
            for idx, r in enumerate(rows[:15]):
                ne = [c for c in r if c.strip()]
                if len(ne) <= 2 and len(r) < max_w:
                    kv_lines += 1
                    header_idx = idx + 1
                else:
                    break
            if kv_lines >= 2 and header_idx < len(rows):
                hdr_set = _normalize_col_set(rows[header_idx])
                has_vessel = any(
                    any(k in col for k in ("vessel", "bioreactor", "culture station", "reactor"))
                    for col in hdr_set
                )
                has_bio = any(
                    any(k in col for k in ("ph", "do", "stirrer", "temp", "feed", "time"))
                    for col in hdr_set
                )
                if has_vessel and has_bio:
                    return "ambr"

    return None


def parse_ambr_export(
    raw: bytes | str,
    *,
    filename: str | None = None,
) -> InstrumentParseResult:
    """Parse a Sartorius Ambr 15 / 250 multi-header/metadata or event/process CSV export."""
    text = _decode_raw(raw, filename)
    lines = _nonempty_lines(text)
    if not lines:
        raise UploadRejected(_ERR_EMPTY, code="empty_file")

    sep = _sniff_text_delimiter("\n".join(lines[:30]))
    meta, table_rows = _extract_preamble_and_table(lines, sep)
    # Also scan metadata-stripped table if the first line after preamble was a units row or title
    df, warnings = _build_dataframe_from_rows(table_rows, sep=sep)
    if df.empty:
        raise UploadRejected(_ERR_EMPTY, code="empty_file")

    # Normalize common Ambr event/process columns cleanly if single-vessel metadata exists
    has_run_col = _has_run_id_column(df.columns)
    if not has_run_col:
        vessel_val = meta.get("Vessel") or meta.get("Bioreactor") or meta.get("Culture Station")
        if vessel_val:
            df.insert(0, "Vessel_ID", vessel_val)
            warnings.append("populated Vessel_ID from Ambr header metadata")

    return InstrumentParseResult(
        instrument="ambr",
        family="ambr",
        df=df,
        metadata=meta,
        warnings=warnings,
    )


def parse_dasgip_mfcs_export(
    raw: bytes | str,
    *,
    filename: str | None = None,
) -> InstrumentParseResult:
    """Parse an Eppendorf DASGIP or Sartorius MFCS `[Header]`/`[Data]` or `;`-delimited export."""
    text = _decode_raw(raw, filename)
    lines = _nonempty_lines(text)
    if not lines:
        raise UploadRejected(_ERR_EMPTY, code="empty_file")

    meta: dict[str, str] = {}
    data_lines = lines

    data_marker_idx = next(
        (i for i, ln in enumerate(lines) if _DASGIP_SECTION_DATA_RE.match(ln.strip())),
        None,
    )
    if data_marker_idx is not None:
        header_section_lines = [
            ln for ln in lines[:data_marker_idx] if not _DASGIP_SECTION_HEADER_RE.match(ln.strip())
        ]
        if header_section_lines:
            hdr_sep = _sniff_text_delimiter("\n".join(header_section_lines[:20]))
            for row in _csv_parse_lines(header_section_lines, hdr_sep):
                ne = [c.strip() for c in row if c.strip()]
                if len(ne) >= 2:
                    meta[ne[0].rstrip(":")] = ne[1]
                elif len(ne) == 1 and "=" in ne[0]:
                    k, _, v = ne[0].partition("=")
                    meta[k.strip()] = v.strip()
        data_lines = lines[data_marker_idx + 1 :]
        if not data_lines:
            raise UploadRejected(_ERR_EMPTY, code="empty_file")
        sep = _sniff_text_delimiter("\n".join(data_lines[:30]))
        table_rows = _csv_parse_lines(data_lines, sep)
    else:
        sep = _sniff_text_delimiter("\n".join(lines[:30]))
        meta, table_rows = _extract_preamble_and_table(lines, sep)

    df, warnings = _build_dataframe_from_rows(table_rows, sep=sep)
    if df.empty:
        raise UploadRejected(_ERR_EMPTY, code="empty_file")

    # Single-reactor DASGIP/MFCS exports often carry the Unit/Batch/Reactor ID in [Header]
    # rather than repeating it on every row; attach Run_ID so relational joins succeed.
    has_run_col = _has_run_id_column(df.columns)
    if not has_run_col:
        run_label = (
            meta.get("Batch")
            or meta.get("Unit")
            or meta.get("Reactor")
            or meta.get("Vessel")
            or meta.get("Experiment")
        )
        if run_label:
            df.insert(0, "Run_ID", run_label)
            warnings.append("populated Run_ID from DASGIP/MFCS [Header] metadata")

    return InstrumentParseResult(
        instrument="dasgip_mfcs",
        family="dasgip_mfcs",
        df=df,
        metadata=meta,
        warnings=warnings,
    )


def _split_composite_sample_ids(df: pd.DataFrame, warnings: list[str]) -> pd.DataFrame:
    """Extract `Run_ID` (and `Day` or `Elapsed_Hours` if missing) from composite
    sample IDs such as `BR01_D04` or `V-001_72h`."""
    sample_col = next((str(c) for c in df.columns if _SAMPLE_ID_COL_RE.match(str(c))), None)
    if sample_col is None:
        return df

    has_run = _has_run_id_column(df.columns)
    if has_run:
        return df

    raw_vals = ["" if v is None or v is pd.NA else str(v).strip() for v in df[sample_col].tolist()]
    non_empty = [v for v in raw_vals if v]
    if not non_empty:
        return df

    day_matches = [_COMPOSITE_DAY_RE.match(v) for v in non_empty]
    hour_matches = [_COMPOSITE_HOUR_RE.match(v) for v in non_empty]
    threshold = max(1, int(0.7 * len(non_empty)))

    out = df.copy()
    if sum(1 for m in day_matches if m is not None) >= threshold:
        runs: list[Any] = []
        days: list[Any] = []
        for v in raw_vals:
            m = _COMPOSITE_DAY_RE.match(v)
            if m:
                runs.append(m.group("run").strip())
                days.append(float(m.group("day")))
            else:
                runs.append(v or None)
                days.append(None)
        out.insert(0, "Run_ID", runs)
        if not any(_TIME_COL_HINT_RE.search(str(c)) for c in out.columns):
            out.insert(1, "Sample_Day (d)", days)
        warnings.append(f"split composite {sample_col!r} into Run_ID and Sample_Day (d)")
        return out

    if sum(1 for m in hour_matches if m is not None) >= threshold:
        runs = []
        hours: list[Any] = []
        for v in raw_vals:
            m = _COMPOSITE_HOUR_RE.match(v)
            if m:
                runs.append(m.group("run").strip())
                hours.append(float(m.group("hr")))
            else:
                runs.append(v or None)
                hours.append(None)
        out.insert(0, "Run_ID", runs)
        if not any(_TIME_COL_HINT_RE.search(str(c)) for c in out.columns):
            out.insert(1, "Elapsed_Hours (h)", hours)
        warnings.append(f"split composite {sample_col!r} into Run_ID and Elapsed_Hours (h)")
        return out

    return df


_TRAILING_SUMMARY_TOKENS = frozenset(
    {
        "average",
        "mean",
        "avg",
        "std dev",
        "stddev",
        "sd",
        "summary",
        "cv%",
        "%cv",
        "min",
        "max",
        "count",
    }
)


def _is_blank_cell(val: object) -> bool:
    if val is None or val is pd.NA:
        return True
    if isinstance(val, float) and pd.isna(val):
        return True
    return str(val).strip() == ""


def _drop_trailing_summary_rows(df: pd.DataFrame, warnings: list[str]) -> pd.DataFrame:
    """Drop strictly trailing blank or instrument summary rows (e.g. Average / StdDev)
    from the bottom of the table and record dropped row locations and reasons."""
    if df.empty:
        return df

    dropped_indices: list[int] = []
    dropped_reasons: list[str] = []
    cutoff = len(df)
    for idx in range(len(df) - 1, -1, -1):
        row_vals = df.iloc[idx].tolist()
        if all(_is_blank_cell(v) for v in row_vals):
            cutoff = idx
            dropped_indices.append(idx)
            dropped_reasons.append(f"row {idx}: blank trailing row")
            continue
        first_tok = "" if _is_blank_cell(row_vals[0]) else str(row_vals[0]).strip().lower()
        if first_tok in _TRAILING_SUMMARY_TOKENS:
            cutoff = idx
            dropped_indices.append(idx)
            dropped_reasons.append(f"row {idx} ({str(row_vals[0]).strip()!r}): trailing instrument summary row")
            continue
        break

    if not dropped_indices:
        return df
    dropped_indices.reverse()
    dropped_reasons.reverse()
    warnings.append(
        f"dropped {len(dropped_indices)} trailing summary/blank row(s) at data rows {dropped_indices}: "
        + "; ".join(dropped_reasons)
    )
    return df.iloc[:cutoff].reset_index(drop=True)


def parse_nova_vicell_export(
    raw: bytes | str,
    *,
    filename: str | None = None,
) -> InstrumentParseResult:
    """Parse a Nova BioProfile FLEX2 or Beckman Vi-CELL BLU sample log CSV/TSV."""
    text = _decode_raw(raw, filename)
    lines = _nonempty_lines(text)
    if not lines:
        raise UploadRejected(_ERR_EMPTY, code="empty_file")

    detected = detect_cho_instrument(text, filename=filename)
    instrument: CHOInstrumentName = "vicell_blu" if detected == "vicell_blu" else "nova_flex2"

    sep = _sniff_text_delimiter("\n".join(lines[:30]))
    meta, table_rows = _extract_preamble_and_table(lines, sep)
    df, warnings = _build_dataframe_from_rows(table_rows, sep=sep)
    if df.empty:
        raise UploadRejected(_ERR_EMPTY, code="empty_file")

    df = _drop_trailing_summary_rows(df, warnings)
    df = _split_composite_sample_ids(df, warnings)

    return InstrumentParseResult(
        instrument=instrument,
        family="nova_vicell",
        df=df,
        metadata=meta,
        warnings=warnings,
    )


def parse_cho_export(
    raw: bytes | str,
    *,
    filename: str | None = None,
    markers_only: bool = False,
) -> InstrumentParseResult | None:
    """Auto-detect a Top-3 CHO instrument export and parse it, or return `None`
    when `raw` is a generic tabular upload (see `detect_cho_instrument`)."""
    text = _decode_raw(raw, filename)
    kind = detect_cho_instrument(text, filename=filename, markers_only=markers_only)
    if kind is None:
        return None
    if kind == "ambr":
        return parse_ambr_export(text, filename=filename)
    if kind == "dasgip_mfcs":
        return parse_dasgip_mfcs_export(text, filename=filename)
    return parse_nova_vicell_export(text, filename=filename)


__all__ = [
    "CHOInstrumentFamily",
    "CHOInstrumentName",
    "InstrumentParseResult",
    "detect_cho_instrument",
    "parse_ambr_export",
    "parse_cho_export",
    "parse_dasgip_mfcs_export",
    "parse_nova_vicell_export",
]
