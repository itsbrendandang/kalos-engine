"""Upload preflight must locate unusable magnitudes before fitting."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kalos.analysis.run import _analyze
from kalos.ingest.cells import to_numbers
from kalos.ingest.uploads import UploadRejected, parse_upload


def _sheet():
    return pd.DataFrame({
        "run": [f"R{i}" for i in range(14)],
        "temp_C": [30 + i % 4 for i in range(14)],
        "pH": [6.8 + (i % 3) / 10 for i in range(14)],
        "feed_g_L": [1 + i % 5 for i in range(14)],
        "titer_g_L": [5.18, 5.495, 5.8, 6.08, 5.995, 5.3, 5.58,
                      5.895, 5.8, 6.08, 5.395, 5.7, 5.58, 5.895],
    })


@pytest.mark.parametrize(("name", "index", "value"), [
    ("titer_g_L", 4, 1e308), ("temp_C", 6, -1e308),
])
def test_run_refuses_extreme_fit_cell_with_location(name, index, value):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from kalos.api.app import app

    df = _sheet().astype({name: float})
    df.loc[index, name] = value
    response = TestClient(app).post(
        "/api/run", files={"file": ("runs.csv", df.to_csv(index=False).encode(), "text/csv")},
        data={"target": "titer_g_L", "replace": "true"},
    )
    assert response.status_code == 400
    body = response.json()
    assert body["code"] == "numeric_magnitude"
    assert body["column"] == name and body["row"] == index + 2
    assert name in body["error"] and f"row {index + 2}" in body["error"]
    assert "check the value and its unit" in body["error"].lower()


@pytest.mark.parametrize("values", [[1.0, -1e308], ["<LOD", "1e308"]])
def test_refuses_before_coercion_or_dropping_and_counts_header(values):
    series = pd.Series(values, name="measurement")
    series.attrs["kalos_header"] = {"header_row": 1}
    with pytest.raises(UploadRejected) as error:
        to_numbers(series)
    assert error.value.context["row"] == 4
    assert error.value.context["column"] == "measurement"


def test_wide_but_usable_range_passes_preflight():
    df = _sheet()
    df["feed_g_L"] = np.geomspace(1e-3, 1e6, len(df))
    parsed = parse_upload(df.to_csv(index=False).encode(), filename="runs.csv")
    assert _analyze(parsed.df, target="titer_g_L", preflight_only=True) == {}
    assert to_numbers(parsed.df["feed_g_L"]).tolist() == pytest.approx(df["feed_g_L"].tolist())


def test_long_column_name_kept_for_aliasing_but_bounded_in_the_response():
    name = "x" * 120 + " Operator"
    with pytest.raises(UploadRejected) as error:
        to_numbers(pd.Series([1e308], name=name))
    # Anonymization needs the whole name to find the identifier word at the end.
    assert error.value.context["column"] == name
    body = error.value.to_body()
    assert name not in body["error"] and len(body["column"]) < len(name)
