"""Pengujian validasi leave-one-out dan baseline IDW."""

from pathlib import Path

import pandas as pd

from src.validation import VALIDATION_COLUMNS, run_leave_one_out

FIXTURE_SNAPSHOT_DIR = Path(__file__).parent / "fixtures" / "synthetic_bmkg_snapshot"
FIXTURE_GEOJSON = Path(__file__).parent / "fixtures" / "synthetic_kebumen_kecamatan.geojson"
FIXTURE_ADM4 = Path(__file__).parent / "fixtures" / "synthetic_kebumen_adm4.csv"


def test_leave_one_out_synthetic_regional(tmp_path):
    res = run_leave_one_out(
        snapshot_path=FIXTURE_SNAPSHOT_DIR,
        geojson_path=FIXTURE_GEOJSON,
        adm4_csv=FIXTURE_ADM4,
        cell_size_m=2000.0,
        step="now",
        method="gauss",
        out_csv_dir=tmp_path / "csv",
    )
    df_pts = res["df_points"]
    summary = res["summary"]
    assert summary["n_points"] == 20
    assert summary["skipped_count"] == 0
    assert summary["MAE"] >= 0.0
    assert summary["RMSE"] >= summary["MAE"]
    assert summary["max_error"] >= summary["MAE"]
    assert res["csv_path"].exists()

    df_csv = pd.read_csv(res["csv_path"])
    assert list(df_csv.columns) == VALIDATION_COLUMNS
    assert len(df_csv) == 21
    assert df_csv.iloc[-1]["adm4"] == "SUMMARY"
    assert "prakiraan" in str(df_csv.iloc[-1]["notes"]).lower()
    assert len(df_pts) == 20
