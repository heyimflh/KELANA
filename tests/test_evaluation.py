"""Pengujian modul evaluasi, benchmark ukuran grid, kekokohan, dan pemakaian ulang LU."""

from pathlib import Path

import pandas as pd
import pytest

from src.evaluation import (
    METHOD_COMPARISON_COLUMNS,
    run_benchmark,
    run_compare,
    run_robustness_experiments,
)

FIXTURE_SNAPSHOT_DIR = Path(__file__).parent / "fixtures" / "synthetic_bmkg_snapshot"
FIXTURE_GEOJSON = Path(__file__).parent / "fixtures" / "synthetic_kebumen_kecamatan.geojson"


def test_run_compare_canonical_and_outputs(tmp_path):
    res = run_compare(
        config_name="canonical",
        grid_n=5,
        bc="synthetic",
        repeats=3,
        out_csv_dir=tmp_path / "csv",
        out_plot_dir=tmp_path / "plots",
    )
    df = res["df"]
    assert list(df.columns) == METHOD_COMPARISON_COLUMNS
    assert len(df) == 3
    assert set(df["method"]) == {"gauss", "lu", "gauss_seidel"}
    assert all(df["converged"])
    assert res["csv_path"].exists()
    assert res["plot_path"].exists()
    assert res["pairwise"]["gauss_vs_lu"] < 1e-11
    assert res["pairwise"]["gauss_vs_gauss_seidel"] < 1e-5


def test_run_benchmark_mandatory_sizes_and_regional(tmp_path):
    res = run_benchmark(
        canonical_sizes=[3, 5, 7, 10],
        regional_cell_sizes=[4000.0, 2000.0],
        include_trend=False,
        include_robustness=True,
        snapshot_path=FIXTURE_SNAPSHOT_DIR,
        geojson_path=FIXTURE_GEOJSON,
        repeats=2,
        out_csv_dir=tmp_path / "csv",
        out_plot_dir=tmp_path / "plots",
    )
    assert res["all_gs_converged"] is True
    assert res["has_regional"] is True
    assert res["csv_path"].exists()
    assert res["plot_path"].exists()

    df = pd.read_csv(res["csv_path"])
    assert list(df.columns) == METHOD_COMPARISON_COLUMNS
    canonical_rows = df[(df["config"] == "canonical") & (df["scenario"] == "synthetic_harmonic")]
    assert set(canonical_rows["grid_n_or_h"].astype(int)) == {3, 5, 7, 10}
    assert any(df["method"] == "lu_reuse")
    assert any(df["scenario"] == "robustness_pivot_off")


def test_robustness_experiments_records_pivot_failure_cleanly():
    rows = run_robustness_experiments(repeats=2)
    pivot_off = [r for r in rows if r["scenario"] == "robustness_pivot_off"]
    assert len(pivot_off) == 2
    assert all(r["converged"] is False for r in pivot_off)
    tol_rows = [r for r in rows if str(r["scenario"]).startswith("robustness_tol_")]
    assert len(tol_rows) == 3
