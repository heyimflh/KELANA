"""Pengujian modul riwayat eksekusi (run_id, history.csv, run_meta.json, run_report.md)."""

from pathlib import Path

import pandas as pd

from src.history import (
    HISTORY_COLUMNS,
    generate_run_id,
    get_run_detail,
    list_history,
    record_run,
)


def test_history_record_and_read(tmp_path):
    run_id = generate_run_id("map", runs_dir=tmp_path / "runs")
    assert run_id.endswith("-map")

    snap_manifest = tmp_path / "bmkg_snapshot.json"
    snap_manifest.write_text('{"fetched_at": "2026-11-26T07:00:00+07:00"}', encoding="utf-8")

    rec = record_run(
        run_id=run_id,
        jenis="map",
        waktu_skenario="2026-11-26 12:00:00",
        parameters={"cell_size_m": 1000.0},
        summary={"temp_mean_c": 29.8},
        summary_text="mean=29.80 C",
        files={"temperature_results_csv": "dummy.csv"},
        snapshot_path=snap_manifest,
        out_dir=tmp_path,
        is_synthetic=True,
    )

    assert rec["meta_path"].exists()
    assert rec["report_path"].exists()
    assert rec["history_csv"].exists()
    assert (rec["run_dir"] / "bmkg_snapshot.json").exists()

    report_text = rec["report_path"].read_text(encoding="utf-8")
    assert "Sumber data: BMKG" in report_text
    assert "prakiraan" in report_text.lower()

    df = list_history(out_dir=tmp_path)
    assert list(df.columns) == HISTORY_COLUMNS
    assert len(df) == 1
    assert df.loc[0, "run_id"] == run_id

    detail = get_run_detail(run_id, out_dir=tmp_path)
    assert detail["meta"]["jenis"] == "map"
    assert len(detail["existing_files"]) >= 3
