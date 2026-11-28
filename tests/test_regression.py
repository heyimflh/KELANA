"""Pengujian regresi, reproduksibilitas (M8), audit aturan solver, dan integrasi CLI."""

import re
from pathlib import Path

import pandas as pd

import config
import main as cli_main

FIXTURE_SNAPSHOT_DIR = Path(__file__).parent / "fixtures" / "synthetic_bmkg_snapshot"
FIXTURE_GEOJSON = Path(__file__).parent / "fixtures" / "synthetic_kebumen_kecamatan.geojson"
FIXTURE_ADM4 = Path(__file__).parent / "fixtures" / "synthetic_kebumen_adm4.csv"


def test_solvers_do_not_use_forbidden_linalg_or_scipy():
    solvers_dir = config.BASE_DIR / "src" / "solvers"
    forbidden = re.compile(r"(numpy\.linalg|np\.linalg|scipy\.linalg|scipy\.sparse\.linalg)")
    for py_file in solvers_dir.glob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        assert not forbidden.search(content), f"Pustaka terlarang ditemukan di {py_file}"


def test_reproducibility_identical_temperature_csv_from_same_snapshot(tmp_path):
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"

    base_args = [
        "map",
        "--snapshot",
        str(FIXTURE_SNAPSHOT_DIR),
        "--geojson",
        str(FIXTURE_GEOJSON),
        "--adm4",
        str(FIXTURE_ADM4),
        "--cell-size",
        "2000",
        "--repeats",
        "2",
        "--no-plot",
    ]
    assert cli_main.main(base_args + ["--out", str(out1)]) == config.EXIT_SUCCESS
    assert cli_main.main(base_args + ["--out", str(out2)]) == config.EXIT_SUCCESS

    csv1 = next((out1 / "runs").glob("*/csv/temperature_results.csv"))
    csv2 = next((out2 / "runs").glob("*/csv/temperature_results.csv"))
    df1 = pd.read_csv(csv1)
    df2 = pd.read_csv(csv2)
    pd.testing.assert_frame_equal(df1, df2)


def test_cli_exit_codes_and_subcommands_end_to_end(tmp_path):
    assert cli_main.main(["demo1d", "--repeats", "2"]) == config.EXIT_SUCCESS

    exit_out = cli_main.main(
        [
            "locate",
            "--coord",
            "-6.20, 106.82",
            "--snapshot",
            str(FIXTURE_SNAPSHOT_DIR),
            "--geojson",
            str(FIXTURE_GEOJSON),
            "--cell-size",
            "2000",
            "--out",
            str(tmp_path),
        ]
    )
    assert exit_out == config.EXIT_OUTSIDE_STUDY_AREA

    exit_hist = cli_main.main(["history", "--out", str(tmp_path)])
    assert exit_hist == config.EXIT_SUCCESS

    # Pastikan format koordinat negatif tanpa tanda '=' tetap diterima argparse
    exit_coord = cli_main.main(
        [
            "locate",
            "--coord",
            "-7.67,109.66",
            "--snapshot",
            str(FIXTURE_SNAPSHOT_DIR),
            "--geojson",
            str(FIXTURE_GEOJSON),
            "--cell-size",
            "2000",
            "--out",
            str(tmp_path),
            "--no-color",
        ]
    )
    assert exit_coord == config.EXIT_SUCCESS

    from src.cli_theme import format_human_pct

    assert format_human_pct(0.0) == "0.0000 %"
    assert format_human_pct(9.435e-08) == "0.000000094 %"
