"""Pengujian akuisisi data BMKG, parsing JSON, validasi kualitas, dan konversi UTM."""

import json
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

import config
from src.coordinate_converter import to_geo, to_utm
from src.data_fetcher import (
    fetch_adm4_weather,
    fetch_bmkg_snapshot,
    load_adm4_list,
    validate_adm4_csv,
)
from src.data_processor import (
    list_available_forecast_times,
    parse_weather,
    process_snapshot,
    select_scenario_time,
)

FIXTURE_SNAPSHOT_DIR = Path(__file__).parent / "fixtures" / "synthetic_bmkg_snapshot"
FIXTURE_ADM4_CSV = Path(__file__).parent / "fixtures" / "synthetic_kebumen_adm4.csv"


def test_utm_roundtrip_kebumen_coordinates():
    # Koordinat di wilayah Kabupaten Kebumen (WGS84 -> UTM 49S -> WGS84)
    lon_in, lat_in = 109.6540, -7.6685
    easting, northing = to_utm(lon_in, lat_in)
    assert 300_000.0 < easting < 450_000.0
    assert 9_100_000.0 < northing < 9_250_000.0

    lon_out, lat_out = to_geo(easting, northing)
    assert lon_out == pytest.approx(lon_in, abs=1e-7)
    assert lat_out == pytest.approx(lat_in, abs=1e-7)


def test_validate_adm4_csv_template_and_fixture():
    template_report = validate_adm4_csv(
        config.GEOGRAPHIC_DATA_DIR / "kebumen_adm4.template.csv"
    )
    assert template_report["exists"] is True
    assert template_report["valid"] is False

    fixture_report = validate_adm4_csv(FIXTURE_ADM4_CSV, allow_synthetic=True)
    assert fixture_report["valid"] is True
    assert fixture_report["row_count"] == 20


def test_parse_weather_nested_bmkg_structure():
    sample_files = [
        p for p in sorted(FIXTURE_SNAPSHOT_DIR.glob("bmkg_*.json"))
        if p.name != "bmkg_snapshot.json"
    ]
    sample_file = sample_files[0]
    with sample_file.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)

    rows = parse_weather(payload, fetched_at="2026-11-26T07:00:00+07:00", tipe="Desa")
    assert len(rows) == 3
    first = rows[0]
    assert first["adm4"].startswith("SYNTH-")
    assert first["local_datetime"] == "2026-11-26 09:00:00"
    assert 15.0 <= first["temperature_c"] <= 40.0
    assert first["bmkg_humidity"] is not None
    assert first["bmkg_wind_speed"] is not None


def test_process_synthetic_snapshot_and_time_selection(tmp_path):
    out_temp = tmp_path / "temperature_data.csv"
    out_villages = tmp_path / "kebumen_villages.csv"

    summary = process_snapshot(
        snapshot_path=FIXTURE_SNAPSHOT_DIR,
        adm4_csv=FIXTURE_ADM4_CSV,
        out_temp_csv=out_temp,
        out_villages_csv=out_villages,
    )
    assert summary["is_synthetic"] is True
    assert summary["village_count"] == 20
    assert summary["valid_rows"] == 60
    assert out_temp.exists()
    assert out_villages.exists()

    df_temp = pd.read_csv(out_temp)
    assert set(
        [
            "adm4",
            "desa",
            "kecamatan",
            "latitude",
            "longitude",
            "easting_m",
            "northing_m",
            "local_datetime",
            "temperature_c",
        ]
    ).issubset(df_temp.columns)

    times_df = list_available_forecast_times(df_temp)
    assert len(times_df) == 3
    assert all(times_df["valid_points"] == 20)

    chosen, df_scen, meta = select_scenario_time(
        df_temp,
        step="+3h",
        reference_now=datetime(2026, 11, 26, 9, 0, 0),
    )
    assert chosen == "2026-11-26 12:00:00"
    assert len(df_scen) == 20
    assert meta["missing_points_count"] == 0


def test_process_filters_out_of_range_temp_bad_coord_and_duplicates(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    def make_payload(adm4, lat, lon, entries):
        return {
            "lokasi": {
                "adm4": adm4,
                "desa": f"SYNTHETIC_{adm4}",
                "kecamatan": "SYNTHETIC_KEC",
                "kotkab": "SYNTHETIC_KAB",
                "provinsi": "Jawa Tengah",
                "lat": lat,
                "lon": lon,
            },
            "data": [{"cuaca": [entries]}],
        }

    p1 = make_payload(
        "SYNTH-A",
        -7.66,
        109.65,
        [
            {"local_datetime": "2026-11-26 09:00:00", "t": 28.5, "analysis_date": "2026-11-26 06:00:00"},
            {"local_datetime": "2026-11-26 09:00:00", "t": 29.0, "analysis_date": "2026-11-26 07:00:00"},
            {"local_datetime": "2026-11-26 12:00:00", "t": 48.0, "analysis_date": "2026-11-26 07:00:00"},
        ],
    )
    p2 = make_payload(
        "SYNTH-OUT",
        0.5,
        109.65,
        [{"local_datetime": "2026-11-26 09:00:00", "t": 27.0, "analysis_date": "2026-11-26 07:00:00"}],
    )

    (raw_dir / "bmkg_a.json").write_text(json.dumps(p1), encoding="utf-8")
    (raw_dir / "bmkg_out.json").write_text(json.dumps(p2), encoding="utf-8")
    manifest = {
        "fetched_at": "2026-11-26T07:00:00+07:00",
        "is_synthetic": True,
        "files": [
            {"adm4": "SYNTH-A", "file": "bmkg_a.json"},
            {"adm4": "SYNTH-OUT", "file": "bmkg_out.json"},
        ],
    }
    (raw_dir / "bmkg_snapshot.json").write_text(json.dumps(manifest), encoding="utf-8")

    summary = process_snapshot(
        snapshot_path=raw_dir,
        out_temp_csv=tmp_path / "temp.csv",
        out_villages_csv=tmp_path / "villages.csv",
    )
    assert summary["valid_rows"] == 1
    assert summary["excluded_count"] == 2
    assert summary["dedup_removed"] == 1

    df_clean = pd.read_csv(tmp_path / "temp.csv")
    assert df_clean.loc[0, "temperature_c"] == pytest.approx(29.0)


def test_fetch_rate_limit_and_retry_with_mock_network(tmp_path):
    adm4_csv = tmp_path / "adm4.csv"
    adm4_csv.write_text(
        "adm4,desa,kecamatan,tipe\n"
        "33.05.01.2001,Uji Satu,Kec A,Desa\n"
        "33.05.01.2002,Uji Dua,Kec A,Desa\n",
        encoding="utf-8",
    )

    valid_json = {
        "lokasi": {
            "adm4": "33.05.01.2001",
            "desa": "Uji Satu",
            "kecamatan": "Kec A",
            "lat": -7.66,
            "lon": 109.65,
        },
        "data": [{"cuaca": [[{"local_datetime": "2026-11-26 09:00:00", "t": 28.0}]]}],
    }

    fail_resp = MagicMock()
    fail_resp.status_code = 503
    ok_resp = MagicMock()
    ok_resp.status_code = 200
    ok_resp.json.return_value = valid_json
    ok_resp.raise_for_status.return_value = None

    mock_session = MagicMock()
    # Permintaan 1 gagal sekali lalu sukses; permintaan 2 sukses langsung
    mock_session.get.side_effect = [fail_resp, ok_resp, ok_resp]

    sleep_calls: list[float] = []
    clock = {"t": 0.0}

    def fake_sleep(dt: float) -> None:
        sleep_calls.append(dt)
        clock["t"] += dt

    def fake_monotonic() -> float:
        return clock["t"]

    manifest = fetch_bmkg_snapshot(
        adm4_csv=adm4_csv,
        raw_dir=tmp_path / "raw",
        delay_s=0.5,  # Harus otomatis dikunci minimal config.REQUEST_DELAY_S (1.1s)
        max_retries=2,
        session=mock_session,
        sleep_fn=fake_sleep,
        monotonic_fn=fake_monotonic,
    )

    assert manifest["success_count"] == 2
    assert manifest["failure_count"] == 0
    assert (tmp_path / "raw" / "bmkg_snapshot.json").exists()
    # Terdapat tidur untuk backoff (1.0s) dan jeda rate limit antar request (>= 1.1s)
    assert any(dt >= 1.1 - 1e-9 for dt in sleep_calls)


def test_fetch_skips_permanent_404_without_retry_and_prunes_stale_files(tmp_path):
    adm4_csv = tmp_path / "adm4.csv"
    adm4_csv.write_text(
        "adm4,desa,kecamatan,tipe\n"
        "33.05.11.2001,Bojongsari,Alian,desa\n"
        "33.05.01.2001,Argopeni,Ayah,desa\n",
        encoding="utf-8",
    )
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    stale_file = raw_dir / "bmkg_33.05.01.2001_19990101_000000.json"
    stale_file.write_text("{}", encoding="utf-8")

    not_found_resp = MagicMock()
    not_found_resp.status_code = 404
    not_found_resp.reason = "Not Found"

    ok_resp = MagicMock()
    ok_resp.status_code = 200
    ok_resp.json.return_value = {
        "lokasi": {"adm4": "33.05.01.2001", "desa": "Argopeni", "kecamatan": "Ayah", "lat": -7.7, "lon": 109.4},
        "data": [{"cuaca": [[{"local_datetime": "2026-11-26 14:00:00", "t": 27.0}]]}],
    }
    ok_resp.raise_for_status.return_value = None

    mock_session = MagicMock()
    mock_session.headers = {}
    mock_session.get.side_effect = [not_found_resp, ok_resp]

    events: list[dict] = []
    clock = {"t": 0.0}

    def fake_sleep(dt: float) -> None:
        clock["t"] += dt

    manifest = fetch_bmkg_snapshot(
        adm4_csv=adm4_csv,
        raw_dir=raw_dir,
        max_retries=3,
        session=mock_session,
        sleep_fn=fake_sleep,
        monotonic_fn=lambda: clock["t"],
        progress_cb=events.append,
        prune_old=True,
    )

    # 404 tidak boleh di-retry 3x -> total get hanya 2 panggilan (1 untuk 404, 1 untuk 200)
    assert mock_session.get.call_count == 2
    assert manifest["success_count"] == 1
    assert manifest["unavailable_count"] == 1
    assert manifest["failure_count"] == 0
    assert manifest["pruned_count"] == 1
    assert not stale_file.exists()
    assert manifest["unavailable_adm4"][0]["adm4"] == "33.05.11.2001"
    assert any(e.get("phase") == "item_done" and e.get("status") == "unavailable" for e in events)
    assert events[-1]["phase"] == "complete"
