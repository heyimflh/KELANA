"""Pengujian layanan Location Search (nama desa, koordinat, kecamatan, caching)."""

from pathlib import Path

import pandas as pd
import pytest

from src.location_service import (
    LOCATION_RESULT_COLUMNS,
    OutsideStudyAreaError,
    format_location_result,
    load_or_run_regional_solution,
    locate_by_coordinate,
    locate_by_district,
    locate_by_village,
    parse_coordinate_pair,
    resolve_district_representative_point,
)

FIXTURE_SNAPSHOT_DIR = Path(__file__).parent / "fixtures" / "synthetic_bmkg_snapshot"
FIXTURE_GEOJSON = Path(__file__).parent / "fixtures" / "synthetic_kebumen_kecamatan.geojson"
FIXTURE_ADM4 = Path(__file__).parent / "fixtures" / "synthetic_kebumen_adm4.csv"


def test_parse_coordinate_pair_and_decimal_comma():
    lat, lon = parse_coordinate_pair("-7.6065, 109.5142")
    assert lat == pytest.approx(-7.6065)
    assert lon == pytest.approx(109.5142)

    lat2, lon2 = parse_coordinate_pair("-7,6065; 109,5142")
    assert lat2 == pytest.approx(-7.6065)
    assert lon2 == pytest.approx(109.5142)

    lat3, lon3 = parse_coordinate_pair("-7,6065, 109,5142")
    assert lat3 == pytest.approx(-7.6065)
    assert lon3 == pytest.approx(109.5142)

    with pytest.raises(ValueError):
        parse_coordinate_pair("bukan_koordinat")

    with pytest.raises(ValueError):
        parse_coordinate_pair("-95.0, 109.5")


def test_location_search_village_coord_district_and_cache(tmp_path):
    bundle1 = load_or_run_regional_solution(
        snapshot_path=FIXTURE_SNAPSHOT_DIR,
        geojson_path=FIXTURE_GEOJSON,
        adm4_csv=FIXTURE_ADM4,
        cell_size_m=2000.0,
        step="now",
        out_dir=tmp_path,
    )
    assert bundle1["reused_cache"] is False

    # Pemanggilan kedua dengan skenario & snapshot sama harus memakai cache
    bundle2 = load_or_run_regional_solution(
        snapshot_path=FIXTURE_SNAPSHOT_DIR,
        geojson_path=FIXTURE_GEOJSON,
        adm4_csv=FIXTURE_ADM4,
        cell_size_m=2000.0,
        step="now",
        out_dir=tmp_path,
    )
    assert bundle2["reused_cache"] is True

    # 1. Desa anchor menampilkan dua nilai (t_gauss & t_bmkg_anchor)
    res_v = locate_by_village("SYNTH-07", bundle2, out_dir=tmp_path)
    assert res_v["csv_path"].exists()
    df_v = pd.read_csv(res_v["csv_path"])
    assert list(df_v.columns) == LOCATION_RESULT_COLUMNS
    assert pd.notna(res_v["record"]["t_bmkg_anchor"])
    assert pd.notna(res_v["record"]["t_gauss"])
    assert set(res_v["solver_metrics"].keys()) == {"gauss", "lu", "gauss_seidel"}
    assert res_v["calc_trace"] is not None
    rendered = format_location_result(res_v)
    for marker in (
        "[TAHAP 1]",
        "[TAHAP 2A]",
        "[TAHAP 2B]",
        "[TAHAP 2C]",
        "[TAHAP 3]",
        "[TAHAP 4]",
        "PERBANDINGAN SELISIH HASIL AKHIR ANTAR-METODE",
        "Galat Rel (%)",
        "ms",
    ):
        assert marker in rendered
    assert rendered.index("[TAHAP 2C]") < rendered.index("[TAHAP 4]")

    # 2. Koordinat di dalam poligon vs di luar poligon
    res_c = locate_by_coordinate(-7.67, 109.66, bundle2, out_dir=tmp_path)
    assert res_c["csv_path"].exists()
    assert res_c["record"]["interp"] in ("bilinear", "nearest")

    with pytest.raises(OutsideStudyAreaError):
        locate_by_coordinate(-6.20, 106.82, bundle2, out_dir=tmp_path)  # Jakarta -> di luar Kebumen

    # 3. Kecamatan representatif & distribusi
    res_d = locate_by_district(
        "SYNTHETIC Kecamatan Tengah",
        bundle2,
        distribution=True,
        out_dir=tmp_path,
    )
    assert res_d["csv_path"].exists()
    assert res_d["distribution"] is not None
    assert res_d["distribution"]["node_count"] > 0
    assert res_d["distribution_csv_path"].exists()


def test_district_representative_point_falls_back_inside_concave_polygon():
    import geopandas as gpd
    from shapely.geometry import Point, Polygon

    # Poligon berbentuk huruf C sehingga rata-rata desa jatuh di luar poligon
    c_poly = Polygon([(0, 0), (10000, 0), (10000, 2000), (2000, 2000), (2000, 8000), (10000, 8000), (10000, 10000), (0, 10000)])
    gdf = gpd.GeoDataFrame({"kecamatan": ["Kec C"]}, geometry=[c_poly], crs="EPSG:32749")
    villages_df = pd.DataFrame(
        [
            {"kecamatan": "Kec C", "easting_m": 9000.0, "northing_m": 1000.0},
            {"kecamatan": "Kec C", "easting_m": 9000.0, "northing_m": 9000.0},
        ]
    )
    # Rata-rata = (9000, 5000) yang berada di lubang huruf C (di luar poligon!)
    _, poly, rx, ry, _, _, src = resolve_district_representative_point("Kec C", gdf, villages_df)
    assert src == "polygon_representative_point"
    assert poly.covers(Point(rx, ry))
