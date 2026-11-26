"""Pengujian unit untuk penempatan anchor regional dan konversi geografis."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.anchors import assign_regional_anchors
from src.grid_generator import (
    NODE_ANCHOR,
    NODE_OUTSIDE,
    NODE_UNKNOWN,
    build_regional_grid,
    load_kebumen_polygons,
)

FIXTURE_GEOJSON = Path(__file__).parent / "fixtures" / "synthetic_kebumen_kecamatan.geojson"


def test_load_synthetic_geojson_and_build_regional_grid():
    gdf_utm, regency_geom, is_synthetic = load_kebumen_polygons(FIXTURE_GEOJSON)
    assert is_synthetic is True
    assert len(gdf_utm) == 4
    assert not regency_geom.is_empty

    grid = build_regional_grid(regency_geom, cell_size_m=2000.0)
    assert grid.is_utm is True
    assert np.any(grid.status == NODE_UNKNOWN)
    assert np.any(grid.status == NODE_OUTSIDE)
    assert grid.lat is not None and grid.lon is not None


def test_assign_anchors_averages_overlaps_and_drops_far_points():
    _, regency_geom, _ = load_kebumen_polygons(FIXTURE_GEOJSON)
    grid = build_regional_grid(regency_geom, cell_size_m=2000.0)

    # Pilih satu simpul domain untuk menguji penumpukan dua titik
    unknown_idx = np.argwhere(grid.status == NODE_UNKNOWN)
    mid_i, mid_j = unknown_idx[len(unknown_idx) // 2]
    tx = float(grid.X[mid_i, mid_j])
    ty = float(grid.Y[mid_i, mid_j])

    df = pd.DataFrame(
        [
            {
                "adm4": "SYNTH-1",
                "desa": "Desa Dekat A",
                "kecamatan": "Kec",
                "easting_m": tx + 100.0,
                "northing_m": ty - 50.0,
                "temperature_c": 28.0,
            },
            {
                "adm4": "SYNTH-2",
                "desa": "Desa Dekat B",
                "kecamatan": "Kec",
                "easting_m": tx - 80.0,
                "northing_m": ty + 40.0,
                "temperature_c": 30.0,
            },
            {
                "adm4": "SYNTH-FAR",
                "desa": "Desa Terlalu Jauh",
                "kecamatan": "Kec",
                "easting_m": tx + 50_000.0,
                "northing_m": ty + 50_000.0,
                "temperature_c": 27.0,
            },
        ]
    )

    anchored, anchors, stats = assign_regional_anchors(grid, df)
    assert stats["accepted_points"] == 2
    assert stats["dropped_count"] == 1
    assert stats["overlap_nodes_count"] == 1
    assert stats["anchor_count"] == 1
    assert anchored.status[mid_i, mid_j] == NODE_ANCHOR
    assert anchors[(int(mid_i), int(mid_j))] == pytest.approx(29.0)
    assert anchored.values[mid_i, mid_j] == pytest.approx(29.0)
