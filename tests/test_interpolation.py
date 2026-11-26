"""Pengujian interpolasi bilinear, nearest fallback, dan IDW."""

import numpy as np
import pytest

from src.grid_generator import NODE_OUTSIDE, NODE_UNKNOWN, build_canonical_grid
from src.interpolation import bilinear_interpolate, idw_interpolate


def test_bilinear_exact_on_linear_field():
    grid = build_canonical_grid(5, domain_length=4000.0)
    grid.status[:, :] = NODE_UNKNOWN
    for i in range(grid.n_rows):
        for j in range(grid.n_cols):
            grid.values[i, j] = 26.0 + 0.0004 * grid.X[i, j] + 0.0002 * grid.Y[i, j]

    qx, qy = 1350.0, 2750.0
    expected = 26.0 + 0.0004 * qx + 0.0002 * qy
    val, mode = bilinear_interpolate(grid, qx, qy)
    assert mode == "bilinear"
    assert val == pytest.approx(expected, abs=1e-12)


def test_bilinear_exact_at_grid_node():
    grid = build_canonical_grid(4, domain_length=3000.0)
    grid.status[:, :] = NODE_UNKNOWN
    grid.values[:, :] = np.arange(16, dtype=float).reshape(4, 4) + 20.0

    val, mode = bilinear_interpolate(grid, float(grid.X[2, 1]), float(grid.Y[2, 1]))
    assert mode == "bilinear"
    assert val == pytest.approx(float(grid.values[2, 1]), abs=1e-12)


def test_bilinear_falls_back_to_nearest_when_corner_outside():
    grid = build_canonical_grid(4, domain_length=3000.0)
    grid.status[:, :] = NODE_UNKNOWN
    grid.values[:, :] = 28.0
    grid.values[1, 1] = 31.5
    # Tandai satu sudut sel sebagai OUTSIDE sehingga sel tidak lengkap
    grid.status[2, 2] = NODE_OUTSIDE
    grid.values[2, 2] = np.nan

    val, mode = bilinear_interpolate(grid, 1100.0, 1100.0)
    assert mode == "nearest"
    assert val == pytest.approx(31.5)


def test_idw_exact_at_source_point():
    val = idw_interpolate(
        10.0,
        20.0,
        np.array([10.0, 100.0]),
        np.array([20.0, 200.0]),
        np.array([29.3, 25.0]),
    )
    assert val == pytest.approx(29.3)
