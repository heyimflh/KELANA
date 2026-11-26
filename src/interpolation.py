"""Interpolasi spasial: IDW, bilinear, dan fallback simpul valid terdekat."""

from __future__ import annotations

import numpy as np

import config
from src.grid_generator import Grid2D, NODE_OUTSIDE


def idw_interpolate(
    target_x: float,
    target_y: float,
    points_x: np.ndarray,
    points_y: np.ndarray,
    points_values: np.ndarray,
    power: float = config.IDW_POWER,
    k: int = config.IDW_K,
) -> float:
    """Mengestimasi nilai di (target_x, target_y) memakai Inverse Distance Weighting (IDW)."""
    px = np.asarray(points_x, dtype=float)
    py = np.asarray(points_y, dtype=float)
    pv = np.asarray(points_values, dtype=float)

    if px.size == 0 or px.shape != py.shape or px.shape != pv.shape:
        raise ValueError("Titik sumber IDW kosong atau dimensinya tidak konsisten.")
    if k < 1:
        raise ValueError("Jumlah tetangga terdekat k harus >= 1.")

    dists = np.hypot(px - float(target_x), py - float(target_y))
    exact_mask = dists <= 1e-12
    if np.any(exact_mask):
        return float(np.mean(pv[exact_mask]))

    k_eff = min(int(k), dists.size)
    nearest_idx = np.argsort(dists)[:k_eff]
    nearest_dists = dists[nearest_idx]
    nearest_vals = pv[nearest_idx]

    weights = 1.0 / (nearest_dists ** float(power))
    return float(np.sum(weights * nearest_vals) / np.sum(weights))


def locate_cell(
    x: float,
    y: float,
    grid: Grid2D,
) -> tuple[int, int, float, float] | None:
    """Menentukan indeks sel grid (i, j) dan posisi relatif (u, v) dalam [0, 1] untuk (x, y)."""
    if grid.n_rows < 2 or grid.n_cols < 2:
        return None
    x_min, x_max = float(grid.x_coords[0]), float(grid.x_coords[-1])
    y_min, y_max = float(grid.y_coords[0]), float(grid.y_coords[-1])

    eps = 1e-9 * max(grid.h, 1.0)
    if x < x_min - eps or x > x_max + eps or y < y_min - eps or y > y_max + eps:
        return None

    x_clamped = min(max(float(x), x_min), x_max)
    y_clamped = min(max(float(y), y_min), y_max)

    j = int(np.searchsorted(grid.x_coords, x_clamped, side="right") - 1)
    i = int(np.searchsorted(grid.y_coords, y_clamped, side="right") - 1)
    j = min(max(j, 0), grid.n_cols - 2)
    i = min(max(i, 0), grid.n_rows - 2)

    u = (x_clamped - float(grid.x_coords[j])) / grid.h
    v = (y_clamped - float(grid.y_coords[i])) / grid.h
    u = min(max(u, 0.0), 1.0)
    v = min(max(v, 0.0), 1.0)
    return i, j, u, v


def nearest_valid_node(
    x: float,
    y: float,
    grid: Grid2D,
) -> float:
    """Mengembalikan nilai simpul valid (status != OUTSIDE dan berhingga) terdekat dari (x, y)."""
    valid_mask = (grid.status != NODE_OUTSIDE) & np.isfinite(grid.values)
    if not np.any(valid_mask):
        raise ValueError("Grid tidak memiliki simpul valid untuk interpolasi.")

    valid_x = grid.X[valid_mask]
    valid_y = grid.Y[valid_mask]
    valid_vals = grid.values[valid_mask]
    dists = np.hypot(valid_x - float(x), valid_y - float(y))
    return float(valid_vals[int(np.argmin(dists))])


def bilinear_interpolate(
    grid: Grid2D,
    x: float,
    y: float,
) -> tuple[float, str]:
    """Mengestimasi suhu pada (x, y) memakai interpolasi bilinear dengan fallback nearest.

    Sesuai PRD 7.8:
    - Bila keempat sudut sel berada di domain V dan bernilai, pakai bilinear.
    - Bila ada sudut di luar domain atau di luar batas sel, jatuh ke simpul valid terdekat ('nearest').
    """
    cell = locate_cell(x, y, grid)
    if cell is not None:
        i, j, u, v = cell
        corners_ij = ((i, j), (i, j + 1), (i + 1, j), (i + 1, j + 1))
        if all(
            grid.status[ci, cj] != NODE_OUTSIDE and np.isfinite(grid.values[ci, cj])
            for ci, cj in corners_ij
        ):
            t00 = float(grid.values[i, j])
            t10 = float(grid.values[i, j + 1])
            t01 = float(grid.values[i + 1, j])
            t11 = float(grid.values[i + 1, j + 1])
            val = (
                (1.0 - u) * (1.0 - v) * t00
                + u * (1.0 - v) * t10
                + (1.0 - u) * v * t01
                + u * v * t11
            )
            return float(val), "bilinear"

    return nearest_valid_node(x, y, grid), "nearest"
