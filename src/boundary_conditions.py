"""Pengaturan kondisi batas Dirichlet untuk model Laplace 2D kanonik."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

import config
from src.grid_generator import Grid2D, NODE_BOUNDARY
from src.interpolation import idw_interpolate


def evaluate_synthetic_field(
    x: np.ndarray | float,
    y: np.ndarray | float,
    mode: str = "harmonic",
    params: dict[str, float] | None = None,
) -> np.ndarray | float:
    """Mengevaluasi fungsi uji analitik (konstan, linear, atau harmonik x² - y²)."""
    p = params or {}
    if mode == "constant":
        c = float(p.get("c", 28.0))
        return np.full_like(np.asarray(x, dtype=float), c) if isinstance(x, np.ndarray) else c
    if mode == "linear":
        a = float(p.get("a", 26.0))
        bx = float(p.get("bx", 2.0))
        cy = float(p.get("cy", 1.5))
        return a + bx * x + cy * y
    if mode == "harmonic":
        scale = float(p.get("scale", 1.0))
        offset = float(p.get("offset", 28.0))
        return scale * (x**2 - y**2) + offset
    raise ValueError(f"Mode kondisi batas sintetis tidak dikenal: {mode!r}")


def apply_synthetic_boundary(
    grid: Grid2D,
    mode: str = "harmonic",
    params: dict[str, float] | None = None,
) -> tuple[Grid2D, dict[str, Any]]:
    """Mengisi seluruh simpul BOUNDARY dengan fungsi analitik harmonik/linear/konstan."""
    out = grid.copy()
    mask = out.status == NODE_BOUNDARY
    vals = evaluate_synthetic_field(out.X[mask], out.Y[mask], mode=mode, params=params)
    out.values[mask] = vals
    out.source[mask] = f"synthetic_{mode}"
    meta = {
        "bc_type": "synthetic",
        "synthetic_mode": mode,
        "params": params or {},
    }
    return out, meta


def apply_idw_boundary(
    grid: Grid2D,
    points_x: np.ndarray,
    points_y: np.ndarray,
    points_temp: np.ndarray,
    power: float = config.IDW_POWER,
    k: int = config.IDW_K,
) -> tuple[Grid2D, dict[str, Any]]:
    """Mengisi simpul BOUNDARY grid kanonik dengan interpolasi IDW dari titik BMKG."""
    out = grid.copy()
    boundary_indices = np.argwhere(out.status == NODE_BOUNDARY)
    for i, j in boundary_indices:
        out.values[i, j] = idw_interpolate(
            float(out.X[i, j]),
            float(out.Y[i, j]),
            points_x,
            points_y,
            points_temp,
            power=power,
            k=k,
        )
        out.source[i, j] = "idw_boundary"

    meta = {
        "bc_type": "idw",
        "idw_power": float(power),
        "idw_k": int(k),
        "n_source_points": int(len(points_temp)),
    }
    return out, meta
