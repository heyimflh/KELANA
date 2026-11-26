"""Interpolasi spasial: IDW (untuk batas/baseline) serta bilinear & nearest (F8)."""

from __future__ import annotations

import numpy as np

import config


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
