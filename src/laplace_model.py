"""Pembentukan sistem persamaan linear Laplace 1D dan 2D (kanonik & regional)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

import config
from src.solvers import (
    SolverResult,
    gauss_seidel,
    gaussian_elimination,
    lu_doolittle,
)


def build_linear_system_1d(
    T_left: float,
    T_right: float,
    m: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Membangun matriks tridiagonal A dan vektor b untuk kasus Laplace 1D.

    Persamaan titik interior i = 0..m-1:
        2 * T_i - T_{i-1} - T_{i+1} = 0
    dengan kondisi batas Dirichlet T_left di ujung kiri dan T_right di ujung kanan.
    """
    if not isinstance(m, (int, np.integer)) or isinstance(m, bool) or m < 1:
        raise ValueError(f"Jumlah titik interior m harus bilangan bulat >= 1, diterima {m!r}.")
    if not (np.isfinite(T_left) and np.isfinite(T_right)):
        raise ValueError("Nilai batas T_left dan T_right harus berhingga.")

    m_int = int(m)
    A = np.zeros((m_int, m_int), dtype=float)
    np.fill_diagonal(A, 2.0)
    if m_int > 1:
        idx = np.arange(m_int - 1)
        A[idx, idx + 1] = -1.0
        A[idx + 1, idx] = -1.0

    b = np.zeros(m_int, dtype=float)
    b[0] += float(T_left)
    b[m_int - 1] += float(T_right)
    return A, b


def _benchmark_single_solve(
    solver_fn: Any,
    A: np.ndarray,
    b: np.ndarray,
    repeats: int,
    **kwargs: Any,
) -> tuple[SolverResult, float, float, float]:
    """Menjalankan 1 warm-up lalu mengukur median/min/maks waktu solve."""
    _ = solver_fn(A.copy(), b.copy(), **kwargs)
    times: list[float] = []
    last_result: SolverResult | None = None
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        last_result = solver_fn(A.copy(), b.copy(), **kwargs)
        times.append(time.perf_counter() - t0)
    assert last_result is not None
    arr = np.array(times, dtype=float)
    return last_result, float(np.median(arr)), float(np.min(arr)), float(np.max(arr))


def run_laplace_1d_comparison(
    T_left: float = 30.0,
    T_right: float = 26.0,
    m: int = 3,
    repeats: int = config.TIMING_REPEATS,
    tol: float = config.GS_TOLERANCE,
    max_iter: int = config.GS_MAX_ITER,
) -> dict[str, Any]:
    """Menjalankan kasus Laplace 1D pada ketiga solver dan membandingkan terhadap solusi acuan."""
    A, b = build_linear_system_1d(T_left, T_right, m)
    x_ref = np.linalg.solve(A, b)

    # Solusi analitik linear untuk kasus 1D tunak: T(k) = T_left + k*(T_right - T_left)/(m + 1)
    k_idx = np.arange(1, m + 1, dtype=float)
    x_analytic = float(T_left) + k_idx * (float(T_right) - float(T_left)) / float(m + 1)

    solvers = [
        ("gauss", gaussian_elimination, {}),
        ("lu", lu_doolittle, {}),
        ("gauss_seidel", gauss_seidel, {"tol": tol, "max_iter": max_iter}),
    ]

    results: list[dict[str, Any]] = []
    for name, fn, kwargs in solvers:
        res, t_med, t_min, t_max = _benchmark_single_solve(fn, A, b, repeats, **kwargs)
        ea = float(np.max(np.abs(res.x - x_ref)))
        ref_norm = float(np.max(np.abs(x_ref)))
        er = ea / ref_norm if ref_norm > 0 else 0.0
        results.append(
            {
                "method": name,
                "result": res,
                "time_median_s": t_med,
                "time_min_s": t_min,
                "time_max_s": t_max,
                "Ea": ea,
                "Er": er,
            }
        )

    return {
        "T_left": float(T_left),
        "T_right": float(T_right),
        "m": int(m),
        "A": A,
        "b": b,
        "x_ref": x_ref,
        "x_analytic": x_analytic,
        "methods": results,
    }
