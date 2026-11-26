"""Pembentukan sistem persamaan linear Laplace 1D dan 2D (kanonik & regional)."""

from __future__ import annotations

import time
from collections import deque
from typing import Any

import numpy as np

import config
from src.grid_generator import (
    Grid2D,
    NODE_BOUNDARY,
    NODE_UNKNOWN,
    build_index_map,
)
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
    """Membangun matriks tridiagonal A dan vektor b untuk kasus Laplace 1D."""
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


def build_canonical_system(
    grid: Grid2D,
) -> tuple[np.ndarray, np.ndarray, dict[tuple[int, int], int], dict[int, tuple[int, int]]]:
    """Membangun A, b, index_map, inverse_map untuk model Laplace 2D kanonik."""
    boundary_mask = grid.status == NODE_BOUNDARY
    if not np.all(np.isfinite(grid.values[boundary_mask])):
        raise ValueError("Semua simpul BOUNDARY harus memiliki nilai suhu berhingga sebelum menyusun SPL.")

    index_map, inverse_map = build_index_map(grid.status, target_status=NODE_UNKNOWN)
    n = len(index_map)
    if n == 0:
        raise ValueError("Tidak ada simpul UNKNOWN pada grid kanonik.")

    A = np.zeros((n, n), dtype=float)
    b = np.zeros(n, dtype=float)

    for (i, j), k in index_map.items():
        A[k, k] = 4.0
        for ni, nj in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
            if not (0 <= ni < grid.n_rows and 0 <= nj < grid.n_cols):
                raise ValueError(f"Simpul UNKNOWN ({i}, {j}) berada di tepi grid tanpa batas.")
            nbr = (ni, nj)
            if nbr in index_map:
                A[k, index_map[nbr]] = -1.0
            elif grid.status[ni, nj] == NODE_BOUNDARY:
                b[k] += float(grid.values[ni, nj])
            else:
                raise ValueError(
                    f"Tetangga ({ni}, {nj}) dari simpul ({i}, {j}) berstatus tidak valid: {grid.status[ni, nj]}."
                )

    return A, b, index_map, inverse_map


def map_solution_to_grid(
    grid: Grid2D,
    x: np.ndarray,
    inverse_map: dict[int, tuple[int, int]],
    source_label: str = "laplace_gauss",
) -> Grid2D:
    """Memetakan vektor solusi x kembali ke array 2D grid berdasarkan inverse_map."""
    if x.shape[0] != len(inverse_map):
        raise ValueError(
            f"Panjang solusi x ({x.shape[0]}) tidak cocok dengan jumlah unknown ({len(inverse_map)})."
        )
    out = grid.copy()
    for k, (i, j) in inverse_map.items():
        out.values[i, j] = float(x[k])
        out.source[i, j] = source_label
    return out


def _count_graph_components(A: np.ndarray) -> list[list[int]]:
    """Menemukan komponen terhubung berdasarkan struktur ketetanggaan non-nol A."""
    n = A.shape[0]
    visited = [False] * n
    components: list[list[int]] = []

    for start in range(n):
        if visited[start]:
            continue
        comp: list[int] = []
        queue: deque[int] = deque([start])
        visited[start] = True
        while queue:
            u = queue.popleft()
            comp.append(u)
            neighbors = np.flatnonzero(np.abs(A[u]) > 0.0)
            for v in neighbors:
                v_int = int(v)
                if not visited[v_int]:
                    visited[v_int] = True
                    queue.append(v_int)
        components.append(comp)
    return components


def matrix_diagnostics(
    A: np.ndarray,
    b: np.ndarray | None = None,
) -> dict[str, Any]:
    """Menghitung diagnostik struktur matriks SPL (simetri, diagonal, dominansi, konektivitas)."""
    n = A.shape[0]
    diag = np.diag(A)
    off_diag = A - np.diag(diag)
    off_sum = np.sum(np.abs(off_diag), axis=1)

    is_symmetric = bool(np.allclose(A, A.T, atol=1e-12))
    all_diag_pos = bool(np.all(diag > 0.0))
    off_nonpos = bool(np.all(off_diag <= 1e-12))
    weakly_dd = bool(np.all(np.abs(diag) >= off_sum - 1e-12))
    strictly_dd = bool(np.all(np.abs(diag) > off_sum + 1e-12))
    strict_rows = int(np.sum(np.abs(diag) > off_sum + 1e-12))

    components = _count_graph_components(A)
    components_without_dirichlet: list[list[int]] = []
    if b is not None:
        for comp in components:
            # Pada graf Laplacian, baris pada komponen yang bersentuhan dengan Dirichlet
            # memiliki |diag| > off_sum (baris dominan ketat).
            has_boundary_connection = any(abs(diag[idx]) > off_sum[idx] + 1e-12 for idx in comp)
            if not has_boundary_connection:
                components_without_dirichlet.append(comp)

    return {
        "n": int(n),
        "is_symmetric": is_symmetric,
        "all_diagonal_positive": all_diag_pos,
        "off_diagonal_nonpositive": off_nonpos,
        "weakly_diagonally_dominant": weakly_dd,
        "strictly_diagonally_dominant": strictly_dd,
        "strictly_dominant_rows": strict_rows,
        "num_components": len(components),
        "components_without_dirichlet": components_without_dirichlet,
    }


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
