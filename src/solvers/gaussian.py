"""Solver Eliminasi Gauss buatan sendiri dengan partial pivoting."""

import time

import numpy as np

import config
from src.solvers.base import SolverResult, compute_residual_inf, prepare_system


def gaussian_elimination(
    A: np.ndarray,
    b: np.ndarray,
    pivot: bool = True,
    pivot_eps: float = config.PIVOT_EPS,
) -> SolverResult:
    """Menyelesaikan A·x = b menggunakan Eliminasi Gauss dengan partial pivoting.

    Parameters
    ----------
    A : np.ndarray
        Matriks koefisien bujur sangkar (n x n). Tidak dimodifikasi.
    b : np.ndarray
        Vektor ruas kanan (n,). Tidak dimodifikasi.
    pivot : bool, optional
        Aktifkan partial pivoting baris (default True).
    pivot_eps : float, optional
        Ambang batas deteksi matriks singular.

    Returns
    -------
    SolverResult
        Hasil solusi beserta waktu solve dan residual ||Ax - b||_inf.
    """
    U, rhs = prepare_system(A, b)
    n = U.shape[0]
    pivot_swaps = 0

    t_start = time.perf_counter()

    # Eliminasi maju ke bentuk segitiga atas
    for k in range(n - 1):
        if pivot:
            rel_idx = int(np.argmax(np.abs(U[k:, k])))
            p_row = k + rel_idx
            if p_row != k:
                U[[k, p_row], k:] = U[[p_row, k], k:]
                rhs[k], rhs[p_row] = rhs[p_row], rhs[k]
                pivot_swaps += 1

        diag_val = U[k, k]
        if abs(diag_val) < pivot_eps:
            raise ValueError(
                f"Matriks singular pada langkah {k}: |pivot| = {abs(diag_val):.3e} < {pivot_eps:.1e}"
            )

        factors = U[k + 1 :, k] / diag_val
        nz_rows = np.flatnonzero(factors) + (k + 1)
        if nz_rows.size > 0:
            nz_factors = factors[nz_rows - (k + 1)]
            nz_cols = np.flatnonzero(U[k, k + 1 :]) + (k + 1)
            if nz_cols.size > 0:
                U[nz_rows[:, None], nz_cols] -= np.outer(nz_factors, U[k, nz_cols])
            U[nz_rows, k] = 0.0
            if rhs[k] != 0.0:
                rhs[nz_rows] -= nz_factors * rhs[k]

    if abs(U[n - 1, n - 1]) < pivot_eps:
        raise ValueError(
            f"Matriks singular pada baris terakhir: |pivot| = {abs(U[n - 1, n - 1]):.3e} < {pivot_eps:.1e}"
        )

    # Substitusi mundur
    x = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        tail_sum = float(np.dot(U[i, i + 1 :], x[i + 1 :])) if i + 1 < n else 0.0
        x[i] = (rhs[i] - tail_sum) / U[i, i]

    elapsed = time.perf_counter() - t_start
    residual_inf = compute_residual_inf(A, x, b)

    return SolverResult(
        x=x,
        method="gauss",
        time_s=elapsed,
        iterations=None,
        converged=True,
        residual_inf=residual_inf,
        meta={
            "pivot_enabled": pivot,
            "pivot_swaps": pivot_swaps,
        },
    )
