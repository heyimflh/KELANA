"""Solver iteratif Gauss-Seidel buatan sendiri."""

import time

import numpy as np

import config
from src.solvers.base import (
    SolverResult,
    compute_residual_inf,
    inf_norm,
    prepare_system,
)


def gauss_seidel(
    A: np.ndarray,
    b: np.ndarray,
    x0: np.ndarray | None = None,
    tol: float = config.GS_TOLERANCE,
    residual_tol: float = config.GS_RESIDUAL_TOL,
    max_iter: int = config.GS_MAX_ITER,
    pivot_eps: float = config.PIVOT_EPS,
) -> SolverResult:
    """Menyelesaikan A·x = b secara iteratif dengan metode Gauss-Seidel.

    Berhenti apabila galat relatif < tol DAN residual ||Ax - b||_inf < residual_tol.
    Jika max_iter terlampaui, mengembalikan converged=False tanpa memaksakan hasil.
    """
    A_copy, b_copy = prepare_system(A, b)
    n = A_copy.shape[0]
    if max_iter < 1:
        raise ValueError("max_iter harus bernilai minimal 1.")

    diag = np.diag(A_copy)
    if np.any(np.abs(diag) < pivot_eps):
        zero_idx = int(np.argmax(np.abs(diag) < pivot_eps))
        raise ValueError(
            f"Diagonal matriks nol pada indeks {zero_idx}: tidak dapat menjalankan Gauss-Seidel."
        )

    # Diagnostik dominansi diagonal
    off_diag_sum = np.sum(np.abs(A_copy), axis=1) - np.abs(diag)
    is_weakly_dd = bool(np.all(np.abs(diag) >= off_diag_sum))
    is_strictly_dd = bool(np.all(np.abs(diag) > off_diag_sum))

    if x0 is None:
        x = np.zeros(n, dtype=float)
    else:
        x = np.array(x0, dtype=float, copy=True)
        if x.ndim != 1 or x.shape[0] != n:
            raise ValueError(f"Tebakan awal x0 harus 1D panjang {n}, diterima {x.shape}.")
        if not np.all(np.isfinite(x)):
            raise ValueError("Tebakan awal x0 tidak boleh mengandung NaN atau Inf.")

    # Pisahkan bagian non-diagonal agar perkalian baris mengabaikan elemen diagonal
    A_off = A_copy.copy()
    np.fill_diagonal(A_off, 0.0)
    inv_diag = 1.0 / diag

    # Indeks non-nol per baris menjaga sifat iterasi tanpa membuang operasi pada elemen 0
    nz_cols = [np.flatnonzero(A_off[i]) for i in range(n)]
    nz_vals = [A_off[i, cols] for i, cols in enumerate(nz_cols)]

    t_start = time.perf_counter()
    converged = False
    rel_error = float("inf")
    residual_inf = float("inf")
    iterations_done = 0

    for k in range(1, max_iter + 1):
        x_prev = x.copy()
        for i in range(n):
            cols = nz_cols[i]
            off_sum = float(np.dot(nz_vals[i], x[cols])) if cols.size > 0 else 0.0
            x[i] = (b_copy[i] - off_sum) * inv_diag[i]

        diff_norm = inf_norm(x - x_prev)
        x_norm = max(inf_norm(x), 1e-12)
        rel_error = diff_norm / x_norm
        iterations_done = k

        if not np.all(np.isfinite(x)):
            converged = False
            residual_inf = float("inf")
            break

        if rel_error < tol:
            residual_inf = compute_residual_inf(A_copy, x, b_copy)
            if residual_inf < residual_tol:
                converged = True
                break

    elapsed = time.perf_counter() - t_start
    if not converged and np.all(np.isfinite(x)):
        residual_inf = compute_residual_inf(A_copy, x, b_copy)

    return SolverResult(
        x=x,
        method="gauss_seidel",
        time_s=elapsed,
        iterations=iterations_done,
        converged=converged,
        residual_inf=residual_inf,
        meta={
            "tol": tol,
            "residual_tol": residual_tol,
            "max_iter": max_iter,
            "last_rel_error": rel_error,
            "weakly_diagonally_dominant": is_weakly_dd,
            "strictly_diagonally_dominant": is_strictly_dd,
        },
    )
