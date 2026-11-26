"""Solver iteratif Gauss-Seidel buatan sendiri."""

import math
import time

import numpy as np

import config
from src.solvers.base import (
    SolverResult,
    compute_residual_inf,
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
        x_init = np.zeros(n, dtype=float)
    else:
        x_init = np.array(x0, dtype=float, copy=True)
        if x_init.ndim != 1 or x_init.shape[0] != n:
            raise ValueError(
                f"Tebakan awal x0 harus 1D panjang {n}, diterima {x_init.shape}."
            )
        if not np.all(np.isfinite(x_init)):
            raise ValueError("Tebakan awal x0 tidak boleh mengandung NaN atau Inf.")

    # Pisahkan elemen luar-diagonal agar komputasi baris tidak menyentuh diagonal
    A_off = A_copy.copy()
    np.fill_diagonal(A_off, 0.0)
    inv_diag = 1.0 / diag

    row_pairs: list[tuple[tuple[int, float], ...]] = [
        tuple((int(c), float(A_off[i, c])) for c in np.flatnonzero(A_off[i]))
        for i in range(n)
    ]
    b_list: list[float] = b_copy.tolist()
    inv_d_list: list[float] = inv_diag.tolist()
    x_list: list[float] = x_init.tolist()

    t_start = time.perf_counter()
    converged = False
    rel_error = float("inf")
    residual_inf = float("inf")
    iterations_done = 0
    diverged = False

    for k in range(1, max_iter + 1):
        max_diff = 0.0
        max_x = 0.0
        for i in range(n):
            old_xi = x_list[i]
            off_sum = 0.0
            for col_idx, a_val in row_pairs[i]:
                off_sum += a_val * x_list[col_idx]
            new_xi = (b_list[i] - off_sum) * inv_d_list[i]
            if not math.isfinite(new_xi):
                diverged = True
                x_list[i] = new_xi
                break
            x_list[i] = new_xi

            diff = abs(new_xi - old_xi)
            if diff > max_diff:
                max_diff = diff
            abs_xi = abs(new_xi)
            if abs_xi > max_x:
                max_x = abs_xi

        iterations_done = k
        if diverged:
            converged = False
            residual_inf = float("inf")
            break

        x_norm = max_x if max_x > 1e-12 else 1e-12
        rel_error = max_diff / x_norm

        if rel_error < tol:
            x_arr = np.array(x_list, dtype=float)
            residual_inf = compute_residual_inf(A_copy, x_arr, b_copy)
            if residual_inf < residual_tol:
                converged = True
                break

    elapsed = time.perf_counter() - t_start
    x = np.array(x_list, dtype=float)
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
