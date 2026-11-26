"""Solver faktorisasi LU Doolittle (PA = LU) buatan sendiri."""

import time

import numpy as np

import config
from src.solvers.base import SolverResult, compute_residual_inf, prepare_system


def _lu_decompose_internal(
    A: np.ndarray,
    pivot: bool = True,
    pivot_eps: float = config.PIVOT_EPS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Memfaktorkan P·A = L·U dengan diag(L) = 1 dan mengembalikan jumlah pertukaran."""
    A_arr = np.array(A, dtype=float, copy=True)
    if A_arr.ndim != 2 or A_arr.shape[0] == 0 or A_arr.shape[0] != A_arr.shape[1]:
        raise ValueError(
            f"Matriks A harus bujur sangkar tak-kosong, diterima bentuk {A_arr.shape}."
        )
    if not np.all(np.isfinite(A_arr)):
        raise ValueError("Matriks A tidak boleh mengandung NaN atau Inf.")

    n = A_arr.shape[0]
    perm = np.arange(n, dtype=int)
    pivot_swaps = 0

    for k in range(n):
        if pivot and k < n - 1:
            rel_idx = int(np.argmax(np.abs(A_arr[k:, k])))
            p_row = k + rel_idx
            if p_row != k:
                # Tukar seluruh baris termasuk pengali L yang sudah tersimpan di kolom < k
                A_arr[[k, p_row], :] = A_arr[[p_row, k], :]
                perm[k], perm[p_row] = perm[p_row], perm[k]
                pivot_swaps += 1

        diag_val = A_arr[k, k]
        if abs(diag_val) < pivot_eps:
            raise ValueError(
                f"Matriks singular pada faktorisasi LU langkah {k}: "
                f"|pivot| = {abs(diag_val):.3e} < {pivot_eps:.1e}"
            )

        if k < n - 1:
            nz_rows = np.flatnonzero(A_arr[k + 1 :, k]) + (k + 1)
            if nz_rows.size > 0:
                A_arr[nz_rows, k] /= diag_val
                nz_cols = np.flatnonzero(A_arr[k, k + 1 :]) + (k + 1)
                if nz_cols.size > 0:
                    A_arr[nz_rows[:, None], nz_cols] -= np.outer(
                        A_arr[nz_rows, k], A_arr[k, nz_cols]
                    )

    L = np.tril(A_arr, k=-1) + np.eye(n, dtype=float)
    U = np.triu(A_arr)
    P = np.eye(n, dtype=float)[perm]
    return L, U, P, pivot_swaps


def lu_decomposition(
    A: np.ndarray,
    pivot: bool = True,
    pivot_eps: float = config.PIVOT_EPS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Menghitung faktorisasi PA = LU menggunakan metode Doolittle (diag(L) = 1)."""
    L, U, P, _ = _lu_decompose_internal(A, pivot=pivot, pivot_eps=pivot_eps)
    return L, U, P


def forward_substitution(
    L: np.ndarray,
    b: np.ndarray,
    pivot_eps: float = config.PIVOT_EPS,
) -> np.ndarray:
    """Menyelesaikan L·y = b untuk matriks segitiga bawah L."""
    L_arr, b_arr = prepare_system(L, b)
    n = L_arr.shape[0]
    y = np.zeros(n, dtype=float)

    for i in range(n):
        if abs(L_arr[i, i]) < pivot_eps:
            raise ValueError(f"Diagonal L nol pada baris {i}.")
        head_sum = float(np.dot(L_arr[i, :i], y[:i])) if i > 0 else 0.0
        y[i] = (b_arr[i] - head_sum) / L_arr[i, i]

    return y


def backward_substitution(
    U: np.ndarray,
    y: np.ndarray,
    pivot_eps: float = config.PIVOT_EPS,
) -> np.ndarray:
    """Menyelesaikan U·x = y untuk matriks segitiga atas U."""
    U_arr, y_arr = prepare_system(U, y)
    n = U_arr.shape[0]
    x = np.zeros(n, dtype=float)

    for i in range(n - 1, -1, -1):
        if abs(U_arr[i, i]) < pivot_eps:
            raise ValueError(f"Diagonal U nol pada baris {i}.")
        tail_sum = float(np.dot(U_arr[i, i + 1 :], x[i + 1 :])) if i + 1 < n else 0.0
        x[i] = (y_arr[i] - tail_sum) / U_arr[i, i]

    return x


def solve_with_lu(
    L: np.ndarray,
    U: np.ndarray,
    P: np.ndarray,
    b: np.ndarray,
    A_orig: np.ndarray | None = None,
    pivot_eps: float = config.PIVOT_EPS,
) -> SolverResult:
    """Menyelesaikan A·x = b menggunakan faktor L, U, P yang sudah dihitung."""
    b_arr = np.array(b, dtype=float, copy=True)
    t_sub_start = time.perf_counter()
    pb = np.dot(P, b_arr)
    y = forward_substitution(L, pb, pivot_eps=pivot_eps)
    x = backward_substitution(U, y, pivot_eps=pivot_eps)
    sub_time = time.perf_counter() - t_sub_start

    if A_orig is not None:
        residual_inf = compute_residual_inf(A_orig, x, b_arr)
    else:
        # PA = LU -> PAx - Pb = L(Ux) - Pb
        residual_inf = compute_residual_inf(np.dot(L, U), x, pb)

    return SolverResult(
        x=x,
        method="lu",
        time_s=sub_time,
        iterations=None,
        converged=True,
        residual_inf=residual_inf,
        meta={
            "factorization_time_s": 0.0,
            "substitution_time_s": sub_time,
            "reused_factors": True,
        },
    )


def lu_doolittle(
    A: np.ndarray,
    b: np.ndarray,
    pivot: bool = True,
    pivot_eps: float = config.PIVOT_EPS,
) -> SolverResult:
    """Menyelesaikan A·x = b menggunakan faktorisasi LU Doolittle dengan pivoting."""
    A_copy, b_copy = prepare_system(A, b)

    t_fact_start = time.perf_counter()
    L, U, P, pivot_swaps = _lu_decompose_internal(
        A_copy, pivot=pivot, pivot_eps=pivot_eps
    )
    fact_time = time.perf_counter() - t_fact_start

    t_sub_start = time.perf_counter()
    pb = np.dot(P, b_copy)
    y = forward_substitution(L, pb, pivot_eps=pivot_eps)
    x = backward_substitution(U, y, pivot_eps=pivot_eps)
    sub_time = time.perf_counter() - t_sub_start

    residual_inf = compute_residual_inf(A, x, b)

    return SolverResult(
        x=x,
        method="lu",
        time_s=fact_time + sub_time,
        iterations=None,
        converged=True,
        residual_inf=residual_inf,
        meta={
            "factorization_time_s": fact_time,
            "substitution_time_s": sub_time,
            "pivot_enabled": pivot,
            "pivot_swaps": pivot_swaps,
            "reused_factors": False,
        },
    )
