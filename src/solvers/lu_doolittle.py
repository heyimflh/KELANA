"""Solver faktorisasi LU Doolittle (PA = LU) buatan sendiri."""

import time

from typing import Any

import numpy as np

import config
from src.solvers.base import SolverResult, compute_residual_inf, prepare_system


def _lu_decompose_internal(
    A: np.ndarray,
    pivot: bool = True,
    pivot_eps: float = config.PIVOT_EPS,
    trace_target: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, dict[str, Any] | None]:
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

    trace_enabled = trace_target is not None
    t_idx = int(trace_target) if trace_enabled else -1
    if trace_enabled and not (0 <= t_idx < n):
        raise ValueError(f"trace_target={t_idx} di luar rentang [0, {n - 1}].")
    milestones = {0, 1, t_idx, n - 1} if trace_enabled else set()
    fact_steps: list[dict[str, Any]] = []

    for k in range(n):
        p_row = k
        swapped = False
        if pivot and k < n - 1:
            rel_idx = int(np.argmax(np.abs(A_arr[k:, k])))
            p_row = k + rel_idx
            if p_row != k:
                # Tukar seluruh baris termasuk pengali L yang sudah tersimpan di kolom < k
                A_arr[[k, p_row], :] = A_arr[[p_row, k], :]
                perm[k], perm[p_row] = perm[p_row], perm[k]
                pivot_swaps += 1
                swapped = True

        diag_val = A_arr[k, k]
        if abs(diag_val) < pivot_eps:
            raise ValueError(
                f"Matriks singular pada faktorisasi LU langkah {k}: "
                f"|pivot| = {abs(diag_val):.3e} < {pivot_eps:.1e}"
            )

        l_count = 0
        sample_l: dict[str, Any] | None = None
        if k < n - 1:
            nz_rows = np.flatnonzero(A_arr[k + 1 :, k]) + (k + 1)
            l_count = int(nz_rows.size)
            if nz_rows.size > 0:
                if trace_enabled and k in milestones:
                    r0 = int(nz_rows[0])
                    sample_l = {
                        "row": r0,
                        "a_rk": float(A_arr[r0, k]),
                        "l_rk": float(A_arr[r0, k] / diag_val),
                    }
                A_arr[nz_rows, k] /= diag_val
                nz_cols = np.flatnonzero(A_arr[k, k + 1 :]) + (k + 1)
                if nz_cols.size > 0:
                    A_arr[nz_rows[:, None], nz_cols] -= np.outer(
                        A_arr[nz_rows, k], A_arr[k, nz_cols]
                    )

        if trace_enabled and k in milestones:
            u_nnz = int(np.count_nonzero(A_arr[k, k:]))
            fact_steps.append(
                {
                    "k": k,
                    "p_row": p_row,
                    "swapped": swapped,
                    "u_kk": float(diag_val),
                    "u_row_nnz": u_nnz,
                    "l_mults_count": l_count,
                    "sample_l": sample_l,
                }
            )

    L = np.tril(A_arr, k=-1) + np.eye(n, dtype=float)
    U = np.triu(A_arr)
    P = np.eye(n, dtype=float)[perm]

    fact_trace: dict[str, Any] | None = None
    if trace_enabled:
        fact_trace = {
            "n": n,
            "target_idx": t_idx,
            "pivot_swaps": pivot_swaps,
            "fact_steps": fact_steps,
            "pa_minus_lu_inf": float(np.max(np.abs(np.dot(P, A) - np.dot(L, U)))),
        }
    return L, U, P, pivot_swaps, fact_trace


def lu_decomposition(
    A: np.ndarray,
    pivot: bool = True,
    pivot_eps: float = config.PIVOT_EPS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Menghitung faktorisasi PA = LU menggunakan metode Doolittle (diag(L) = 1)."""
    L, U, P, _, _ = _lu_decompose_internal(A, pivot=pivot, pivot_eps=pivot_eps)
    return L, U, P


def forward_substitution(
    L: np.ndarray,
    b: np.ndarray,
    pivot_eps: float = config.PIVOT_EPS,
    trace_target: int | None = None,
) -> np.ndarray | tuple[np.ndarray, list[dict[str, Any]]]:
    """Menyelesaikan L·y = b untuk matriks segitiga bawah L."""
    L_arr, b_arr = prepare_system(L, b)
    n = L_arr.shape[0]
    y = np.zeros(n, dtype=float)

    trace_enabled = trace_target is not None
    milestones = {0, 1, int(trace_target), n - 1} if trace_enabled else set()
    steps: list[dict[str, Any]] = []

    for i in range(n):
        if abs(L_arr[i, i]) < pivot_eps:
            raise ValueError(f"Diagonal L nol pada baris {i}.")
        head_sum = float(np.dot(L_arr[i, :i], y[:i])) if i > 0 else 0.0
        y[i] = (b_arr[i] - head_sum) / L_arr[i, i]
        if trace_enabled and i in milestones:
            nz_head = np.flatnonzero(L_arr[i, :i]) if i > 0 else np.array([], dtype=int)
            steps.append(
                {
                    "i": i,
                    "pb_i": float(b_arr[i]),
                    "head_sum": head_sum,
                    "l_diag": float(L_arr[i, i]),
                    "y_i": float(y[i]),
                    "head_terms_count": int(nz_head.size),
                    "head_terms_sample": [
                        (int(c), float(L_arr[i, c]), float(y[c])) for c in nz_head[:4]
                    ],
                }
            )

    if trace_enabled:
        return y, steps
    return y


def backward_substitution(
    U: np.ndarray,
    y: np.ndarray,
    pivot_eps: float = config.PIVOT_EPS,
    trace_target: int | None = None,
) -> np.ndarray | tuple[np.ndarray, list[dict[str, Any]]]:
    """Menyelesaikan U·x = y untuk matriks segitiga atas U."""
    U_arr, y_arr = prepare_system(U, y)
    n = U_arr.shape[0]
    x = np.zeros(n, dtype=float)

    trace_enabled = trace_target is not None
    milestones = {n - 1, max(0, n - 2), int(trace_target), 0} if trace_enabled else set()
    steps: list[dict[str, Any]] = []

    for i in range(n - 1, -1, -1):
        if abs(U_arr[i, i]) < pivot_eps:
            raise ValueError(f"Diagonal U nol pada baris {i}.")
        tail_sum = float(np.dot(U_arr[i, i + 1 :], x[i + 1 :])) if i + 1 < n else 0.0
        x[i] = (y_arr[i] - tail_sum) / U_arr[i, i]
        if trace_enabled and i in milestones:
            nz_tail = np.flatnonzero(U_arr[i, i + 1 :]) + (i + 1) if i + 1 < n else np.array([], dtype=int)
            steps.append(
                {
                    "i": i,
                    "y_i": float(y_arr[i]),
                    "tail_sum": tail_sum,
                    "u_diag": float(U_arr[i, i]),
                    "x_i": float(x[i]),
                    "tail_terms_count": int(nz_tail.size),
                    "tail_terms_sample": [
                        (int(c), float(U_arr[i, c]), float(x[c])) for c in nz_tail[:4]
                    ],
                }
            )

    if trace_enabled:
        return x, steps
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
    trace_target: int | None = None,
) -> SolverResult:
    """Menyelesaikan A·x = b menggunakan faktorisasi LU Doolittle dengan pivoting."""
    A_copy, b_copy = prepare_system(A, b)

    t_fact_start = time.perf_counter()
    L, U, P, pivot_swaps, fact_trace = _lu_decompose_internal(
        A_copy, pivot=pivot, pivot_eps=pivot_eps, trace_target=trace_target
    )
    fact_time = time.perf_counter() - t_fact_start

    t_sub_start = time.perf_counter()
    pb = np.dot(P, b_copy)
    if trace_target is not None:
        y, fwd_steps = forward_substitution(L, pb, pivot_eps=pivot_eps, trace_target=trace_target)
        x, bwd_steps = backward_substitution(U, y, pivot_eps=pivot_eps, trace_target=trace_target)
    else:
        y = forward_substitution(L, pb, pivot_eps=pivot_eps)
        x = backward_substitution(U, y, pivot_eps=pivot_eps)
        fwd_steps = []
        bwd_steps = []
    sub_time = time.perf_counter() - t_sub_start

    residual_inf = compute_residual_inf(A, x, b)
    meta: dict[str, Any] = {
        "factorization_time_s": fact_time,
        "substitution_time_s": sub_time,
        "pivot_enabled": pivot,
        "pivot_swaps": pivot_swaps,
        "reused_factors": False,
    }
    if trace_target is not None and fact_trace is not None:
        meta["trace"] = {
            **fact_trace,
            "forward_sub_steps": fwd_steps,
            "backward_sub_steps": bwd_steps,
        }

    return SolverResult(
        x=x,
        method="lu",
        time_s=fact_time + sub_time,
        iterations=None,
        converged=True,
        residual_inf=residual_inf,
        meta=meta,
    )
