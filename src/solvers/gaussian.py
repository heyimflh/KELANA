"""Solver Eliminasi Gauss buatan sendiri dengan partial pivoting."""

import time

from typing import Any

import numpy as np

import config
from src.solvers.base import SolverResult, compute_residual_inf, prepare_system


def gaussian_elimination(
    A: np.ndarray,
    b: np.ndarray,
    pivot: bool = True,
    pivot_eps: float = config.PIVOT_EPS,
    trace_target: int | None = None,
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
    trace_target : int | None, optional
        Indeks variabel (0..n-1) untuk merekam jejak langkah penyelesaian tanpa memengaruhi mode standar.

    Returns
    -------
    SolverResult
        Hasil solusi beserta waktu solve dan residual ||Ax - b||_inf.
    """
    U, rhs = prepare_system(A, b)
    n = U.shape[0]
    pivot_swaps = 0

    trace_enabled = trace_target is not None
    t_idx = int(trace_target) if trace_enabled else -1
    if trace_enabled and not (0 <= t_idx < n):
        raise ValueError(f"trace_target={t_idx} di luar rentang [0, {n - 1}].")

    forward_milestones = (
        {0, 1, t_idx, max(0, n - 2)} if trace_enabled and n > 1 else ({0} if trace_enabled else set())
    )
    backward_milestones = (
        {n - 1, max(0, n - 2), t_idx, 0} if trace_enabled else set()
    )
    forward_steps: list[dict[str, Any]] = []
    backward_steps: list[dict[str, Any]] = []
    total_eliminations = 0
    row_origin = list(range(n)) if trace_enabled else []

    init_info: dict[str, Any] | None = None
    if trace_enabled:
        init_info = {
            "n": n,
            "b_norm_inf": float(np.max(np.abs(rhs))),
            "target_idx": t_idx,
            "target_diag": float(U[t_idx, t_idx]),
            "target_rhs": float(rhs[t_idx]),
            "target_nnz": int(np.count_nonzero(U[t_idx])),
        }

    t_start = time.perf_counter()

    # Eliminasi maju ke bentuk segitiga atas
    for k in range(n - 1):
        p_row = k
        swapped = False
        if pivot:
            rel_idx = int(np.argmax(np.abs(U[k:, k])))
            p_row = k + rel_idx
            if p_row != k:
                U[[k, p_row], k:] = U[[p_row, k], k:]
                rhs[k], rhs[p_row] = rhs[p_row], rhs[k]
                pivot_swaps += 1
                swapped = True
                if trace_enabled:
                    row_origin[k], row_origin[p_row] = row_origin[p_row], row_origin[k]

        diag_val = U[k, k]
        if abs(diag_val) < pivot_eps:
            raise ValueError(
                f"Matriks singular pada langkah {k}: |pivot| = {abs(diag_val):.3e} < {pivot_eps:.1e}"
            )

        factors = U[k + 1 :, k] / diag_val
        nz_rows = np.flatnonzero(factors) + (k + 1)

        sample_elim: dict[str, Any] | None = None
        if trace_enabled:
            total_eliminations += int(nz_rows.size)
            if k in forward_milestones and nz_rows.size > 0:
                r0 = int(nz_rows[0])
                sample_elim = {
                    "row": r0,
                    "a_rk_before": float(U[r0, k]),
                    "factor": float(factors[r0 - (k + 1)]),
                    "rhs_before": float(rhs[r0]),
                }

        if nz_rows.size > 0:
            nz_factors = factors[nz_rows - (k + 1)]
            nz_cols = np.flatnonzero(U[k, k + 1 :]) + (k + 1)
            if nz_cols.size > 0:
                U[nz_rows[:, None], nz_cols] -= np.outer(nz_factors, U[k, nz_cols])
            U[nz_rows, k] = 0.0
            if rhs[k] != 0.0:
                rhs[nz_rows] -= nz_factors * rhs[k]

        if trace_enabled and k in forward_milestones:
            if sample_elim is not None:
                sample_elim["rhs_after"] = float(rhs[sample_elim["row"]])
            forward_steps.append(
                {
                    "k": k,
                    "p_row": p_row,
                    "swapped": swapped,
                    "pivot_val": float(diag_val),
                    "rhs_k": float(rhs[k]),
                    "eliminated_count": int(nz_rows.size),
                    "sample_elim": sample_elim,
                }
            )

    if abs(U[n - 1, n - 1]) < pivot_eps:
        raise ValueError(
            f"Matriks singular pada baris terakhir: |pivot| = {abs(U[n - 1, n - 1]):.3e} < {pivot_eps:.1e}"
        )

    upper_target_info: dict[str, Any] | None = None
    if trace_enabled:
        upper_nz = np.flatnonzero(U[t_idx, t_idx + 1 :]) + (t_idx + 1) if t_idx + 1 < n else np.array([], dtype=int)
        upper_target_info = {
            "last_pivot": float(U[n - 1, n - 1]),
            "last_rhs": float(rhs[n - 1]),
            "target_upper_diag": float(U[t_idx, t_idx]),
            "target_upper_rhs": float(rhs[t_idx]),
            "target_upper_nnz": int(upper_nz.size),
            "target_upper_cols": [
                (int(c), float(U[t_idx, c])) for c in upper_nz[:4]
            ],
            "target_row_origin": int(row_origin[t_idx]),
        }

    # Substitusi mundur
    x = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        tail_sum = float(np.dot(U[i, i + 1 :], x[i + 1 :])) if i + 1 < n else 0.0
        x[i] = (rhs[i] - tail_sum) / U[i, i]
        if trace_enabled and i in backward_milestones:
            nz_tail = np.flatnonzero(U[i, i + 1 :]) + (i + 1) if i + 1 < n else np.array([], dtype=int)
            backward_steps.append(
                {
                    "i": i,
                    "rhs_i": float(rhs[i]),
                    "tail_sum": tail_sum,
                    "diag": float(U[i, i]),
                    "x_i": float(x[i]),
                    "tail_terms_count": int(nz_tail.size),
                    "tail_terms_sample": [
                        (int(c), float(U[i, c]), float(x[c])) for c in nz_tail[:4]
                    ],
                }
            )

    elapsed = time.perf_counter() - t_start
    residual_inf = compute_residual_inf(A, x, b)

    meta: dict[str, Any] = {
        "pivot_enabled": pivot,
        "pivot_swaps": pivot_swaps,
    }
    if trace_enabled:
        meta["trace"] = {
            "init": init_info,
            "forward_steps": forward_steps,
            "total_eliminations": total_eliminations,
            "pivot_swaps": pivot_swaps,
            "upper": upper_target_info,
            "backward_steps": backward_steps,
        }

    return SolverResult(
        x=x,
        method="gauss",
        time_s=elapsed,
        iterations=None,
        converged=True,
        residual_inf=residual_inf,
        meta=meta,
    )
