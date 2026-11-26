"""Kontrak dasar dan utilitas bersama untuk solver SPL KELANA."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class SolverResult:
    """Hasil standar dari setiap solver sistem persamaan linear A·x = b."""

    x: np.ndarray
    method: str
    time_s: float
    iterations: int | None
    converged: bool
    residual_inf: float
    meta: dict[str, Any] = field(default_factory=dict)


def inf_norm(vec: np.ndarray) -> float:
    """Menghitung norma tak-hingga (nilai absolut maksimum) suatu vektor."""
    if vec.size == 0:
        return 0.0
    return float(np.max(np.abs(vec)))


def prepare_system(A: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Memvalidasi dan menyalin matriks A serta vektor b agar input asli tidak berubah."""
    A_arr = np.array(A, dtype=float, copy=True)
    b_arr = np.array(b, dtype=float, copy=True)

    if A_arr.ndim != 2:
        raise ValueError(f"Matriks A harus berdimensi 2, diterima {A_arr.ndim}D.")
    n_rows, n_cols = A_arr.shape
    if n_rows == 0 or n_rows != n_cols:
        raise ValueError(
            f"Matriks A harus bujur sangkar tak-kosong, diterima bentuk {A_arr.shape}."
        )
    if b_arr.ndim != 1 or b_arr.shape[0] != n_rows:
        raise ValueError(
            f"Vektor b harus 1D dengan panjang {n_rows}, diterima bentuk {b_arr.shape}."
        )
    if not np.all(np.isfinite(A_arr)) or not np.all(np.isfinite(b_arr)):
        raise ValueError("Matriks A dan vektor b tidak boleh mengandung NaN atau Inf.")

    return A_arr, b_arr


def compute_residual_inf(A: np.ndarray, x: np.ndarray, b: np.ndarray) -> float:
    """Menghitung norma tak-hingga residual ||A·x - b||_inf tanpa mengubah input."""
    residual = np.dot(A, x) - b
    return inf_norm(residual)
