"""Pengujian unit untuk solver Gauss-Seidel."""

import numpy as np
import pytest

from src.solvers.gauss_seidel import gauss_seidel


def test_gs_1d_laplace_example():
    A = np.array([[2.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 2.0]])
    b = np.array([30.0, 0.0, 26.0])

    res = gauss_seidel(A, b)
    assert res.method == "gauss_seidel"
    assert res.converged is True
    assert res.iterations is not None and res.iterations > 0
    np.testing.assert_allclose(res.x, [29.0, 28.0, 27.0], atol=1e-5)
    assert res.residual_inf < 1e-8


def test_gs_2x2_first_iteration_and_convergence():
    A = np.array([[4.0, -1.0], [-1.0, 4.0]])
    b = np.array([10.0, 10.0])

    # Iterasi 1 manual: x = 10/4 = 2.5; y = (10 + 2.5)/4 = 3.125
    res_iter1 = gauss_seidel(A, b, max_iter=1)
    assert res_iter1.converged is False
    assert res_iter1.iterations == 1
    np.testing.assert_allclose(res_iter1.x, [2.5, 3.125], atol=1e-12)

    res_full = gauss_seidel(A, b)
    assert res_full.converged is True
    np.testing.assert_allclose(res_full.x, [10.0 / 3.0, 10.0 / 3.0], atol=1e-5)
    assert res_full.residual_inf < 1e-8


def test_gs_random_spd_vs_numpy():
    rng = np.random.default_rng(42)
    M = rng.normal(size=(20, 20))
    # Pastikan dominan diagonal dan SPD agar konvergen cepat & terjamin
    A = M.T @ M + 25.0 * np.eye(20)
    b = rng.normal(size=20)

    x_ref = np.linalg.solve(A, b)
    res = gauss_seidel(A, b)

    assert res.converged is True
    assert np.max(np.abs(res.x - x_ref)) < 1e-5
    assert res.residual_inf < 1e-8


def test_gs_small_max_iter_returns_not_converged():
    A = np.array([[2.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 2.0]])
    b = np.array([30.0, 0.0, 26.0])

    res = gauss_seidel(A, b, max_iter=2)
    assert res.converged is False
    assert res.iterations == 2


def test_gs_zero_diagonal_raises():
    A = np.array([[0.0, 1.0], [1.0, 2.0]])
    b = np.array([1.0, 3.0])

    with pytest.raises(ValueError, match="Diagonal"):
        gauss_seidel(A, b)


def test_gs_does_not_mutate_input():
    A = np.array([[4.0, -1.0], [-1.0, 4.0]])
    b = np.array([10.0, 10.0])
    A_orig = A.copy()
    b_orig = b.copy()

    _ = gauss_seidel(A, b)

    np.testing.assert_array_equal(A, A_orig)
    np.testing.assert_array_equal(b, b_orig)
