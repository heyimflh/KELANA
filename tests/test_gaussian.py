"""Pengujian unit untuk solver Eliminasi Gauss."""

import numpy as np
import pytest

from src.solvers.gaussian import gaussian_elimination


def test_gauss_1d_laplace_example():
    A = np.array([[2.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 2.0]])
    b = np.array([30.0, 0.0, 26.0])

    res = gaussian_elimination(A, b)
    assert res.method == "gauss"
    assert res.iterations is None
    assert res.converged is True
    np.testing.assert_allclose(res.x, [29.0, 28.0, 27.0], atol=1e-12)
    assert res.residual_inf < 1e-12


def test_gauss_2x2_exact():
    A = np.array([[4.0, -1.0], [-1.0, 4.0]])
    b = np.array([10.0, 10.0])

    res = gaussian_elimination(A, b)
    expected = np.array([10.0 / 3.0, 10.0 / 3.0])
    np.testing.assert_allclose(res.x, expected, atol=1e-12)
    assert res.residual_inf < 1e-12


def test_gauss_random_spd_vs_numpy():
    rng = np.random.default_rng(42)
    M = rng.normal(size=(25, 25))
    A = M.T @ M + 5.0 * np.eye(25)
    b = rng.normal(size=25)

    x_ref = np.linalg.solve(A, b)
    res = gaussian_elimination(A, b)

    assert np.max(np.abs(res.x - x_ref)) < 1e-9
    assert res.residual_inf < 1e-9


def test_gauss_requires_pivoting():
    A = np.array([[0.0, 2.0, 1.0], [1.0, -2.0, -3.0], [-1.0, 1.0, 2.0]])
    b = np.array([-8.0, 0.0, 3.0])

    x_ref = np.linalg.solve(A, b)
    res = gaussian_elimination(A, b, pivot=True)

    np.testing.assert_allclose(res.x, x_ref, atol=1e-12)
    assert res.meta["pivot_swaps"] >= 1
    assert res.residual_inf < 1e-12

    with pytest.raises(ValueError, match="singular"):
        gaussian_elimination(A, b, pivot=False)


def test_gauss_singular_matrix_raises():
    A = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [1.0, 1.0, 1.0]])
    b = np.array([6.0, 12.0, 3.0])

    with pytest.raises(ValueError, match="singular"):
        gaussian_elimination(A, b)


def test_gauss_does_not_mutate_input():
    A = np.array([[0.0, 3.0, 1.0], [2.0, 1.0, -1.0], [1.0, -1.0, 2.0]])
    b = np.array([7.0, 1.0, 5.0])
    A_orig = A.copy()
    b_orig = b.copy()

    _ = gaussian_elimination(A, b)

    np.testing.assert_array_equal(A, A_orig)
    np.testing.assert_array_equal(b, b_orig)
