"""Pengujian unit untuk solver LU Doolittle."""

import numpy as np
import pytest

from src.solvers.lu_doolittle import (
    backward_substitution,
    forward_substitution,
    lu_decomposition,
    lu_doolittle,
    solve_with_lu,
)


def test_lu_1d_laplace_example():
    A = np.array([[2.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 2.0]])
    b = np.array([30.0, 0.0, 26.0])

    res = lu_doolittle(A, b)
    assert res.method == "lu"
    assert res.iterations is None
    assert res.converged is True
    np.testing.assert_allclose(res.x, [29.0, 28.0, 27.0], atol=1e-12)
    assert res.residual_inf < 1e-12
    assert "factorization_time_s" in res.meta
    assert "substitution_time_s" in res.meta


def test_lu_2x2_exact():
    A = np.array([[4.0, -1.0], [-1.0, 4.0]])
    b = np.array([10.0, 10.0])

    res = lu_doolittle(A, b)
    np.testing.assert_allclose(res.x, [10.0 / 3.0, 10.0 / 3.0], atol=1e-12)
    assert res.residual_inf < 1e-12


def test_lu_pa_equals_lu_and_unit_diagonal():
    rng = np.random.default_rng(123)
    A = rng.normal(size=(15, 15))
    A[0, 0] = 0.0  # Memaksa terjadinya pivoting baris

    L, U, P = lu_decomposition(A)

    np.testing.assert_allclose(np.diag(L), np.ones(15), atol=1e-12)
    np.testing.assert_allclose(L, np.tril(L), atol=1e-12)
    np.testing.assert_allclose(U, np.triu(U), atol=1e-12)
    assert np.max(np.abs(L @ U - P @ A)) < 1e-10


def test_lu_random_spd_vs_numpy():
    rng = np.random.default_rng(42)
    M = rng.normal(size=(25, 25))
    A = M.T @ M + 5.0 * np.eye(25)
    b = rng.normal(size=25)

    x_ref = np.linalg.solve(A, b)
    res = lu_doolittle(A, b)

    assert np.max(np.abs(res.x - x_ref)) < 1e-9
    assert res.residual_inf < 1e-9


def test_lu_requires_pivoting():
    A = np.array([[0.0, 2.0, 1.0], [1.0, -2.0, -3.0], [-1.0, 1.0, 2.0]])
    b = np.array([-8.0, 0.0, 3.0])

    x_ref = np.linalg.solve(A, b)
    res = lu_doolittle(A, b, pivot=True)
    np.testing.assert_allclose(res.x, x_ref, atol=1e-12)
    assert res.meta["pivot_swaps"] >= 1

    with pytest.raises(ValueError, match="singular"):
        lu_doolittle(A, b, pivot=False)


def test_lu_singular_raises():
    A = np.array([[1.0, 2.0], [2.0, 4.0]])
    b = np.array([3.0, 6.0])

    with pytest.raises(ValueError, match="singular"):
        lu_doolittle(A, b)


def test_lu_reuse_for_multiple_rhs():
    rng = np.random.default_rng(7)
    A = rng.normal(size=(10, 10)) + 4.0 * np.eye(10)
    L, U, P = lu_decomposition(A)

    for _ in range(4):
        b = rng.normal(size=10)
        res = solve_with_lu(L, U, P, b, A_orig=A)
        x_ref = np.linalg.solve(A, b)
        assert np.max(np.abs(res.x - x_ref)) < 1e-9
        assert res.meta["reused_factors"] is True
        assert res.residual_inf < 1e-9


def test_forward_and_backward_substitution():
    L = np.array([[1.0, 0.0, 0.0], [2.0, 1.0, 0.0], [-1.0, 3.0, 1.0]])
    U = np.array([[4.0, -1.0, 2.0], [0.0, 5.0, -2.0], [0.0, 0.0, 3.0]])
    x_true = np.array([1.0, -2.0, 3.0])
    b = (L @ U) @ x_true

    y = forward_substitution(L, b)
    x = backward_substitution(U, y)
    np.testing.assert_allclose(x, x_true, atol=1e-12)


def test_lu_does_not_mutate_input():
    A = np.array([[0.0, 3.0, 1.0], [2.0, 1.0, -1.0], [1.0, -1.0, 2.0]])
    b = np.array([7.0, 1.0, 5.0])
    A_orig = A.copy()
    b_orig = b.copy()

    _ = lu_doolittle(A, b)

    np.testing.assert_array_equal(A, A_orig)
    np.testing.assert_array_equal(b, b_orig)
