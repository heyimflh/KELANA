"""Pengujian unit untuk model Laplace (1D, kanonik 2D, dan regional)."""

import numpy as np
import pytest

from src.laplace_model import build_linear_system_1d, run_laplace_1d_comparison


def test_build_1d_tridiagonal_and_rhs():
    A, b = build_linear_system_1d(30.0, 26.0, 3)
    expected_A = np.array(
        [
            [2.0, -1.0, 0.0],
            [-1.0, 2.0, -1.0],
            [0.0, -1.0, 2.0],
        ]
    )
    np.testing.assert_array_equal(A, expected_A)
    np.testing.assert_array_equal(b, [30.0, 0.0, 26.0])


def test_build_1d_single_interior_point():
    A, b = build_linear_system_1d(30.0, 20.0, 1)
    np.testing.assert_array_equal(A, [[2.0]])
    np.testing.assert_array_equal(b, [50.0])


def test_build_1d_invalid_m():
    with pytest.raises(ValueError):
        build_linear_system_1d(30.0, 26.0, 0)


def test_run_laplace_1d_comparison_three_solvers():
    report = run_laplace_1d_comparison(30.0, 26.0, 3, repeats=3)
    np.testing.assert_allclose(report["x_analytic"], [29.0, 28.0, 27.0], atol=1e-12)
    np.testing.assert_allclose(report["x_ref"], [29.0, 28.0, 27.0], atol=1e-12)
    for item in report["methods"]:
        res = item["result"]
        assert res.converged is True
        np.testing.assert_allclose(res.x, [29.0, 28.0, 27.0], atol=1e-5)
        if item["method"] in ("gauss", "lu"):
            assert item["Ea"] < 1e-9
            assert res.residual_inf < 1e-9
        else:
            assert item["Ea"] < 1e-5
            assert res.residual_inf < 1e-8
