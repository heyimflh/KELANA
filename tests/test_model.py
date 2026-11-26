"""Pengujian unit untuk model Laplace (1D, kanonik 2D, dan regional)."""

import numpy as np
import pytest

from src.boundary_conditions import (
    apply_idw_boundary,
    apply_synthetic_boundary,
    evaluate_synthetic_field,
)
from src.grid_generator import (
    NODE_BOUNDARY,
    NODE_UNKNOWN,
    build_canonical_grid,
    build_index_map,
)
from src.laplace_model import (
    build_canonical_system,
    build_linear_system_1d,
    map_solution_to_grid,
    matrix_diagnostics,
    run_laplace_1d_comparison,
)
from src.solvers import gauss_seidel, gaussian_elimination, lu_doolittle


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


def test_canonical_index_map_bijection_and_unknown_count():
    for N in (3, 5, 7, 10):
        grid = build_canonical_grid(N)
        index_map, inverse_map = build_index_map(grid.status, NODE_UNKNOWN)
        expected_unknowns = (N - 2) ** 2
        assert len(index_map) == expected_unknowns
        assert len(inverse_map) == expected_unknowns
        for coord, idx in index_map.items():
            assert inverse_map[idx] == coord
            assert grid.status[coord] == NODE_UNKNOWN


def test_canonical_5x5_matrix_pattern_exact():
    grid = build_canonical_grid(5)
    grid, _ = apply_synthetic_boundary(grid, mode="constant", params={"c": 25.0})
    A, b, index_map, _ = build_canonical_system(grid)

    assert A.shape == (9, 9)
    assert b.shape == (9,)
    # Pola Laplacian 2D kanonik 5x5 -> 9x9: diagonal 4, tetangga 4-arah -1
    expected_A = np.zeros((9, 9), dtype=float)
    for r in range(3):
        for c in range(3):
            k = r * 3 + c
            expected_A[k, k] = 4.0
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < 3 and 0 <= nc < 3:
                    expected_A[k, nr * 3 + nc] = -1.0
    np.testing.assert_array_equal(A, expected_A)
    # Sudut interior punya 2 batas -> 50, sisi punya 1 batas -> 25, pusat -> 0
    np.testing.assert_array_equal(b, [50.0, 25.0, 50.0, 25.0, 0.0, 25.0, 50.0, 25.0, 50.0])


@pytest.mark.parametrize("N", [3, 5, 7, 10])
@pytest.mark.parametrize(
    "mode,params",
    [
        ("constant", {"c": 27.5}),
        ("linear", {"a": 25.0, "bx": 3.0, "cy": -2.0}),
        ("harmonic", {"scale": 1.0, "offset": 28.0}),
    ],
)
def test_canonical_analytic_solutions_all_three_solvers(N, mode, params):
    grid = build_canonical_grid(N, domain_length=1.0)
    grid, _ = apply_synthetic_boundary(grid, mode=mode, params=params)
    A, b, index_map, inverse_map = build_canonical_system(grid)

    diag = matrix_diagnostics(A, b)
    assert diag["is_symmetric"] is True
    assert diag["all_diagonal_positive"] is True
    assert diag["weakly_diagonally_dominant"] is True
    assert diag["num_components"] == 1
    assert diag["components_without_dirichlet"] == []

    x_ref = np.linalg.solve(A, b)
    x_expected = np.array(
        [
            evaluate_synthetic_field(
                grid.X[i, j], grid.Y[i, j], mode=mode, params=params
            )
            for k in range(len(inverse_map))
            for i, j in [inverse_map[k]]
        ],
        dtype=float,
    )
    np.testing.assert_allclose(x_ref, x_expected, atol=1e-11)

    res_gauss = gaussian_elimination(A, b)
    res_lu = lu_doolittle(A, b)
    res_gs = gauss_seidel(A, b)

    assert np.max(np.abs(res_gauss.x - x_expected)) < 1e-11
    assert np.max(np.abs(res_lu.x - x_expected)) < 1e-11
    assert res_gs.converged is True
    assert np.max(np.abs(res_gs.x - x_ref)) < 1e-5

    solved_grid = map_solution_to_grid(grid, res_gauss.x, inverse_map)
    assert np.all(np.isfinite(solved_grid.values))
    for k, (i, j) in inverse_map.items():
        assert solved_grid.values[i, j] == pytest.approx(res_gauss.x[k])


def test_canonical_idw_boundary():
    grid = build_canonical_grid(5, domain_length=10.0)
    pts_x = np.array([0.0, 10.0, 0.0, 10.0])
    pts_y = np.array([0.0, 0.0, 10.0, 10.0])
    pts_t = np.array([26.0, 28.0, 30.0, 32.0])

    grid, meta = apply_idw_boundary(grid, pts_x, pts_y, pts_t)
    assert meta["bc_type"] == "idw"
    assert np.all(np.isfinite(grid.values[grid.status == NODE_BOUNDARY]))

    A, b, _, _ = build_canonical_system(grid)
    res_gauss = gaussian_elimination(A, b)
    assert res_gauss.residual_inf < 1e-11
    assert 26.0 <= np.min(res_gauss.x) <= np.max(res_gauss.x) <= 32.0
