"""Pembentukan sistem persamaan linear Laplace 1D dan 2D (kanonik & regional)."""

from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

import config
from src.anchors import assign_regional_anchors
from src.data_processor import process_snapshot, select_scenario_time
from src.grid_generator import (
    Grid2D,
    NODE_ANCHOR,
    NODE_BOUNDARY,
    NODE_OUTSIDE,
    NODE_UNKNOWN,
    build_index_map,
    build_regional_grid,
    load_kebumen_polygons,
)
from src.solvers import (
    SolverResult,
    gauss_seidel,
    gaussian_elimination,
    lu_doolittle,
)
from src.visualization import plot_kebumen_contour


def build_linear_system_1d(
    T_left: float,
    T_right: float,
    m: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Membangun matriks tridiagonal A dan vektor b untuk kasus Laplace 1D."""
    if not isinstance(m, (int, np.integer)) or isinstance(m, bool) or m < 1:
        raise ValueError(f"Jumlah titik interior m harus bilangan bulat >= 1, diterima {m!r}.")
    if not (np.isfinite(T_left) and np.isfinite(T_right)):
        raise ValueError("Nilai batas T_left dan T_right harus berhingga.")

    m_int = int(m)
    A = np.zeros((m_int, m_int), dtype=float)
    np.fill_diagonal(A, 2.0)
    if m_int > 1:
        idx = np.arange(m_int - 1)
        A[idx, idx + 1] = -1.0
        A[idx + 1, idx] = -1.0

    b = np.zeros(m_int, dtype=float)
    b[0] += float(T_left)
    b[m_int - 1] += float(T_right)
    return A, b


def build_canonical_system(
    grid: Grid2D,
) -> tuple[np.ndarray, np.ndarray, dict[tuple[int, int], int], dict[int, tuple[int, int]]]:
    """Membangun A, b, index_map, inverse_map untuk model Laplace 2D kanonik."""
    boundary_mask = grid.status == NODE_BOUNDARY
    if not np.all(np.isfinite(grid.values[boundary_mask])):
        raise ValueError("Semua simpul BOUNDARY harus memiliki nilai suhu berhingga sebelum menyusun SPL.")

    index_map, inverse_map = build_index_map(grid.status, target_status=NODE_UNKNOWN)
    n = len(index_map)
    if n == 0:
        raise ValueError("Tidak ada simpul UNKNOWN pada grid kanonik.")

    A = np.zeros((n, n), dtype=float)
    b = np.zeros(n, dtype=float)

    for (i, j), k in index_map.items():
        A[k, k] = 4.0
        for ni, nj in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
            if not (0 <= ni < grid.n_rows and 0 <= nj < grid.n_cols):
                raise ValueError(f"Simpul UNKNOWN ({i}, {j}) berada di tepi grid tanpa batas.")
            nbr = (ni, nj)
            if nbr in index_map:
                A[k, index_map[nbr]] = -1.0
            elif grid.status[ni, nj] == NODE_BOUNDARY:
                b[k] += float(grid.values[ni, nj])
            else:
                raise ValueError(
                    f"Tetangga ({ni}, {nj}) dari simpul ({i}, {j}) berstatus tidak valid: {grid.status[ni, nj]}."
                )

    return A, b, index_map, inverse_map


def _validate_regional_components_touch_anchor(
    index_map: dict[tuple[int, int], int],
    anchors: dict[tuple[int, int], float],
    n_rows: int,
    n_cols: int,
) -> None:
    """Memastikan setiap komponen terhubung unknown bersentuhan minimal satu anchor (FR-BC-03)."""
    visited: set[tuple[int, int]] = set()
    for start in index_map:
        if start in visited:
            continue
        comp: list[tuple[int, int]] = []
        touches_anchor = False
        queue: deque[tuple[int, int]] = deque([start])
        visited.add(start)

        while queue:
            i, j = queue.popleft()
            comp.append((i, j))
            for ni, nj in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if not (0 <= ni < n_rows and 0 <= nj < n_cols):
                    continue
                nbr = (ni, nj)
                if nbr in anchors:
                    touches_anchor = True
                elif nbr in index_map and nbr not in visited:
                    visited.add(nbr)
                    queue.append(nbr)

        if not touches_anchor:
            sample = comp[:5]
            raise ValueError(
                f"Komponen unknown tanpa anchor terdeteksi (matriks singular): "
                f"{len(comp)} simpul termasuk {sample}."
            )


def build_regional_system(
    grid: Grid2D,
    anchors: dict[tuple[int, int], float] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[tuple[int, int], int], dict[int, tuple[int, int]]]:
    """Membangun A, b, index_map, inverse_map untuk model regional (graph-Laplacian + fluks nol)."""
    if anchors is None:
        anchor_indices = np.argwhere(grid.status == NODE_ANCHOR)
        anchors = {
            (int(i), int(j)): float(grid.values[int(i), int(j)])
            for i, j in anchor_indices
        }

    if not anchors:
        raise ValueError("Model regional membutuhkan minimal satu anchor Dirichlet.")

    for coord, temp in anchors.items():
        if not np.isfinite(temp):
            raise ValueError(f"Nilai anchor pada {coord} tidak berhingga.")

    index_map, inverse_map = build_index_map(grid.status, target_status=NODE_UNKNOWN)
    n = len(index_map)
    if n == 0:
        raise ValueError("Tidak ada simpul UNKNOWN pada model regional.")

    _validate_regional_components_touch_anchor(
        index_map, anchors, grid.n_rows, grid.n_cols
    )

    A = np.zeros((n, n), dtype=float)
    b = np.zeros(n, dtype=float)

    for (i, j), k in index_map.items():
        nbrs_in_v = [
            (ni, nj)
            for ni, nj in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1))
            if 0 <= ni < grid.n_rows
            and 0 <= nj < grid.n_cols
            and grid.status[ni, nj] != NODE_OUTSIDE
        ]
        A[k, k] = float(len(nbrs_in_v))
        for nbr in nbrs_in_v:
            if nbr in index_map:
                A[k, index_map[nbr]] = -1.0
            elif nbr in anchors:
                b[k] += float(anchors[nbr])

    return A, b, index_map, inverse_map


def map_solution_to_grid(
    grid: Grid2D,
    x: np.ndarray,
    inverse_map: dict[int, tuple[int, int]],
    source_label: str = "laplace_gauss",
) -> Grid2D:
    """Memetakan vektor solusi x kembali ke array 2D grid berdasarkan inverse_map."""
    if x.shape[0] != len(inverse_map):
        raise ValueError(
            f"Panjang solusi x ({x.shape[0]}) tidak cocok dengan jumlah unknown ({len(inverse_map)})."
        )
    out = grid.copy()
    for k, (i, j) in inverse_map.items():
        out.values[i, j] = float(x[k])
        out.source[i, j] = source_label
    return out


def _count_graph_components(A: np.ndarray) -> list[list[int]]:
    """Menemukan komponen terhubung berdasarkan struktur ketetanggaan non-nol A."""
    n = A.shape[0]
    visited = [False] * n
    components: list[list[int]] = []

    for start in range(n):
        if visited[start]:
            continue
        comp: list[int] = []
        queue: deque[int] = deque([start])
        visited[start] = True
        while queue:
            u = queue.popleft()
            comp.append(u)
            neighbors = np.flatnonzero(np.abs(A[u]) > 0.0)
            for v in neighbors:
                v_int = int(v)
                if not visited[v_int]:
                    visited[v_int] = True
                    queue.append(v_int)
        components.append(comp)
    return components


def matrix_diagnostics(
    A: np.ndarray,
    b: np.ndarray | None = None,
) -> dict[str, Any]:
    """Menghitung diagnostik struktur matriks SPL (simetri, diagonal, dominansi, konektivitas)."""
    n = A.shape[0]
    diag = np.diag(A)
    off_diag = A - np.diag(diag)
    off_sum = np.sum(np.abs(off_diag), axis=1)

    is_symmetric = bool(np.allclose(A, A.T, atol=1e-12))
    all_diag_pos = bool(np.all(diag > 0.0))
    off_nonpos = bool(np.all(off_diag <= 1e-12))
    weakly_dd = bool(np.all(np.abs(diag) >= off_sum - 1e-12))
    strictly_dd = bool(np.all(np.abs(diag) > off_sum + 1e-12))
    strict_rows = int(np.sum(np.abs(diag) > off_sum + 1e-12))

    components = _count_graph_components(A)
    components_without_dirichlet: list[list[int]] = []
    if b is not None:
        for comp in components:
            has_boundary_connection = any(abs(diag[idx]) > off_sum[idx] + 1e-12 for idx in comp)
            if not has_boundary_connection:
                components_without_dirichlet.append(comp)

    return {
        "n": int(n),
        "is_symmetric": is_symmetric,
        "all_diagonal_positive": all_diag_pos,
        "off_diagonal_nonpositive": off_nonpos,
        "weakly_diagonally_dominant": weakly_dd,
        "strictly_diagonally_dominant": strictly_dd,
        "strictly_dominant_rows": strict_rows,
        "num_components": len(components),
        "components_without_dirichlet": components_without_dirichlet,
    }


def _benchmark_single_solve(
    solver_fn: Any,
    A: np.ndarray,
    b: np.ndarray,
    repeats: int,
    **kwargs: Any,
) -> tuple[SolverResult, float, float, float]:
    """Menjalankan 1 warm-up lalu mengukur median/min/maks waktu solve."""
    _ = solver_fn(A.copy(), b.copy(), **kwargs)
    times: list[float] = []
    last_result: SolverResult | None = None
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        last_result = solver_fn(A.copy(), b.copy(), **kwargs)
        times.append(time.perf_counter() - t0)
    assert last_result is not None
    arr = np.array(times, dtype=float)
    return last_result, float(np.median(arr)), float(np.min(arr)), float(np.max(arr))


def run_laplace_1d_comparison(
    T_left: float = 30.0,
    T_right: float = 26.0,
    m: int = 3,
    repeats: int = config.TIMING_REPEATS,
    tol: float = config.GS_TOLERANCE,
    max_iter: int = config.GS_MAX_ITER,
) -> dict[str, Any]:
    """Menjalankan kasus Laplace 1D pada ketiga solver dan membandingkan terhadap solusi acuan."""
    A, b = build_linear_system_1d(T_left, T_right, m)
    x_ref = np.linalg.solve(A, b)

    k_idx = np.arange(1, m + 1, dtype=float)
    x_analytic = float(T_left) + k_idx * (float(T_right) - float(T_left)) / float(m + 1)

    solvers = [
        ("gauss", gaussian_elimination, {}),
        ("lu", lu_doolittle, {}),
        ("gauss_seidel", gauss_seidel, {"tol": tol, "max_iter": max_iter}),
    ]

    results: list[dict[str, Any]] = []
    for name, fn, kwargs in solvers:
        res, t_med, t_min, t_max = _benchmark_single_solve(fn, A, b, repeats, **kwargs)
        ea = float(np.max(np.abs(res.x - x_ref)))
        ref_norm = float(np.max(np.abs(x_ref)))
        er = ea / ref_norm if ref_norm > 0 else 0.0
        results.append(
            {
                "method": name,
                "result": res,
                "time_median_s": t_med,
                "time_min_s": t_min,
                "time_max_s": t_max,
                "Ea": ea,
                "Er": er,
            }
        )

    return {
        "T_left": float(T_left),
        "T_right": float(T_right),
        "m": int(m),
        "A": A,
        "b": b,
        "x_ref": x_ref,
        "x_analytic": x_analytic,
        "methods": results,
    }


def run_regional_mapping(
    snapshot_path: Path | None = None,
    geojson_path: Path = config.KECAMATAN_GEOJSON,
    adm4_csv: Path | None = None,
    cell_size_m: float = config.REGIONAL_CELL_SIZE_M,
    target_time: str | None = None,
    step: str = "now",
    tol: float = config.GS_TOLERANCE,
    max_iter: int = config.GS_MAX_ITER,
    repeats: int = config.TIMING_REPEATS,
    out_csv_dir: Path | None = None,
    out_plot_dir: Path | None = None,
    make_plot: bool = True,
    progress_cb: Any = None,
) -> dict[str, Any]:
    """Menjalankan pipeline pemetaan regional lengkap dari snapshot hingga peta kontur."""
    def _step(idx: int, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(idx, 8, msg)

    _step(1, "Memuat dan memproses snapshot BMKG")
    gdf_utm, regency_geom_utm, geo_is_synthetic = load_kebumen_polygons(geojson_path)
    gdf_wgs = gdf_utm.to_crs(config.EPSG_GEO)
    regency_geom_wgs = gdf_wgs.dissolve().geometry.iloc[0]

    temp_out = (out_csv_dir / "processed_temperature_data.csv") if out_csv_dir else config.TEMPERATURE_CSV
    vill_out = (out_csv_dir / "processed_kebumen_villages.csv") if out_csv_dir else config.VILLAGES_CSV
    proc_summary = process_snapshot(
        snapshot_path=snapshot_path,
        adm4_csv=adm4_csv,
        out_temp_csv=temp_out,
        out_villages_csv=vill_out,
        kebumen_polygon=regency_geom_wgs,
    )

    _step(2, "Memilih waktu skenario dan menyaring data valid")
    import pandas as pd  # lokal agar pemuatan awal tetap ringan

    df_temp = pd.read_csv(temp_out)
    chosen_time, scenario_df, time_meta = select_scenario_time(
        df_temp, target_time=target_time, step=step
    )

    _step(3, "Memvalidasi koordinat proyeksi UTM 49S")
    is_synthetic = bool(proc_summary["is_synthetic"] or geo_is_synthetic)

    _step(4, "Membentuk grid persegi dan masking poligon Kebumen")
    grid_base = build_regional_grid(regency_geom_utm, cell_size_m=cell_size_m)

    _step(5, "Menyematkan anchor BMKG dan membangun SPL A·T = b")
    grid_anchored, anchors, anchor_stats = assign_regional_anchors(grid_base, scenario_df)
    A, b, index_map, inverse_map = build_regional_system(grid_anchored, anchors)
    diag = matrix_diagnostics(A, b)

    _step(6, "Menyelesaikan SPL dengan Gauss, LU Doolittle, dan Gauss-Seidel")
    x_ref = np.linalg.solve(A, b)
    solver_specs = [
        ("gauss", gaussian_elimination, {}),
        ("lu", lu_doolittle, {}),
        ("gauss_seidel", gauss_seidel, {"tol": tol, "max_iter": max_iter}),
    ]
    method_results: dict[str, dict[str, Any]] = {}
    for m_name, fn, kwargs in solver_specs:
        res, t_med, t_min, t_max = _benchmark_single_solve(fn, A, b, repeats, **kwargs)
        ea = float(np.max(np.abs(res.x - x_ref)))
        ref_norm = float(np.max(np.abs(x_ref)))
        er = ea / ref_norm if ref_norm > 0 else 0.0
        method_results[m_name] = {
            "result": res,
            "time_median_s": t_med,
            "time_min_s": t_min,
            "time_max_s": t_max,
            "Ea": ea,
            "Er": er,
        }

    _step(7, "Memetakan solusi resmi (Gauss) kembali ke grid dan menghitung ringkasan")
    gauss_res = method_results["gauss"]["result"]
    solved_grids = {
        m_name: map_solution_to_grid(
            grid_anchored,
            info["result"].x,
            inverse_map,
            source_label=f"laplace_{m_name}",
        )
        for m_name, info in method_results.items()
    }
    official_grid = solved_grids["gauss"]

    domain_mask = official_grid.status != NODE_OUTSIDE
    domain_temps = official_grid.values[domain_mask]
    summary_stats = {
        "temp_min_c": float(np.nanmin(domain_temps)),
        "temp_mean_c": float(np.nanmean(domain_temps)),
        "temp_max_c": float(np.nanmax(domain_temps)),
    }

    _step(8, "Menyimpan tabel hasil dan peta kontur")
    csv_path: Path | None = None
    plot_path: Path | None = None
    if out_csv_dir is not None:
        out_csv_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_csv_dir / "temperature_results.csv"
        official_grid.to_dataframe().to_csv(csv_path, index=False)
        _save_regional_cache(
            cache_dir=out_csv_dir,
            scenario_time=chosen_time,
            fetched_at=proc_summary["fetched_at"],
            cell_size_m=float(cell_size_m),
            is_synthetic=is_synthetic,
            solved_grids=solved_grids,
            method_results=method_results,
            scenario_csv_path=temp_out,
            villages_csv_path=vill_out,
            A=A,
            b=b,
            inverse_map=inverse_map,
        )

    if make_plot and out_plot_dir is not None:
        out_plot_dir.mkdir(parents=True, exist_ok=True)
        plot_path = plot_kebumen_contour(
            official_grid,
            out_path=out_plot_dir / "kelana_contour.png",
            scenario_time=chosen_time,
            regency_geom_utm=regency_geom_utm,
            is_synthetic=is_synthetic,
        )

    return {
        "scenario_time": chosen_time,
        "time_meta": time_meta,
        "fetched_at": proc_summary["fetched_at"],
        "is_synthetic": is_synthetic,
        "cell_size_m": float(cell_size_m),
        "gdf_utm": gdf_utm,
        "regency_geom_utm": regency_geom_utm,
        "scenario_df": scenario_df,
        "grid_anchored": grid_anchored,
        "official_grid": official_grid,
        "solved_grids": solved_grids,
        "A": A,
        "b": b,
        "x_ref": x_ref,
        "index_map": index_map,
        "inverse_map": inverse_map,
        "anchors": anchors,
        "anchor_stats": anchor_stats,
        "diagnostics": diag,
        "methods": method_results,
        "summary_stats": summary_stats,
        "temperature_results_csv": csv_path,
        "contour_plot_path": plot_path,
        "proc_summary": proc_summary,
    }


def _save_regional_cache(
    cache_dir: Path,
    scenario_time: str,
    fetched_at: str,
    cell_size_m: float,
    is_synthetic: bool,
    solved_grids: dict[str, Grid2D],
    method_results: dict[str, dict[str, Any]],
    scenario_csv_path: Path,
    villages_csv_path: Path,
    A: np.ndarray,
    b: np.ndarray,
    inverse_map: dict[int, tuple[int, int]],
) -> None:
    """Menyimpan cache hasil regional agar Location Search dapat memakainya ulang < 3 detik."""
    gauss_grid = solved_grids["gauss"]
    unknown_coords = np.array(
        [inverse_map[k] for k in range(b.shape[0])],
        dtype=np.int32,
    )
    np.savez_compressed(
        cache_dir / "regional_solution_cache.npz",
        x_coords=gauss_grid.x_coords,
        y_coords=gauss_grid.y_coords,
        X=gauss_grid.X,
        Y=gauss_grid.Y,
        status=gauss_grid.status.astype(str),
        values_gauss=solved_grids["gauss"].values,
        values_lu=solved_grids["lu"].values,
        values_gauss_seidel=solved_grids["gauss_seidel"].values,
        lat=gauss_grid.lat if gauss_grid.lat is not None else np.array([]),
        lon=gauss_grid.lon if gauss_grid.lon is not None else np.array([]),
        A=A,
        b=b,
        unknown_coords=unknown_coords,
    )
    gs_res = method_results["gauss_seidel"]["result"]
    gauss_res = method_results["gauss"]["result"]
    lu_res = method_results["lu"]["result"]
    solver_metrics = {
        m_name: {
            "time_s": float(info["time_median_s"]),
            "residual_inf": float(info["result"].residual_inf),
            "ea": float(info["Ea"]),
            "er_pct": float(info["Er"] * 100.0),
            "iterations": int(info["result"].iterations) if info["result"].iterations is not None else None,
            "converged": bool(info["result"].converged),
        }
        for m_name, info in method_results.items()
    }
    meta = {
        "scenario_time": scenario_time,
        "fetched_at": fetched_at,
        "cell_size_m": float(cell_size_m),
        "is_synthetic": bool(is_synthetic),
        "scenario_csv_path": str(scenario_csv_path),
        "villages_csv_path": str(villages_csv_path),
        "gauss_residual": float(gauss_res.residual_inf),
        "lu_residual": float(lu_res.residual_inf),
        "gs_residual": float(gs_res.residual_inf),
        "gs_iterations": int(gs_res.iterations) if gs_res.iterations is not None else None,
        "gs_converged": bool(gs_res.converged),
        "all_converged": bool(gauss_res.converged and lu_res.converged and gs_res.converged),
        "solver_metrics": solver_metrics,
    }
    (cache_dir / "regional_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

