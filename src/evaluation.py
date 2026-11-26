"""Evaluasi kuantitatif, benchmark ukuran grid, uji kekokohan, dan pemakaian ulang LU."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import config
from src.anchors import assign_regional_anchors
from src.boundary_conditions import apply_idw_boundary, apply_synthetic_boundary
from src.data_processor import list_available_forecast_times, process_snapshot, select_scenario_time
from src.grid_generator import (
    NODE_ANCHOR,
    NODE_OUTSIDE,
    build_canonical_grid,
    build_regional_grid,
    load_kebumen_polygons,
)
from src.laplace_model import build_canonical_system, build_regional_system
from src.solvers import (
    SolverResult,
    gauss_seidel,
    gaussian_elimination,
    lu_decomposition,
    lu_doolittle,
    solve_with_lu,
)
from src.visualization import plot_performance_comparison

METHOD_COMPARISON_COLUMNS = [
    "run_id",
    "config",
    "scenario",
    "grid_n_or_h",
    "unknowns",
    "method",
    "time_median_s",
    "time_min_s",
    "time_max_s",
    "iterations",
    "converged",
    "Ea",
    "Er",
    "residual_inf",
    "tol",
    "notes",
]


def _inf_norm(vec: np.ndarray) -> float:
    """Menghitung norma tak-hingga vektor."""
    return float(np.max(np.abs(vec))) if vec.size > 0 else 0.0


def time_solver(
    solver_fn: Any,
    A: np.ndarray,
    b: np.ndarray,
    repeats: int = config.TIMING_REPEATS,
    **kwargs: Any,
) -> tuple[SolverResult, float, float, float]:
    """Mengukur waktu tahap solve saja: 1 warm-up lalu >= repeats kali."""
    _ = solver_fn(A.copy(), b.copy(), **kwargs)
    timings: list[float] = []
    last_res: SolverResult | None = None
    for _ in range(max(1, int(repeats))):
        A_copy = A.copy()
        b_copy = b.copy()
        t0 = time.perf_counter()
        last_res = solver_fn(A_copy, b_copy, **kwargs)
        timings.append(time.perf_counter() - t0)
    assert last_res is not None
    t_arr = np.array(timings, dtype=float)
    return last_res, float(np.median(t_arr)), float(np.min(t_arr)), float(np.max(t_arr))


def compute_pairwise_differences(solutions: dict[str, np.ndarray]) -> dict[str, float]:
    """Menghitung selisih norma tak-hingga antar-solusi metode."""
    diffs: dict[str, float] = {}
    keys = list(solutions.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            k1, k2 = keys[i], keys[j]
            diffs[f"{k1}_vs_{k2}"] = _inf_norm(solutions[k1] - solutions[k2])
    return diffs


def evaluate_three_methods(
    A: np.ndarray,
    b: np.ndarray,
    run_id: str,
    config_name: str,
    scenario: str,
    grid_n_or_h: int | float,
    repeats: int = config.TIMING_REPEATS,
    tol: float = config.GS_TOLERANCE,
    residual_tol: float = config.GS_RESIDUAL_TOL,
    max_iter: int = config.GS_MAX_ITER,
    x0: np.ndarray | None = None,
    pivot: bool = True,
    methods: tuple[str, ...] = ("gauss", "lu", "gauss_seidel"),
    notes_extra: str = "",
) -> tuple[list[dict[str, Any]], dict[str, SolverResult], dict[str, float]]:
    """Mengevaluasi solver pada salinan A dan b yang identik terhadap acuan numpy.linalg.solve."""
    x_ref = np.linalg.solve(A, b)
    ref_norm = max(_inf_norm(x_ref), 1e-12)
    unknowns = int(A.shape[0])

    specs = {
        "gauss": (gaussian_elimination, {"pivot": pivot}),
        "lu": (lu_doolittle, {"pivot": pivot}),
        "gauss_seidel": (
            gauss_seidel,
            {
                "x0": x0,
                "tol": tol,
                "residual_tol": residual_tol,
                "max_iter": max_iter,
            },
        ),
    }

    rows: list[dict[str, Any]] = []
    results: dict[str, SolverResult] = {}
    solutions: dict[str, np.ndarray] = {}

    for m_name in methods:
        fn, kwargs = specs[m_name]
        res, t_med, t_min, t_max = time_solver(fn, A, b, repeats=repeats, **kwargs)
        results[m_name] = res
        solutions[m_name] = res.x

        ea = _inf_norm(res.x - x_ref)
        er = ea / ref_norm
        note_parts = []
        if m_name in ("gauss", "lu"):
            note_parts.append(f"pivot={pivot}")
            if m_name == "lu":
                note_parts.append(
                    f"fact_s={res.meta.get('factorization_time_s', 0.0):.6g},sub_s={res.meta.get('substitution_time_s', 0.0):.6g}"
                )
        else:
            note_parts.append(f"x0={'custom' if x0 is not None else 'zeros'}")
        if notes_extra:
            note_parts.append(notes_extra)

        rows.append(
            {
                "run_id": run_id,
                "config": config_name,
                "scenario": scenario,
                "grid_n_or_h": grid_n_or_h,
                "unknowns": unknowns,
                "method": m_name,
                "time_median_s": t_med,
                "time_min_s": t_min,
                "time_max_s": t_max,
                "iterations": res.iterations if res.iterations is not None else np.nan,
                "converged": bool(res.converged),
                "Ea": ea,
                "Er": er,
                "residual_inf": float(res.residual_inf),
                "tol": tol if m_name == "gauss_seidel" else np.nan,
                "notes": "; ".join(note_parts),
            }
        )

    pairwise = compute_pairwise_differences(solutions)
    return rows, results, pairwise


def _build_canonical_system_for_n(
    N: int,
    bc: str = "synthetic",
    snapshot_path: Path | None = None,
    tmp_proc_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Membangun sistem kanonik N x N dengan tepi sintetis atau IDW dari snapshot."""
    grid = build_canonical_grid(N, domain_length=1.0)
    if bc == "synthetic":
        grid_bc, _ = apply_synthetic_boundary(grid, mode="harmonic", params={"scale": 1.0, "offset": 28.0})
        scenario_label = "synthetic_harmonic"
    elif bc == "idw":
        if snapshot_path is None:
            snapshot_path = config.SNAPSHOT_MANIFEST_JSON
        proc_dir = tmp_proc_dir or config.PROCESSED_DATA_DIR
        t_csv = proc_dir / "temp_compare_tmp.csv"
        v_csv = proc_dir / "villages_compare_tmp.csv"
        process_snapshot(snapshot_path=snapshot_path, out_temp_csv=t_csv, out_villages_csv=v_csv)
        df_temp = pd.read_csv(t_csv)
        chosen_time, scen_df, _ = select_scenario_time(df_temp, step="now")
        # Normalisasi koordinat UTM ke [0, 1]^2 agar tepi grid kanonik tetap proporsional
        ex = scen_df["easting_m"].to_numpy(dtype=float)
        ny = scen_df["northing_m"].to_numpy(dtype=float)
        ex_norm = (ex - ex.min()) / max(ex.max() - ex.min(), 1.0)
        ny_norm = (ny - ny.min()) / max(ny.max() - ny.min(), 1.0)
        grid_bc, _ = apply_idw_boundary(
            grid, ex_norm, ny_norm, scen_df["temperature_c"].to_numpy(dtype=float)
        )
        scenario_label = f"idw_{chosen_time}"
    else:
        raise ValueError(f"Mode kondisi batas tidak dikenal: {bc!r}")

    A, b, _, _ = build_canonical_system(grid_bc)
    return A, b, scenario_label


def run_compare(
    config_name: str = "canonical",
    grid_n: int = 10,
    cell_size_m: float = config.REGIONAL_CELL_SIZE_M,
    bc: str = "synthetic",
    snapshot_path: Path | None = None,
    geojson_path: Path = config.KECAMATAN_GEOJSON,
    target_time: str | None = None,
    step: str = "now",
    repeats: int = config.TIMING_REPEATS,
    tol: float = config.GS_TOLERANCE,
    max_iter: int = config.GS_MAX_ITER,
    out_csv_dir: Path | None = None,
    out_plot_dir: Path | None = None,
    make_plot: bool = True,
    run_id: str = "compare",
) -> dict[str, Any]:
    """Menjalankan perbandingan tiga solver pada satu konfigurasi grid."""
    if config_name == "canonical":
        tmp_dir = (out_csv_dir / "_tmp") if out_csv_dir else None
        A, b, scenario_label = _build_canonical_system_for_n(
            grid_n, bc=bc, snapshot_path=snapshot_path, tmp_proc_dir=tmp_dir
        )
        size_label: int | float = int(grid_n)
    elif config_name == "regional":
        gdf_utm, regency_geom_utm, _ = load_kebumen_polygons(geojson_path)
        gdf_wgs = gdf_utm.to_crs(config.EPSG_GEO)
        regency_wgs = gdf_wgs.dissolve().geometry.iloc[0]
        tmp_dir = out_csv_dir or config.PROCESSED_DATA_DIR
        t_csv = tmp_dir / "_tmp_temp.csv"
        v_csv = tmp_dir / "_tmp_villages.csv"
        process_snapshot(
            snapshot_path=snapshot_path,
            out_temp_csv=t_csv,
            out_villages_csv=v_csv,
            kebumen_polygon=regency_wgs,
        )
        df_temp = pd.read_csv(t_csv)
        chosen_time, scen_df, _ = select_scenario_time(df_temp, target_time=target_time, step=step)
        grid = build_regional_grid(regency_geom_utm, cell_size_m=cell_size_m)
        grid_anc, anchors, _ = assign_regional_anchors(grid, scen_df)
        A, b, _, _ = build_regional_system(grid_anc, anchors)
        scenario_label = f"regional_{chosen_time}"
        size_label = float(cell_size_m)
    else:
        raise ValueError(f"Konfigurasi model tidak valid: {config_name!r}")

    rows, results, pairwise = evaluate_three_methods(
        A=A,
        b=b,
        run_id=run_id,
        config_name=config_name,
        scenario=scenario_label,
        grid_n_or_h=size_label,
        repeats=repeats,
        tol=tol,
        max_iter=max_iter,
    )
    df_comp = pd.DataFrame(rows, columns=METHOD_COMPARISON_COLUMNS)

    csv_path: Path | None = None
    plot_path: Path | None = None
    if out_csv_dir is not None:
        out_csv_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_csv_dir / "method_comparison.csv"
        df_comp.to_csv(csv_path, index=False)
    if make_plot and out_plot_dir is not None:
        plot_path = plot_performance_comparison(
            df_comp, out_plot_dir / "performance_plots.png", config_filter=config_name
        )

    return {
        "df": df_comp,
        "results": results,
        "pairwise": pairwise,
        "unknowns": int(A.shape[0]),
        "scenario": scenario_label,
        "csv_path": csv_path,
        "plot_path": plot_path,
    }


def run_robustness_experiments(
    run_id: str = "benchmark",
    repeats: int = 5,
) -> list[dict[str, Any]]:
    """Menjalankan eksperimen kekokohan: pivoting on/off, tebakan awal, dan toleransi."""
    rows: list[dict[str, Any]] = []

    # 1. Pivoting ON vs OFF pada matriks yang membutuhkan pivoting (a11 = 0)
    A_piv = np.array(
        [[0.0, 2.0, 1.0], [1.0, -2.0, -3.0], [-1.0, 1.0, 2.0]], dtype=float
    )
    b_piv = np.array([-8.0, 0.0, 3.0], dtype=float)
    piv_rows, _, _ = evaluate_three_methods(
        A=A_piv,
        b=b_piv,
        run_id=run_id,
        config_name="canonical",
        scenario="robustness_pivot_on",
        grid_n_or_h=3,
        repeats=repeats,
        methods=("gauss", "lu"),
        pivot=True,
        notes_extra="zero_diagonal_matrix",
    )
    rows.extend(piv_rows)

    for m_name, fn in (("gauss", gaussian_elimination), ("lu", lu_doolittle)):
        try:
            _ = fn(A_piv.copy(), b_piv.copy(), pivot=False)
            note = "unexpected_success_without_pivot"
            conv = True
        except ValueError as exc:
            note = f"pivot=False gagal sesuai ekspektasi: {exc}"
            conv = False
        rows.append(
            {
                "run_id": run_id,
                "config": "canonical",
                "scenario": "robustness_pivot_off",
                "grid_n_or_h": 3,
                "unknowns": 3,
                "method": m_name,
                "time_median_s": np.nan,
                "time_min_s": np.nan,
                "time_max_s": np.nan,
                "iterations": np.nan,
                "converged": conv,
                "Ea": np.nan,
                "Er": np.nan,
                "residual_inf": np.nan,
                "tol": np.nan,
                "notes": note,
            }
        )

    # 2. Variasi tebakan awal dan toleransi Gauss-Seidel pada grid kanonik N=10
    A10, b10, _ = _build_canonical_system_for_n(10, bc="synthetic")
    n10 = A10.shape[0]
    x0_mean = np.full(n10, 28.0, dtype=float)

    for label, x0_vec in (("robustness_x0_zeros", None), ("robustness_x0_mean28", x0_mean)):
        r_x0, _, _ = evaluate_three_methods(
            A=A10,
            b=b10,
            run_id=run_id,
            config_name="canonical",
            scenario=label,
            grid_n_or_h=10,
            repeats=repeats,
            methods=("gauss_seidel",),
            x0=x0_vec,
        )
        rows.extend(r_x0)

    for tol_val in config.ROBUSTNESS_TOLERANCES:
        res_tol = min(tol_val * 1e-2, 1e-6)
        r_tol, _, _ = evaluate_three_methods(
            A=A10,
            b=b10,
            run_id=run_id,
            config_name="canonical",
            scenario=f"robustness_tol_{tol_val:.0e}",
            grid_n_or_h=10,
            repeats=repeats,
            methods=("gauss_seidel",),
            tol=tol_val,
            residual_tol=res_tol,
        )
        rows.extend(r_tol)

    return rows


def run_lu_multi_time_reuse_demo(
    snapshot_path: Path,
    geojson_path: Path,
    cell_size_m: float = 2000.0,
    run_id: str = "benchmark",
    tmp_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Mendemonstrasikan pemakaian ulang faktor LU (PA=LU) untuk beberapa waktu prakiraan."""
    gdf_utm, regency_geom_utm, _ = load_kebumen_polygons(geojson_path)
    gdf_wgs = gdf_utm.to_crs(config.EPSG_GEO)
    regency_wgs = gdf_wgs.dissolve().geometry.iloc[0]

    work_dir = tmp_dir or config.PROCESSED_DATA_DIR
    t_csv = work_dir / "_lu_reuse_temp.csv"
    v_csv = work_dir / "_lu_reuse_villages.csv"
    process_snapshot(
        snapshot_path=snapshot_path,
        out_temp_csv=t_csv,
        out_villages_csv=v_csv,
        kebumen_polygon=regency_wgs,
    )
    df_temp = pd.read_csv(t_csv)
    times_df = list_available_forecast_times(df_temp)
    if not times_df.empty:
        max_pts = int(times_df["valid_points"].max())
        times_df = times_df[times_df["valid_points"] >= max(1, int(0.5 * max_pts))]
    times = times_df["local_datetime"].tolist()[:3]
    if len(times) < 2:
        return []

    grid_base = build_regional_grid(regency_geom_utm, cell_size_m=cell_size_m)
    rows: list[dict[str, Any]] = []

    L = U = P = None
    fact_time = 0.0
    anchor_keys: set[tuple[int, int]] | None = None

    for idx, t_str in enumerate(times):
        _, scen_df, _ = select_scenario_time(df_temp, target_time=str(t_str))
        grid_anc, anchors, _ = assign_regional_anchors(grid_base, scen_df)
        A, b, _, _ = build_regional_system(grid_anc, anchors)
        x_ref = np.linalg.solve(A, b)
        ref_norm = max(_inf_norm(x_ref), 1e-12)

        cur_keys = set(anchors.keys())
        if L is None or anchor_keys != cur_keys:
            t0 = time.perf_counter()
            L, U, P = lu_decomposition(A)
            fact_time = time.perf_counter() - t0
            anchor_keys = cur_keys
            res = solve_with_lu(L, U, P, b, A_orig=A)
            total_t = fact_time + res.time_s
            note = f"initial_factorization={fact_time:.6g}s,sub={res.time_s:.6g}s"
        else:
            res = solve_with_lu(L, U, P, b, A_orig=A)
            total_t = res.time_s
            note = f"reused_LU_factors_step_{idx}; sub={res.time_s:.6g}s"

        ea = _inf_norm(res.x - x_ref)
        rows.append(
            {
                "run_id": run_id,
                "config": "regional",
                "scenario": f"lu_multi_time_{t_str}",
                "grid_n_or_h": float(cell_size_m),
                "unknowns": int(A.shape[0]),
                "method": "lu_reuse",
                "time_median_s": total_t,
                "time_min_s": total_t,
                "time_max_s": total_t,
                "iterations": np.nan,
                "converged": True,
                "Ea": ea,
                "Er": ea / ref_norm,
                "residual_inf": float(res.residual_inf),
                "tol": np.nan,
                "notes": note,
            }
        )

    return rows


def run_benchmark(
    canonical_sizes: list[int] | None = None,
    regional_cell_sizes: list[float] | None = None,
    include_trend: bool = True,
    include_robustness: bool = True,
    snapshot_path: Path | None = None,
    geojson_path: Path | None = None,
    repeats: int = config.TIMING_REPEATS,
    tol: float = config.GS_TOLERANCE,
    max_iter: int = config.GS_MAX_ITER,
    out_csv_dir: Path | None = None,
    out_plot_dir: Path | None = None,
    make_plot: bool = True,
    run_id: str = "benchmark",
) -> dict[str, Any]:
    """Menjalankan benchmark penuh: kanonik (3..30), regional (4000..1000), kekokohan, dan LU reuse."""
    sizes = list(canonical_sizes) if canonical_sizes is not None else list(config.CANONICAL_GRID_SIZES)
    if canonical_sizes is None and include_trend:
        sizes.extend(config.TREND_GRID_SIZES)

    all_rows: list[dict[str, Any]] = []
    all_gs_converged = True

    # 1. Benchmark kanonik
    for N in sizes:
        A, b, scenario_label = _build_canonical_system_for_n(N, bc="synthetic")
        # Untuk n sangat besar (>= 300), gunakan pengulangan sesuai parameter tetapi tetap valid
        rows_n, results_n, _ = evaluate_three_methods(
            A=A,
            b=b,
            run_id=run_id,
            config_name="canonical",
            scenario=scenario_label,
            grid_n_or_h=int(N),
            repeats=repeats,
            tol=tol,
            max_iter=max_iter,
        )
        if not results_n["gauss_seidel"].converged:
            all_gs_converged = False
        all_rows.extend(rows_n)

    # 2. Benchmark regional bila snapshot & geojson tersedia
    reg_sizes = (
        list(regional_cell_sizes)
        if regional_cell_sizes is not None
        else list(config.REGIONAL_CELL_SIZES_EXPERIMENT_M)
    )
    snap_target = snapshot_path or config.SNAPSHOT_MANIFEST_JSON
    geo_target = geojson_path or config.KECAMATAN_GEOJSON
    has_regional = (
        (snap_target.is_dir() and (snap_target / "bmkg_snapshot.json").exists())
        or (snap_target.is_file() and snap_target.exists())
    ) and geo_target.exists()

    if has_regional:
        gdf_utm, regency_geom_utm, _ = load_kebumen_polygons(geo_target)
        gdf_wgs = gdf_utm.to_crs(config.EPSG_GEO)
        regency_wgs = gdf_wgs.dissolve().geometry.iloc[0]
        tmp_dir = out_csv_dir or config.PROCESSED_DATA_DIR
        tmp_dir.mkdir(parents=True, exist_ok=True)
        t_csv = tmp_dir / "_bench_temp.csv"
        v_csv = tmp_dir / "_bench_villages.csv"
        process_snapshot(
            snapshot_path=snap_target,
            out_temp_csv=t_csv,
            out_villages_csv=v_csv,
            kebumen_polygon=regency_wgs,
        )
        df_temp = pd.read_csv(t_csv)
        chosen_time, scen_df, _ = select_scenario_time(df_temp, step="now")

        for h_m in reg_sizes:
            grid = build_regional_grid(regency_geom_utm, cell_size_m=h_m)
            grid_anc, anchors, anc_stats = assign_regional_anchors(grid, scen_df)
            try:
                A_r, b_r, _, _ = build_regional_system(grid_anc, anchors)
            except ValueError as exc:
                all_rows.append(
                    {
                        "run_id": run_id,
                        "config": "regional",
                        "scenario": f"regional_{chosen_time}",
                        "grid_n_or_h": float(h_m),
                        "unknowns": int(anc_stats["unknown_count"]),
                        "method": "skipped",
                        "time_median_s": np.nan,
                        "time_min_s": np.nan,
                        "time_max_s": np.nan,
                        "iterations": np.nan,
                        "converged": False,
                        "Ea": np.nan,
                        "Er": np.nan,
                        "residual_inf": np.nan,
                        "tol": np.nan,
                        "notes": (
                            f"Grid regional h={h_m:.0f}m dilewati ({exc}; "
                            f"domain={anc_stats['domain_nodes_count']}, anchor={anc_stats['anchor_count']})"
                        ),
                    }
                )
                continue

            rows_r, results_r, _ = evaluate_three_methods(
                A=A_r,
                b=b_r,
                run_id=run_id,
                config_name="regional",
                scenario=f"regional_{chosen_time}",
                grid_n_or_h=float(h_m),
                repeats=repeats,
                tol=tol,
                max_iter=max_iter,
            )
            if not results_r["gauss_seidel"].converged:
                all_gs_converged = False
            all_rows.extend(rows_r)

        # Demo pemakaian ulang faktor LU lintas waktu prakiraan (pakai resolusi paling halus agar cukup unknown)
        lu_demo_h = float(min(reg_sizes))
        all_rows.extend(
            run_lu_multi_time_reuse_demo(
                snapshot_path=snap_target,
                geojson_path=geo_target,
                cell_size_m=lu_demo_h,
                run_id=run_id,
                tmp_dir=tmp_dir,
            )
        )

    # 3. Eksperimen kekokohan
    if include_robustness:
        all_rows.extend(run_robustness_experiments(run_id=run_id, repeats=min(5, repeats)))

    df_bench = pd.DataFrame(all_rows, columns=METHOD_COMPARISON_COLUMNS)

    csv_path: Path | None = None
    plot_path: Path | None = None
    if out_csv_dir is not None:
        out_csv_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_csv_dir / "method_comparison.csv"
        df_bench.to_csv(csv_path, index=False)

    if make_plot and out_plot_dir is not None:
        plot_path = plot_performance_comparison(
            df_bench, out_plot_dir / "performance_plots.png", config_filter="canonical"
        )

    return {
        "df": df_bench,
        "all_gs_converged": all_gs_converged,
        "has_regional": has_regional,
        "csv_path": csv_path,
        "plot_path": plot_path,
    }
