"""Validasi silang leave-one-out (LOO) pada model regional beserta baseline IDW."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import config
from src.anchors import assign_regional_anchors
from src.data_processor import process_snapshot, select_scenario_time
from src.grid_generator import build_regional_grid, load_kebumen_polygons
from src.interpolation import bilinear_interpolate, idw_interpolate
from src.laplace_model import build_regional_system, map_solution_to_grid
from src.solvers import gauss_seidel, gaussian_elimination, lu_doolittle

VALIDATION_COLUMNS = [
    "run_id",
    "scenario",
    "adm4",
    "desa",
    "kecamatan",
    "lat",
    "lon",
    "t_true",
    "t_est",
    "abs_error",
    "sq_error",
    "method",
    "model_config",
    "t_idw",
    "abs_error_idw",
    "interp",
    "notes",
]


def _solve_by_name(
    A: np.ndarray,
    b: np.ndarray,
    method: str,
    tol: float,
    max_iter: int,
):
    """Menjalankan solver pilihan pada salinan A dan b."""
    if method == "gauss":
        return gaussian_elimination(A, b)
    if method == "lu":
        return lu_doolittle(A, b)
    if method == "gauss_seidel":
        return gauss_seidel(A, b, tol=tol, max_iter=max_iter)
    raise ValueError(f"Metode validasi tidak dikenal: {method!r}")


def run_leave_one_out(
    snapshot_path: Path | None = None,
    geojson_path: Path = config.KECAMATAN_GEOJSON,
    adm4_csv: Path | None = None,
    cell_size_m: float = config.REGIONAL_CELL_SIZE_M,
    target_time: str | None = None,
    step: str = "now",
    method: str = "gauss",
    tol: float = config.GS_TOLERANCE,
    max_iter: int = config.GS_MAX_ITER,
    out_csv_dir: Path | None = None,
    run_id: str = "validate",
) -> dict[str, Any]:
    """Menjalankan validasi leave-one-out pada seluruh titik BMKG valid untuk satu waktu skenario."""
    gdf_utm, regency_geom_utm, geo_is_synthetic = load_kebumen_polygons(geojson_path)
    gdf_wgs = gdf_utm.to_crs(config.EPSG_GEO)
    regency_wgs = gdf_wgs.dissolve().geometry.iloc[0]

    work_dir = out_csv_dir or config.PROCESSED_DATA_DIR
    work_dir.mkdir(parents=True, exist_ok=True)
    t_csv = work_dir / "_val_temp.csv"
    v_csv = work_dir / "_val_villages.csv"

    proc_summary = process_snapshot(
        snapshot_path=snapshot_path,
        adm4_csv=adm4_csv,
        out_temp_csv=t_csv,
        out_villages_csv=v_csv,
        kebumen_polygon=regency_wgs,
    )
    df_temp = pd.read_csv(t_csv)
    chosen_time, scen_df, _ = select_scenario_time(df_temp, target_time=target_time, step=step)

    if len(scen_df) < 2:
        raise ValueError("Validasi leave-one-out memerlukan minimal 2 titik data BMKG.")

    grid_base = build_regional_grid(regency_geom_utm, cell_size_m=cell_size_m)
    is_synthetic = bool(proc_summary["is_synthetic"] or geo_is_synthetic)

    rows: list[dict[str, Any]] = []
    skipped_points: list[dict[str, str]] = []

    for idx in range(len(scen_df)):
        held = scen_df.iloc[idx]
        rem_df = scen_df.drop(index=idx).reset_index(drop=True)

        px = float(held["easting_m"])
        py = float(held["northing_m"])
        t_true = float(held["temperature_c"])

        try:
            grid_anc, anchors, _ = assign_regional_anchors(grid_base, rem_df)
            A, b, _, inverse_map = build_regional_system(grid_anc, anchors)
            res = _solve_by_name(A, b, method=method, tol=tol, max_iter=max_iter)
            if not res.converged:
                raise RuntimeError(f"Solver {method} tidak konvergen saat LOO titik {held['adm4']}.")
            solved_grid = map_solution_to_grid(
                grid_anc, res.x, inverse_map, source_label=f"loo_{method}"
            )
            t_est, interp_mode = bilinear_interpolate(solved_grid, px, py)
        except Exception as exc:
            skipped_points.append({"adm4": str(held["adm4"]), "reason": str(exc)})
            continue

        # Baseline IDW menggunakan himpunan titik sisa yang sama persis
        t_idw = idw_interpolate(
            px,
            py,
            rem_df["easting_m"].to_numpy(dtype=float),
            rem_df["northing_m"].to_numpy(dtype=float),
            rem_df["temperature_c"].to_numpy(dtype=float),
            power=config.IDW_POWER,
            k=config.IDW_K,
        )

        abs_err = abs(t_true - t_est)
        sq_err = (t_true - t_est) ** 2
        abs_err_idw = abs(t_true - t_idw)

        rows.append(
            {
                "run_id": run_id,
                "scenario": chosen_time,
                "adm4": str(held["adm4"]),
                "desa": str(held["desa"]),
                "kecamatan": str(held["kecamatan"]),
                "lat": float(held["latitude"]),
                "lon": float(held["longitude"]),
                "t_true": t_true,
                "t_est": t_est,
                "abs_error": abs_err,
                "sq_error": sq_err,
                "method": method,
                "model_config": f"regional_h{int(cell_size_m)}m",
                "t_idw": t_idw,
                "abs_error_idw": abs_err_idw,
                "interp": interp_mode,
                "notes": "",
            }
        )

    if not rows:
        raise ValueError("Tidak ada titik valid yang berhasil dievaluasi pada validasi leave-one-out.")

    df_points = pd.DataFrame(rows, columns=VALIDATION_COLUMNS)
    n_points = len(df_points)
    mae = float(df_points["abs_error"].mean())
    rmse = float(np.sqrt(df_points["sq_error"].mean()))
    max_error = float(df_points["abs_error"].max())
    bias = float((df_points["t_est"] - df_points["t_true"]).mean())

    mae_idw = float(df_points["abs_error_idw"].mean())
    rmse_idw = float(np.sqrt(((df_points["t_idw"] - df_points["t_true"]) ** 2).mean()))
    max_err_idw = float(df_points["abs_error_idw"].max())
    bias_idw = float((df_points["t_idw"] - df_points["t_true"]).mean())

    summary = {
        "n_points": int(n_points),
        "skipped_count": len(skipped_points),
        "skipped_points": skipped_points,
        "MAE": mae,
        "RMSE": rmse,
        "max_error": max_error,
        "bias": bias,
        "MAE_idw": mae_idw,
        "RMSE_idw": rmse_idw,
        "max_error_idw": max_err_idw,
        "bias_idw": bias_idw,
        "scenario": chosen_time,
        "method": method,
        "cell_size_m": float(cell_size_m),
        "is_synthetic": is_synthetic,
        "limitation_statement": config.SCIENTIFIC_STATEMENTS[2],
    }

    summary_row = {
        "run_id": run_id,
        "scenario": chosen_time,
        "adm4": "SUMMARY",
        "desa": f"n_points={n_points}",
        "kecamatan": "",
        "lat": np.nan,
        "lon": np.nan,
        "t_true": np.nan,
        "t_est": np.nan,
        "abs_error": mae,
        "sq_error": rmse,
        "method": method,
        "model_config": f"regional_h{int(cell_size_m)}m",
        "t_idw": np.nan,
        "abs_error_idw": mae_idw,
        "interp": "",
        "notes": (
            f"MAE={mae:.4f}; RMSE={rmse:.4f}; max_error={max_error:.4f}; "
            f"bias={bias:.4f}; n_points={n_points}; "
            f"IDW_MAE={mae_idw:.4f}; IDW_RMSE={rmse_idw:.4f}; "
            f"LIMITATION: {config.SCIENTIFIC_STATEMENTS[2]}"
        ),
    }

    df_out = pd.concat([df_points, pd.DataFrame([summary_row])], ignore_index=True)

    csv_path: Path | None = None
    if out_csv_dir is not None:
        out_csv_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_csv_dir / "validation_report.csv"
        df_out.to_csv(csv_path, index=False)

    return {
        "df_points": df_points,
        "df_report": df_out,
        "summary": summary,
        "csv_path": csv_path,
    }
