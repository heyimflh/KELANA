"""Layanan pencarian lokasi (desa, koordinat, kecamatan) dan estimasi suhu titik."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import Point

import config
from src.coordinate_converter import to_geo, to_utm
from src.data_fetcher import load_snapshot_manifest
from src.data_processor import process_snapshot, select_scenario_time
from src.grid_generator import (
    Grid2D,
    NODE_ANCHOR,
    NODE_OUTSIDE,
    load_kebumen_polygons,
)
from src.interpolation import bilinear_interpolate
from src.laplace_model import run_regional_mapping
from src.location_trace import (
    build_location_calculation_trace,
    format_step_by_step_sections,
)
from src.visualization import plot_kebumen_contour

LOCATION_RESULT_COLUMNS = [
    "village",
    "district",
    "lat",
    "lon",
    "forecast_time",
    "t_gauss",
    "t_lu",
    "t_seidel",
    "t_bmkg_anchor",
    "interp",
    "residual",
    "converged",
    "bmkg_humidity",
    "bmkg_wind_speed",
    "bmkg_wind_dir",
    "bmkg_rain",
    "bmkg_cloud",
    "bmkg_weather_desc",
    "model_source",
]


class OutsideStudyAreaError(ValueError):
    """Dilempar apabila koordinat berada di luar poligon Kabupaten Kebumen."""


def _slugify(text: str) -> str:
    """Mengubah nama lokasi menjadi slug berkas yang aman."""
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug or "location"


def parse_decimal_number(raw: str) -> float:
    """Mem-parsing angka desimal yang boleh memakai titik atau koma desimal."""
    cleaned = raw.strip().replace(",", ".")
    try:
        val = float(cleaned)
    except ValueError as exc:
        raise ValueError(f"Format angka koordinat tidak valid: {raw!r}") from exc
    if not np.isfinite(val):
        raise ValueError(f"Koordinat harus bernilai berhingga: {raw!r}")
    return val


def parse_coordinate_pair(coord_str: str) -> tuple[float, float]:
    """Mem-parsing string 'LAT,LON' termasuk dukungan koma desimal."""
    text = coord_str.strip()
    if ";" in text:
        parts = [p.strip() for p in text.split(";") if p.strip()]
    else:
        comma_parts = [p.strip() for p in text.split(",")]
        if len(comma_parts) == 2:
            parts = comma_parts
        elif len(comma_parts) == 4:
            # Kasus dua angka yang keduanya memakai koma desimal: "-7,6065, 109,5142"
            parts = [f"{comma_parts[0]}.{comma_parts[1]}", f"{comma_parts[2]}.{comma_parts[3]}"]
        else:
            parts = text.split()

    if len(parts) != 2:
        raise ValueError(
            f"Format koordinat harus 'LAT,LON' (mis. -7.6065,109.5142), diterima {coord_str!r}."
        )

    lat = parse_decimal_number(parts[0])
    lon = parse_decimal_number(parts[1])
    validate_lat_lon_range(lat, lon)
    return lat, lon


def validate_lat_lon_range(lat: float, lon: float) -> None:
    """Memvalidasi rentang geografis latitude [-90, 90] dan longitude [-180, 180]."""
    if not (-90.0 <= lat <= 90.0):
        raise ValueError(f"Latitude harus di antara -90 dan 90, diterima {lat}.")
    if not (-180.0 <= lon <= 180.0):
        raise ValueError(f"Longitude harus di antara -180 dan 180, diterima {lon}.")


def check_point_in_kebumen(
    lat: float,
    lon: float,
    regency_geom_utm: Any,
) -> tuple[float, float]:
    """Memeriksa apakah (lat, lon) berada di dalam poligon Kebumen dan mengembalikan (x, y) UTM."""
    validate_lat_lon_range(lat, lon)
    x_utm, y_utm = to_utm(float(lon), float(lat))
    if not regency_geom_utm.covers(Point(x_utm, y_utm)):
        raise OutsideStudyAreaError(
            f"Koordinat ({lat:.6f}, {lon:.6f}) berada di luar wilayah studi Kabupaten Kebumen."
        )
    return x_utm, y_utm


def _load_cache_from_dir(cache_dir: Path) -> dict[str, Any] | None:
    """Memuat cache Grid2D dari direktori hasil regional bila tersedia."""
    meta_path = cache_dir / "regional_meta.json"
    npz_path = cache_dir / "regional_solution_cache.npz"
    if not (meta_path.exists() and npz_path.exists()):
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    npz = np.load(npz_path, allow_pickle=False)

    x_coords = npz["x_coords"]
    y_coords = npz["y_coords"]
    X = npz["X"]
    Y = npz["Y"]
    status = npz["status"].astype(object)
    lat_arr = npz["lat"] if npz["lat"].size > 0 else None
    lon_arr = npz["lon"] if npz["lon"].size > 0 else None
    h = float(x_coords[1] - x_coords[0]) if x_coords.size > 1 else config.REGIONAL_CELL_SIZE_M

    solved_grids: dict[str, Grid2D] = {}
    for m_name, key in (
        ("gauss", "values_gauss"),
        ("lu", "values_lu"),
        ("gauss_seidel", "values_gauss_seidel"),
    ):
        vals = npz[key]
        src = np.where(status == NODE_OUTSIDE, "outside", f"laplace_{m_name}")
        solved_grids[m_name] = Grid2D(
            n_rows=int(X.shape[0]),
            n_cols=int(X.shape[1]),
            h=h,
            x_coords=x_coords,
            y_coords=y_coords,
            X=X,
            Y=Y,
            status=status.copy(),
            values=vals,
            source=src.astype(object),
            lat=lat_arr,
            lon=lon_arr,
            is_utm=True,
        )

    has_sys = all(k in npz.files for k in ("A", "b", "unknown_coords"))
    A_arr = npz["A"] if has_sys else None
    b_arr = npz["b"] if has_sys else None
    unk_coords = npz["unknown_coords"] if has_sys else None

    return {
        "meta": meta,
        "solved_grids": solved_grids,
        "A": A_arr,
        "b": b_arr,
        "unknown_coords": unk_coords,
    }


def load_or_run_regional_solution(
    snapshot_path: Path | None = None,
    geojson_path: Path = config.KECAMATAN_GEOJSON,
    adm4_csv: Path | None = None,
    cell_size_m: float = config.REGIONAL_CELL_SIZE_M,
    target_time: str | None = None,
    step: str = "now",
    tol: float = config.GS_TOLERANCE,
    max_iter: int = config.GS_MAX_ITER,
    out_dir: Path = config.RESULTS_DIR,
) -> dict[str, Any]:
    """Memakai ulang solusi regional tersimpan bila skenario & snapshot cocok, atau menghitung baru."""
    gdf_utm, regency_geom_utm, geo_is_synthetic = load_kebumen_polygons(geojson_path)
    gdf_wgs = gdf_utm.to_crs(config.EPSG_GEO)
    regency_wgs = gdf_wgs.dissolve().geometry.iloc[0]

    snap_target = snapshot_path or config.SNAPSHOT_MANIFEST_JSON
    _, manifest = load_snapshot_manifest(snap_target)
    fetched_at = str(manifest.get("fetched_at", ""))
    snap_is_synthetic = bool(manifest.get("is_synthetic", False))
    expected_synth = bool(snap_is_synthetic or geo_is_synthetic)

    # Tentukan scenario_time target yang diinginkan untuk pencocokan cache
    cache_work_dir = out_dir / "csv"
    cache_work_dir.mkdir(parents=True, exist_ok=True)
    tmp_t = cache_work_dir / "_locate_temp.csv"
    tmp_v = cache_work_dir / "_locate_villages.csv"
    proc_meta_file = cache_work_dir / "_locate_proc_meta.json"

    need_reprocess = True
    if proc_meta_file.exists() and tmp_t.exists() and tmp_v.exists():
        try:
            pmeta = json.loads(proc_meta_file.read_text(encoding="utf-8"))
            if (
                pmeta.get("fetched_at") == fetched_at
                and bool(pmeta.get("is_synthetic")) == expected_synth
            ):
                need_reprocess = False
        except Exception:
            need_reprocess = True

    if need_reprocess:
        process_snapshot(
            snapshot_path=snap_target,
            adm4_csv=adm4_csv,
            out_temp_csv=tmp_t,
            out_villages_csv=tmp_v,
            kebumen_polygon=regency_wgs,
        )
        proc_meta_file.write_text(
            json.dumps({"fetched_at": fetched_at, "is_synthetic": expected_synth}),
            encoding="utf-8",
        )
    df_temp = pd.read_csv(tmp_t)
    df_villages = pd.read_csv(tmp_v)
    desired_time, scen_df, _ = select_scenario_time(df_temp, target_time=target_time, step=step)

    # Cari cache di out_dir/csv dan out_dir/runs/*/csv
    candidate_dirs = [cache_work_dir]
    runs_dir = out_dir / "runs"
    if runs_dir.exists():
        for run_sub in sorted(runs_dir.iterdir(), reverse=True):
            if (run_sub / "csv" / "regional_meta.json").exists():
                candidate_dirs.append(run_sub / "csv")

    for cdir in candidate_dirs:
        loaded = _load_cache_from_dir(cdir)
        if loaded is None:
            continue
        meta = loaded["meta"]
        s_metrics = meta.get("solver_metrics")
        has_metrics = isinstance(s_metrics, dict) and all(
            k in s_metrics for k in ("gauss", "lu", "gauss_seidel")
        )
        has_system = loaded.get("A") is not None and loaded.get("b") is not None and loaded.get("unknown_coords") is not None
        if (
            has_metrics
            and has_system
            and meta.get("scenario_time") == desired_time
            and meta.get("fetched_at") == fetched_at
            and abs(float(meta.get("cell_size_m", -1)) - float(cell_size_m)) < 1e-6
            and bool(meta.get("is_synthetic")) == expected_synth
        ):
            return {
                "reused_cache": True,
                "scenario_time": desired_time,
                "is_synthetic": expected_synth,
                "gdf_utm": gdf_utm,
                "regency_geom_utm": regency_geom_utm,
                "villages_df": df_villages,
                "scenario_df": scen_df,
                "solved_grids": loaded["solved_grids"],
                "A": loaded["A"],
                "b": loaded["b"],
                "unknown_coords": loaded["unknown_coords"],
                "tol": float(tol),
                "max_iter": int(max_iter),
                "gauss_residual": float(meta["gauss_residual"]),
                "gs_iterations": meta.get("gs_iterations"),
                "all_converged": bool(meta.get("all_converged", True)),
                "solver_metrics": s_metrics,
            }

    # Tidak ada cache cocok -> jalankan model regional sekali dan simpan cache
    reg_res = run_regional_mapping(
        snapshot_path=snap_target,
        geojson_path=geojson_path,
        adm4_csv=adm4_csv,
        cell_size_m=cell_size_m,
        target_time=target_time,
        step=step,
        tol=tol,
        max_iter=max_iter,
        repeats=1,
        out_csv_dir=cache_work_dir,
        out_plot_dir=out_dir / "plots",
        make_plot=False,
    )
    gs_res = reg_res["methods"]["gauss_seidel"]["result"]
    gauss_res = reg_res["methods"]["gauss"]["result"]
    lu_res = reg_res["methods"]["lu"]["result"]
    solver_metrics = {
        m_name: {
            "time_s": float(info["time_median_s"]),
            "residual_inf": float(info["result"].residual_inf),
            "ea": float(info["Ea"]),
            "er_pct": float(info["Er"] * 100.0),
            "iterations": int(info["result"].iterations) if info["result"].iterations is not None else None,
            "converged": bool(info["result"].converged),
        }
        for m_name, info in reg_res["methods"].items()
    }
    inv_map = reg_res["inverse_map"]
    unk_coords = np.array(
        [inv_map[k] for k in range(reg_res["b"].shape[0])],
        dtype=np.int32,
    )

    return {
        "reused_cache": False,
        "scenario_time": reg_res["scenario_time"],
        "is_synthetic": reg_res["is_synthetic"],
        "gdf_utm": gdf_utm,
        "regency_geom_utm": regency_geom_utm,
        "villages_df": df_villages,
        "scenario_df": reg_res["scenario_df"],
        "solved_grids": reg_res["solved_grids"],
        "A": reg_res["A"],
        "b": reg_res["b"],
        "unknown_coords": unk_coords,
        "tol": float(tol),
        "max_iter": int(max_iter),
        "gauss_residual": float(gauss_res.residual_inf),
        "gs_iterations": gs_res.iterations,
        "all_converged": bool(gauss_res.converged and lu_res.converged and gs_res.converged),
        "solver_metrics": solver_metrics,
    }


def _find_district_at_utm(x_utm: float, y_utm: float, gdf_utm: Any) -> str:
    """Mencari nama kecamatan yang melingkupi koordinat UTM tertentu."""
    pt = Point(x_utm, y_utm)
    for _, row in gdf_utm.iterrows():
        if row.geometry.covers(pt):
            return str(row["kecamatan"])
    return "-"


def _estimate_at_utm(
    x_utm: float,
    y_utm: float,
    bundle: dict[str, Any],
) -> tuple[float, float, float, str]:
    """Menginterpolasi suhu titik UTM pada grid solusi Gauss, LU, dan Gauss-Seidel."""
    grids = bundle["solved_grids"]
    t_gauss, interp_mode = bilinear_interpolate(grids["gauss"], x_utm, y_utm)
    t_lu, _ = bilinear_interpolate(grids["lu"], x_utm, y_utm)
    t_gs, _ = bilinear_interpolate(grids["gauss_seidel"], x_utm, y_utm)
    return t_gauss, t_lu, t_gs, interp_mode


def _save_location_csv(
    record: dict[str, Any],
    slug: str,
    out_dir: Path,
) -> Path:
    """Menyimpan hasil estimasi lokasi ke results/locations/<slug>_result.csv."""
    loc_dir = out_dir / "locations"
    loc_dir.mkdir(parents=True, exist_ok=True)
    csv_path = loc_dir / f"{slug}_result.csv"
    df = pd.DataFrame([record], columns=LOCATION_RESULT_COLUMNS)
    df.to_csv(csv_path, index=False)
    return csv_path


def _extract_bmkg_extra(row: pd.Series | None) -> dict[str, Any]:
    """Mengambil kolom tambahan BMKG bila ada."""
    keys = (
        "bmkg_humidity",
        "bmkg_wind_speed",
        "bmkg_wind_dir",
        "bmkg_rain",
        "bmkg_cloud",
        "bmkg_weather_desc",
    )
    if row is None:
        return {k: np.nan for k in keys}
    return {k: row[k] if k in row.index else np.nan for k in keys}


def locate_by_village(
    query: str,
    bundle: dict[str, Any],
    out_dir: Path = config.RESULTS_DIR,
) -> dict[str, Any]:
    """Mengestimasi suhu untuk satu desa/kelurahan berdasarkan kode ADM4 atau nama desa."""
    villages_df = bundle["villages_df"]
    q_clean = query.strip()
    if not q_clean:
        raise ValueError("Nama atau kode ADM4 desa tidak boleh kosong.")

    exact_adm4 = villages_df[villages_df["adm4"].astype(str).str.lower() == q_clean.lower()]
    if not exact_adm4.empty:
        matched = exact_adm4.iloc[0]
    else:
        exact_name = villages_df[villages_df["desa"].astype(str).str.lower() == q_clean.lower()]
        if len(exact_name) == 1:
            matched = exact_name.iloc[0]
        elif len(exact_name) > 1:
            choices = [f"{r['desa']} ({r['kecamatan']}, {r['adm4']})" for _, r in exact_name.iterrows()]
            raise ValueError(f"Nama desa ambigu '{query}'. Gunakan ADM4 salah satu dari: {', '.join(choices)}")
        else:
            partial = villages_df[villages_df["desa"].astype(str).str.lower().str.contains(q_clean.lower(), regex=False)]
            if partial.empty:
                raise ValueError(f"Desa/ADM4 '{query}' tidak ditemukan pada basis data desa.")
            if len(partial) > 1:
                choices = [f"{r['desa']} ({r['kecamatan']}, {r['adm4']})" for _, r in partial.head(5).iterrows()]
                raise ValueError(f"Pencarian '{query}' cocok dengan beberapa desa: {', '.join(choices)}")
            matched = partial.iloc[0]

    adm4 = str(matched["adm4"])
    village_name = str(matched["desa"])
    district_name = str(matched["kecamatan"])
    lat = float(matched["latitude"])
    lon = float(matched["longitude"])
    x_utm = float(matched["easting_m"])
    y_utm = float(matched["northing_m"])

    t_gauss, t_lu, t_gs, interp_mode = _estimate_at_utm(x_utm, y_utm, bundle)

    # Cari apakah desa ini memiliki nilai anchor BMKG pada waktu skenario
    scen_df = bundle["scenario_df"]
    scen_match = scen_df[scen_df["adm4"].astype(str) == adm4]
    if not scen_match.empty:
        scen_row = scen_match.iloc[0]
        t_bmkg_anchor: float | None = float(scen_row["temperature_c"])
        extra = _extract_bmkg_extra(scen_row)
    else:
        t_bmkg_anchor = None
        extra = _extract_bmkg_extra(None)

    record = {
        "village": village_name,
        "district": district_name,
        "lat": lat,
        "lon": lon,
        "forecast_time": bundle["scenario_time"],
        "t_gauss": t_gauss,
        "t_lu": t_lu,
        "t_seidel": t_gs,
        "t_bmkg_anchor": t_bmkg_anchor if t_bmkg_anchor is not None else np.nan,
        "interp": interp_mode,
        "residual": bundle["gauss_residual"],
        "converged": bundle["all_converged"],
        **extra,
        "model_source": "SYNTHETIC_FIXTURE" if bundle["is_synthetic"] else config.BMKG_ATTRIBUTION,
    }
    slug = _slugify(f"{village_name}_{district_name}")
    csv_path = _save_location_csv(record, slug, out_dir)
    calc_trace = build_location_calculation_trace(x_utm, y_utm, bundle)
    return {
        "mode": "village",
        "adm4": adm4,
        "x_utm": x_utm,
        "y_utm": y_utm,
        "record": record,
        "gs_iterations": bundle["gs_iterations"],
        "solver_metrics": bundle["solver_metrics"],
        "calc_trace": calc_trace,
        "reused_cache": bundle["reused_cache"],
        "is_synthetic": bundle["is_synthetic"],
        "csv_path": csv_path,
    }


def locate_by_coordinate(
    lat: float,
    lon: float,
    bundle: dict[str, Any],
    out_dir: Path = config.RESULTS_DIR,
) -> dict[str, Any]:
    """Mengestimasi suhu untuk koordinat (lat, lon) setelah uji point-in-polygon Kebumen."""
    x_utm, y_utm = check_point_in_kebumen(lat, lon, bundle["regency_geom_utm"])
    district_name = _find_district_at_utm(x_utm, y_utm, bundle["gdf_utm"])
    t_gauss, t_lu, t_gs, interp_mode = _estimate_at_utm(x_utm, y_utm, bundle)
    extra = _extract_bmkg_extra(None)

    record = {
        "village": f"Koordinat ({lat:.5f}, {lon:.5f})",
        "district": district_name,
        "lat": float(lat),
        "lon": float(lon),
        "forecast_time": bundle["scenario_time"],
        "t_gauss": t_gauss,
        "t_lu": t_lu,
        "t_seidel": t_gs,
        "t_bmkg_anchor": np.nan,
        "interp": interp_mode,
        "residual": bundle["gauss_residual"],
        "converged": bundle["all_converged"],
        **extra,
        "model_source": "SYNTHETIC_FIXTURE" if bundle["is_synthetic"] else config.BMKG_ATTRIBUTION,
    }
    slug = _slugify(f"coord_{lat:.4f}_{lon:.4f}")
    csv_path = _save_location_csv(record, slug, out_dir)
    calc_trace = build_location_calculation_trace(x_utm, y_utm, bundle)
    return {
        "mode": "coordinate",
        "adm4": None,
        "x_utm": x_utm,
        "y_utm": y_utm,
        "record": record,
        "gs_iterations": bundle["gs_iterations"],
        "solver_metrics": bundle["solver_metrics"],
        "calc_trace": calc_trace,
        "reused_cache": bundle["reused_cache"],
        "is_synthetic": bundle["is_synthetic"],
        "csv_path": csv_path,
    }


def resolve_district_representative_point(
    district_name: str,
    gdf_utm: Any,
    villages_df: pd.DataFrame,
) -> tuple[str, Any, float, float, float, float, str]:
    """Menentukan poligon kecamatan dan titik representatif (rata2 desa -> fallback representative_point)."""
    q = district_name.strip().lower()
    if not q:
        raise ValueError("Nama kecamatan tidak boleh kosong.")

    exact = gdf_utm[gdf_utm["kecamatan"].astype(str).str.lower() == q]
    if len(exact) >= 1:
        matched_row = exact.iloc[0]
    else:
        partial = gdf_utm[gdf_utm["kecamatan"].astype(str).str.lower().str.contains(q, regex=False)]
        if partial.empty:
            available = ", ".join(sorted(gdf_utm["kecamatan"].astype(str).unique()))
            raise ValueError(f"Kecamatan '{district_name}' tidak ditemukan. Pilihan: {available}")
        if len(partial) > 1:
            choices = ", ".join(partial["kecamatan"].astype(str).tolist())
            raise ValueError(f"Nama kecamatan '{district_name}' ambigu: {choices}")
        matched_row = partial.iloc[0]

    canonical_name = str(matched_row["kecamatan"])
    poly_utm = matched_row.geometry

    # Rata-rata koordinat desa di dalam kecamatan (FR-LOC-04 / KD-11)
    v_sub = villages_df[villages_df["kecamatan"].astype(str).str.lower() == canonical_name.lower()]
    if not v_sub.empty:
        mean_x = float(v_sub["easting_m"].mean())
        mean_y = float(v_sub["northing_m"].mean())
        if poly_utm.covers(Point(mean_x, mean_y)):
            rep_lon, rep_lat = to_geo(mean_x, mean_y)
            return canonical_name, poly_utm, mean_x, mean_y, rep_lat, rep_lon, "village_mean"

    # Cadangan: representative_point() dijamin di dalam poligon kecamatan
    rep_pt = poly_utm.representative_point()
    rep_x, rep_y = float(rep_pt.x), float(rep_pt.y)
    rep_lon, rep_lat = to_geo(rep_x, rep_y)
    return canonical_name, poly_utm, rep_x, rep_y, rep_lat, rep_lon, "polygon_representative_point"


def locate_by_district(
    district_name: str,
    bundle: dict[str, Any],
    distribution: bool = False,
    out_dir: Path = config.RESULTS_DIR,
    make_plot: bool = True,
) -> dict[str, Any]:
    """Mengestimasi suhu titik representatif atau distribusi suhu seluruh wilayah kecamatan."""
    (
        canonical_name,
        poly_utm,
        rep_x,
        rep_y,
        rep_lat,
        rep_lon,
        rep_source,
    ) = resolve_district_representative_point(
        district_name, bundle["gdf_utm"], bundle["villages_df"]
    )
    t_gauss, t_lu, t_gs, interp_mode = _estimate_at_utm(rep_x, rep_y, bundle)
    extra = _extract_bmkg_extra(None)

    record = {
        "village": f"Titik Representatif ({rep_source})",
        "district": canonical_name,
        "lat": rep_lat,
        "lon": rep_lon,
        "forecast_time": bundle["scenario_time"],
        "t_gauss": t_gauss,
        "t_lu": t_lu,
        "t_seidel": t_gs,
        "t_bmkg_anchor": np.nan,
        "interp": interp_mode,
        "residual": bundle["gauss_residual"],
        "converged": bundle["all_converged"],
        **extra,
        "model_source": "SYNTHETIC_FIXTURE" if bundle["is_synthetic"] else config.BMKG_ATTRIBUTION,
    }
    slug = _slugify(f"kec_{canonical_name}")
    csv_path = _save_location_csv(record, slug, out_dir)

    dist_summary: dict[str, Any] | None = None
    dist_csv_path: Path | None = None
    dist_plot_path: Path | None = None

    if distribution:
        gauss_grid: Grid2D = bundle["solved_grids"]["gauss"]
        pts = shapely.points(gauss_grid.X, gauss_grid.Y)
        in_dist = shapely.covers(poly_utm, pts) & (gauss_grid.status != NODE_OUTSIDE) & np.isfinite(gauss_grid.values)

        if np.any(in_dist):
            sub_grid = gauss_grid.copy()
            sub_grid.status[~in_dist] = NODE_OUTSIDE
            sub_grid.values[~in_dist] = np.nan
            dist_df = sub_grid.to_dataframe()
            dist_df = dist_df[dist_df["status"] != NODE_OUTSIDE].reset_index(drop=True)
            temps = dist_df["temperature_c"].to_numpy(dtype=float)
            dist_summary = {
                "node_count": int(len(dist_df)),
                "anchor_count": int(np.sum(dist_df["status"] == NODE_ANCHOR)),
                "temp_min_c": float(np.min(temps)),
                "temp_mean_c": float(np.mean(temps)),
                "temp_max_c": float(np.max(temps)),
            }
            loc_dir = out_dir / "locations"
            loc_dir.mkdir(parents=True, exist_ok=True)
            dist_csv_path = loc_dir / f"{slug}_distribution.csv"
            dist_df.to_csv(dist_csv_path, index=False)

            if make_plot and np.sum(in_dist) >= 4:
                dist_plot_path = plot_kebumen_contour(
                    sub_grid,
                    out_path=loc_dir / f"{slug}_contour.png",
                    scenario_time=bundle["scenario_time"],
                    regency_geom_utm=poly_utm,
                    is_synthetic=bundle["is_synthetic"],
                    title=f"Distribusi Suhu {canonical_name}",
                )
        else:
            dist_summary = {
                "node_count": 0,
                "anchor_count": 0,
                "temp_min_c": t_gauss,
                "temp_mean_c": t_gauss,
                "temp_max_c": t_gauss,
            }

    calc_trace = build_location_calculation_trace(rep_x, rep_y, bundle)
    return {
        "mode": "district",
        "adm4": None,
        "district_name": canonical_name,
        "rep_source": rep_source,
        "x_utm": rep_x,
        "y_utm": rep_y,
        "record": record,
        "distribution": dist_summary,
        "distribution_csv_path": dist_csv_path,
        "distribution_plot_path": dist_plot_path,
        "gs_iterations": bundle["gs_iterations"],
        "solver_metrics": bundle["solver_metrics"],
        "calc_trace": calc_trace,
        "reused_cache": bundle["reused_cache"],
        "is_synthetic": bundle["is_synthetic"],
        "csv_path": csv_path,
    }


def _fmt_pairwise_diff(label: str, val_a: float, val_b: float) -> str:
    """Memformat perbandingan selisih dua metode secara bertanda, absolut, dan persen."""
    diff = val_a - val_b
    abs_diff = abs(diff)
    denom = max(abs(val_a), abs(val_b), 1e-12)
    pct_diff = (abs_diff / denom) * 100.0
    return (
        f"  {label:<32}: {diff:+.3e} °C  "
        f"(|Delta| = {abs_diff:.3e} °C | Selisih Rel = {pct_diff:.3e} %)"
    )


def format_location_result(res: dict[str, Any]) -> str:
    """Memformat langkah penyelesaian numerik runtut dan hasil akhir Location Search."""
    r = res["record"]
    anchor_val = r["t_bmkg_anchor"]
    has_anchor = anchor_val is not None and not (isinstance(anchor_val, float) and np.isnan(anchor_val))
    conv_str = "SUCCESS" if r["converged"] else "FAILED"
    gs_iter = res.get("gs_iterations")
    metrics = res.get("solver_metrics") or {}

    t_gauss = float(r["t_gauss"])
    t_lu = float(r["t_lu"])
    t_seidel = float(r["t_seidel"])

    def _fmt_row(label: str, temp_val: float, key: str, note: str) -> str:
        m = metrics.get(key) or {}
        er_pct = m.get("er_pct")
        er_str = f"{float(er_pct):.3e} %" if er_pct is not None else "-"
        res_val = m.get("residual_inf")
        if res_val is None and key == "gauss":
            res_val = r["residual"]
        res_str = f"{float(res_val):.3e}" if res_val is not None else "-"
        t_s = m.get("time_s")
        time_str = f"{float(t_s) * 1000.0:.2f} ms" if t_s is not None else "-"
        return (
            f" {label:<14} | {temp_val:>21.15f} | {er_str:<13} | "
            f"{res_str:<10} | {time_str:>9} | {note}"
        )

    width = 92
    sep_eq = "=" * width
    sep_dash = "-" * width

    x_utm = res.get("x_utm")
    y_utm = res.get("y_utm")
    coord_utm_txt = (
        f"  (UTM 49S: {float(x_utm):.1f} m, {float(y_utm):.1f} m)"
        if x_utm is not None and y_utm is not None
        else ""
    )

    lines = [
        sep_eq,
        "KELANA - LOCATION RESULT & LANGKAH PENYELESAIAN NUMERIK".center(width),
        sep_eq,
        "INFORMASI LOKASI",
        f"  Desa / Kecamatan        : {r['village']} / {r['district']}",
        f"  Kabupaten / Provinsi    : {'SYNTHETIC Kebumen' if res['is_synthetic'] else 'Kabupaten Kebumen'} / Jawa Tengah",
        f"  Koordinat (Lat, Lon)    : {r['lat']:.6f}, {r['lon']:.6f}{coord_utm_txt}",
        f"  Waktu Prakiraan BMKG    : {r['forecast_time']} WIB",
        "",
    ]

    calc_trace = res.get("calc_trace")
    if calc_trace is not None:
        lines.extend(format_step_by_step_sections(calc_trace, metrics, width=width))
        lines.append("")

    gs_note = f"{gs_iter} iter" if gs_iter is not None else "Iteratif"
    lines.extend(
        [
            sep_eq,
            "[TAHAP 4] HASIL AKHIR, GALAT, WAKTU & SELISIH KETIGA METODE".center(width),
            sep_eq,
            "RINGKASAN ESTIMASI",
            f"  Estimated Temperature   : {t_gauss:.2f} °C  (Metode Utama: Eliminasi Gauss)",
        ]
    )
    if has_anchor:
        lines.append(f"  BMKG Forecast (anchor)  : {float(anchor_val):.2f} °C")
    lines.extend(
        [
            "  Model                   : 2D Laplace Equation (regional)",
            f"  Interpolation           : {r['interp']}",
            f"  Status Konvergensi      : {conv_str} (Iterasi Gauss-Seidel: {gs_iter if gs_iter is not None else '-'})",
            "",
            "TABEL HASIL AKHIR TIAP METODE (PRESISI PENUH 15 DESIMAL)",
            sep_dash,
            f" {'Metode':<14} | {'Hasil Akhir Suhu (°C)':<21} | {'Galat Rel (%)':<13} | {'Residual':<10} | {'Waktu':>9} | {'Ket.'}",
            sep_dash,
            _fmt_row("Gauss (Utama)", t_gauss, "gauss", "Langsung"),
            _fmt_row("LU Doolittle", t_lu, "lu", "Langsung"),
            _fmt_row("Gauss-Seidel", t_seidel, "gauss_seidel", gs_note),
            sep_dash,
            "",
            "PERBANDINGAN SELISIH HASIL AKHIR ANTAR-METODE",
            _fmt_pairwise_diff("1. Gauss vs LU Doolittle", t_gauss, t_lu),
            _fmt_pairwise_diff("2. Gauss vs Gauss-Seidel", t_gauss, t_seidel),
            _fmt_pairwise_diff("3. LU Doolittle vs Gauss-Seidel", t_lu, t_seidel),
            "  Catatan : - Gauss dan LU Doolittle sama-sama metode langsung 64-bit, sehingga",
            "              selisihnya berada pada batas presisi mesin (~0 s.d. 1e-14 °C).",
            "            - Gauss-Seidel berhenti iteratif pada toleransi 1e-6, sehingga muncul",
            "              selisih riil terhadap metode langsung pada digit desimal ke-8 s.d. ke-15.",
        ]
    )
    if res.get("distribution") is not None:
        d = res["distribution"]
        lines.extend(
            [
                "",
                "DISTRIBUSI SUHU KECAMATAN",
                f"  Simpul / Anchor         : {d['node_count']} simpul ({d['anchor_count']} anchor)",
                f"  Min / Mean / Max        : {d['temp_min_c']:.2f} / {d['temp_mean_c']:.2f} / {d['temp_max_c']:.2f} °C",
            ]
        )

    lines.extend(["", "OTHER BMKG INFORMATION (Data BMKG, bukan hasil estimasi Laplace)"])
    hu = r.get("bmkg_humidity")
    ws = r.get("bmkg_wind_speed")
    wd = r.get("bmkg_wind_dir")
    rain = r.get("bmkg_rain")
    cloud = r.get("bmkg_cloud")
    desc = r.get("bmkg_weather_desc")
    has_extra = any(
        v is not None and not (isinstance(v, float) and np.isnan(v)) and str(v) != ""
        for v in (hu, ws, wd, rain, cloud, desc)
    )
    if has_extra:
        lines.append(
            f"  Kelembapan: {hu if pd.notna(hu) else '-'}% | Angin: {ws if pd.notna(ws) else '-'} ({wd or '-'}) | "
            f"Hujan: {rain if pd.notna(rain) else '-'} | Awan: {cloud if pd.notna(cloud) else '-'}% | {desc or '-'}"
        )
    else:
        lines.append("  Tidak tersedia untuk titik non-stasiun/non-anchor.")

    lines.append(sep_eq)
    lines.append(f"[OK] Result saved: {res['csv_path']}")
    if res.get("distribution_csv_path"):
        lines.append(f"[OK] District distribution CSV: {res['distribution_csv_path']}")
    if res.get("distribution_plot_path"):
        lines.append(f"[OK] District contour PNG: {res['distribution_plot_path']}")
    if res["is_synthetic"]:
        lines.append("[PERINGATAN] Estimasi berbasis fixture SYNTHETIC, bukan data BMKG nyata.")
    return "\n".join(lines)
