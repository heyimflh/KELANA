"""Titik masuk utama aplikasi CLI KELANA."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

import config
from src.data_fetcher import (
    fetch_bmkg_snapshot,
    validate_adm4_csv,
)
from src.data_processor import process_snapshot
from src.evaluation import run_benchmark, run_compare
from src.laplace_model import run_laplace_1d_comparison, run_regional_mapping
from src.location_service import (
    OutsideStudyAreaError,
    format_location_result,
    load_or_run_regional_solution,
    locate_by_coordinate,
    locate_by_district,
    locate_by_village,
    parse_coordinate_pair,
)
from src.validation import run_leave_one_out


def setup_logging(verbose: bool = False) -> None:
    """Mengonfigurasi logging dasar ke konsol."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def _format_vector(vec: np.ndarray) -> str:
    """Memformat vektor numerik menjadi string ringkas yang rapi."""
    return "[" + ", ".join(f"{val:.6g}" for val in vec) + "]"


def handle_demo1d(args: argparse.Namespace) -> int:
    """Menjalankan demonstrasi kasus Laplace 1D pada ketiga solver."""
    try:
        report = run_laplace_1d_comparison(
            T_left=args.t_left,
            T_right=args.t_right,
            m=args.points,
            repeats=args.repeats,
            tol=args.tol,
            max_iter=args.max_iter,
        )
    except ValueError as exc:
        print(f"[GAGAL] Parameter tidak valid: {exc}", file=sys.stderr)
        return config.EXIT_INVALID_ARGS

    print("=" * 68)
    print("KELANA — DEMO LAPLACE 1D (Kasus Uji Dasar)")
    print("=" * 68)
    print(
        f"Batas kiri T0 = {report['T_left']} °C | "
        f"Batas kanan T{report['m'] + 1} = {report['T_right']} °C | "
        f"Interior m = {report['m']}"
    )
    print(f"Solusi Analitik         : {_format_vector(report['x_analytic'])}")
    print(f"Acuan (numpy.linalg)    : {_format_vector(report['x_ref'])}")
    print("-" * 68)
    print(
        f"{'Metode':<14} {'Solusi':<22} {'Ea':<11} {'Residual':<11} {'Median (ms)':<12} {'Iter'}"
    )
    print("-" * 68)

    all_converged = True
    for item in report["methods"]:
        res = item["result"]
        if not res.converged:
            all_converged = False
        iter_str = str(res.iterations) if res.iterations is not None else "-"
        print(
            f"{item['method']:<14} "
            f"{_format_vector(res.x):<22} "
            f"{item['Ea']:<11.2e} "
            f"{res.residual_inf:<11.2e} "
            f"{item['time_median_s'] * 1000.0:<12.4f} "
            f"{iter_str}"
        )
    print("=" * 68)
    return config.EXIT_SUCCESS if all_converged else config.EXIT_NUMERICAL_FAILURE


def handle_fetch(args: argparse.Namespace) -> int:
    """Menjalankan pengambilan data BMKG atau validasi/pemuatan snapshot offline."""
    adm4_path = args.adm4 or config.ADM4_CSV
    if args.validate_only:
        report = validate_adm4_csv(adm4_path)
        print(f"Validasi {report['path']}: valid={report['valid']}, baris={report['row_count']}")
        for warn in report["warnings"]:
            print(f"[PERINGATAN] {warn}")
        for err in report["errors"]:
            print(f"[GAGAL] {err}", file=sys.stderr)
        return config.EXIT_SUCCESS if report["valid"] else config.EXIT_EMPTY_OR_INVALID_DATA

    offline = args.offline or (args.source == "snapshot")
    try:
        manifest = fetch_bmkg_snapshot(
            adm4_csv=adm4_path,
            raw_dir=args.raw_dir or config.RAW_DATA_DIR,
            offline=offline,
            snapshot_path=args.snapshot,
            timeout_s=config.REQUEST_TIMEOUT_S,
        )
    except FileNotFoundError as exc:
        print(f"[GAGAL] {exc}", file=sys.stderr)
        return config.EXIT_EMPTY_OR_INVALID_DATA
    except ValueError as exc:
        print(f"[GAGAL] Data masukan tidak valid: {exc}", file=sys.stderr)
        return config.EXIT_EMPTY_OR_INVALID_DATA
    except Exception as exc:
        print(f"[GAGAL] Kesalahan pengambilan data BMKG: {exc}", file=sys.stderr)
        return config.EXIT_NETWORK_ERROR

    print("=" * 68)
    print("KELANA — DATA ACQUISITION (BMKG)")
    print("=" * 68)
    print(f"Mode           : {'Offline Snapshot' if offline else 'Live BMKG API'}")
    print(f"Waktu ambil    : {manifest.get('fetched_at', '-')}")
    print(f"Sintetis       : {manifest.get('is_synthetic', False)}")
    print(
        f"Cakupan ADM4   : {manifest.get('success_count', 0)} sukses / "
        f"{manifest.get('failure_count', 0)} gagal (total {manifest.get('total_requested', 0)})"
    )
    print(f"Atribusi       : {manifest.get('attribution', config.BMKG_ATTRIBUTION)}")
    print("=" * 68)
    return config.EXIT_SUCCESS


def handle_process(args: argparse.Namespace) -> int:
    """Memproses snapshot JSON BMKG menjadi CSV bersih dan basis data desa."""
    try:
        summary = process_snapshot(
            snapshot_path=args.snapshot or config.SNAPSHOT_MANIFEST_JSON,
            adm4_csv=args.adm4 or config.ADM4_CSV,
            out_temp_csv=args.out_temp or config.TEMPERATURE_CSV,
            out_villages_csv=args.out_villages or config.VILLAGES_CSV,
        )
    except FileNotFoundError as exc:
        print(f"[GAGAL] {exc}", file=sys.stderr)
        return config.EXIT_EMPTY_OR_INVALID_DATA
    except ValueError as exc:
        print(f"[GAGAL] Data tidak valid: {exc}", file=sys.stderr)
        return config.EXIT_EMPTY_OR_INVALID_DATA

    print("=" * 68)
    print("KELANA — DATA PROCESSING")
    print("=" * 68)
    print(f"Snapshot         : {summary['snapshot_manifest']}")
    print(f"Sintetis         : {summary['is_synthetic']}")
    print(f"Baris terparsing : {summary['total_parsed_rows']}")
    print(f"Baris valid      : {summary['valid_rows']} (dibuang: {summary['excluded_count']}, duplikat: {summary['dedup_removed']})")
    print(f"Desa unik        : {summary['village_count']}")
    print(f"CSV suhu         : {summary['temperature_csv']}")
    print(f"CSV desa         : {summary['villages_csv']}")
    print("Waktu prakiraan tersedia:")
    for _, row in summary["available_times"].iterrows():
        print(f"  - {row['local_datetime']} ({int(row['valid_points'])} titik valid)")
    for warn in summary["warnings"]:
        print(f"[PERINGATAN] {warn}")
    print("=" * 68)
    return config.EXIT_SUCCESS


def handle_map(args: argparse.Namespace) -> int:
    """Menjalankan pemetaan regional seluruh wilayah studi Kebumen."""
    out_dir: Path = args.out or config.RESULTS_DIR
    csv_dir = out_dir / "csv"
    plot_dir = out_dir / "plots"

    def _progress(step_idx: int, total: int, msg: str) -> None:
        print(f"[{step_idx}/{total}] {msg}...")

    try:
        result = run_regional_mapping(
            snapshot_path=args.snapshot or config.SNAPSHOT_MANIFEST_JSON,
            geojson_path=args.geojson or config.KECAMATAN_GEOJSON,
            adm4_csv=args.adm4,
            cell_size_m=args.cell_size,
            target_time=args.target_time,
            step=args.step,
            tol=args.tol,
            max_iter=args.max_iter,
            repeats=args.repeats,
            out_csv_dir=csv_dir,
            out_plot_dir=plot_dir,
            make_plot=not args.no_plot,
            progress_cb=_progress,
        )
    except FileNotFoundError as exc:
        print(f"[GAGAL] Berkas tidak ditemukan: {exc}", file=sys.stderr)
        return config.EXIT_EMPTY_OR_INVALID_DATA
    except ValueError as exc:
        msg = str(exc)
        if "singular" in msg.lower() or "tanpa anchor" in msg.lower():
            print(f"[GAGAL] Kegagalan model numerik: {msg}", file=sys.stderr)
            return config.EXIT_NUMERICAL_FAILURE
        print(f"[GAGAL] Data tidak valid: {msg}", file=sys.stderr)
        return config.EXIT_EMPTY_OR_INVALID_DATA

    stats = result["anchor_stats"]
    summary = result["summary_stats"]
    print("=" * 68)
    print("KELANA — REGIONAL TEMPERATURE MAPPING")
    print("=" * 68)
    print(f"Waktu skenario : {result['scenario_time']} WIB")
    print(f"Resolusi grid  : h = {result['cell_size_m']:.0f} m | Domain V = {stats['domain_nodes_count']} simpul")
    print(
        f"Anchor / Unk   : {stats['anchor_count']} anchor / {stats['unknown_count']} unknown "
        f"(rasio {stats['anchor_unknown_ratio']:.3f})"
    )
    print(
        f"Jarak snap (m) : min={stats['snap_distance_min_m']:.1f}, "
        f"rata2={stats['snap_distance_mean_m']:.1f}, maks={stats['snap_distance_max_m']:.1f} "
        f"(dibuang={stats['dropped_count']})"
    )
    print(
        f"Suhu wilayah   : min={summary['temp_min_c']:.2f} °C | "
        f"rata2={summary['temp_mean_c']:.2f} °C | maks={summary['temp_max_c']:.2f} °C"
    )
    print(f"CSV hasil      : {result['temperature_results_csv']}")
    if result["contour_plot_path"]:
        print(f"Peta kontur    : {result['contour_plot_path']}")
    print(f"Atribusi       : {config.BMKG_ATTRIBUTION}")
    if result["is_synthetic"]:
        print("[PERINGATAN] Hasil ini menggunakan fixture SYNTHETIC, bukan data BMKG nyata.")
    print("=" * 68)
    return config.EXIT_SUCCESS


def handle_compare(args: argparse.Namespace) -> int:
    """Membandingkan tiga solver pada satu grid (kanonik atau regional)."""
    out_dir: Path = args.out or config.RESULTS_DIR
    try:
        res = run_compare(
            config_name=args.config_type,
            grid_n=args.grid,
            cell_size_m=args.cell_size,
            bc=args.bc,
            snapshot_path=args.snapshot,
            geojson_path=args.geojson or config.KECAMATAN_GEOJSON,
            target_time=args.target_time,
            step=args.step,
            repeats=args.repeats,
            tol=args.tol,
            max_iter=args.max_iter,
            out_csv_dir=out_dir / "csv",
            out_plot_dir=out_dir / "plots",
            make_plot=not args.no_plot,
        )
    except FileNotFoundError as exc:
        print(
            f"[GAGAL] Berkas data tidak ditemukan: {exc}. "
            "Sertakan --snapshot/--geojson atau gunakan --bc synthetic untuk kanonik.",
            file=sys.stderr,
        )
        return config.EXIT_EMPTY_OR_INVALID_DATA
    except ValueError as exc:
        print(f"[GAGAL] Parameter atau model tidak valid: {exc}", file=sys.stderr)
        return config.EXIT_INVALID_ARGS

    print("=" * 78)
    print(f"KELANA — PERBANDINGAN METODE ({args.config_type.upper()} | n={res['unknowns']})")
    print("=" * 78)
    print(f"Skenario : {res['scenario']}")
    print(
        f"{'Metode':<14} {'Median (ms)':<13} {'Iter':<8} {'Conv':<7} {'Ea':<11} {'Er':<11} {'Residual'}"
    )
    print("-" * 78)
    for _, row in res["df"].iterrows():
        iter_s = "-" if pd_isna(row["iterations"]) else str(int(row["iterations"]))
        print(
            f"{row['method']:<14} "
            f"{row['time_median_s'] * 1000.0:<13.4f} "
            f"{iter_s:<8} "
            f"{str(bool(row['converged'])):<7} "
            f"{row['Ea']:<11.2e} "
            f"{row['Er']:<11.2e} "
            f"{row['residual_inf']:.2e}"
        )
    print("-" * 78)
    for k, v in res["pairwise"].items():
        print(f"Selisih {k:<24}: {v:.2e}")
    print(f"CSV      : {res['csv_path']}")
    if res["plot_path"]:
        print(f"Grafik   : {res['plot_path']}")
    print("=" * 78)
    all_conv = bool(res["df"]["converged"].all())
    return config.EXIT_SUCCESS if all_conv else config.EXIT_NUMERICAL_FAILURE


def pd_isna(val: object) -> bool:
    """Memeriksa NaN tanpa mengimpor pandas di level modul CLI."""
    try:
        return val is None or (isinstance(val, float) and np.isnan(val))
    except TypeError:
        return False


def handle_benchmark(args: argparse.Namespace) -> int:
    """Menjalankan benchmark ukuran n, regional h, kekokohan, dan pemakaian ulang LU."""
    out_dir: Path = args.out or config.RESULTS_DIR
    try:
        res = run_benchmark(
            include_trend=not args.no_trend,
            include_robustness=not args.no_robustness,
            snapshot_path=args.snapshot,
            geojson_path=args.geojson,
            repeats=args.repeats,
            tol=args.tol,
            max_iter=args.max_iter,
            out_csv_dir=out_dir / "csv",
            out_plot_dir=out_dir / "plots",
            make_plot=not args.no_plot,
        )
    except Exception as exc:
        print(f"[GAGAL] Benchmark gagal: {exc}", file=sys.stderr)
        return config.EXIT_NUMERICAL_FAILURE

    df = res["df"]
    print("=" * 78)
    print("KELANA — BENCHMARK & UJI KEKOKOHAN")
    print("=" * 78)
    print(f"Total baris eksperimen : {len(df)}")
    print(f"Eksperimen regional    : {'Ya' if res['has_regional'] else 'Tidak (snapshot/geojson belum tersedia)'}")
    print(f"Gauss-Seidel 100% conv : {res['all_gs_converged']}")
    print("-" * 78)
    canon = df[(df["config"] == "canonical") & (df["scenario"] == "synthetic_harmonic")]
    for _, row in canon.iterrows():
        iter_s = "-" if pd_isna(row["iterations"]) else str(int(row["iterations"]))
        print(
            f"N={int(row['grid_n_or_h']):<3} (n={int(row['unknowns']):<4}) | "
            f"{row['method']:<13} | med={row['time_median_s']*1000.0:8.3f} ms | "
            f"iter={iter_s:<6} | Ea={row['Ea']:.2e} | R={row['residual_inf']:.2e}"
        )
    print("-" * 78)
    print(f"CSV      : {res['csv_path']}")
    if res["plot_path"]:
        print(f"Grafik   : {res['plot_path']}")
    print("=" * 78)
    return config.EXIT_SUCCESS if res["all_gs_converged"] else config.EXIT_NUMERICAL_FAILURE


def handle_validate(args: argparse.Namespace) -> int:
    """Menjalankan validasi leave-one-out dan baseline IDW pada model regional."""
    out_dir: Path = args.out or config.RESULTS_DIR
    method = "gauss" if args.method == "all" else ("gauss_seidel" if args.method == "seidel" else args.method)

    try:
        res = run_leave_one_out(
            snapshot_path=args.snapshot or config.SNAPSHOT_MANIFEST_JSON,
            geojson_path=args.geojson or config.KECAMATAN_GEOJSON,
            adm4_csv=args.adm4,
            cell_size_m=args.cell_size,
            target_time=args.target_time,
            step=args.step,
            method=method,
            tol=args.tol,
            max_iter=args.max_iter,
            out_csv_dir=out_dir / "csv",
        )
    except FileNotFoundError as exc:
        print(f"[GAGAL] Berkas tidak ditemukan: {exc}", file=sys.stderr)
        return config.EXIT_EMPTY_OR_INVALID_DATA
    except ValueError as exc:
        print(f"[GAGAL] Data tidak valid untuk validasi: {exc}", file=sys.stderr)
        return config.EXIT_EMPTY_OR_INVALID_DATA
    except Exception as exc:
        print(f"[GAGAL] Validasi gagal: {exc}", file=sys.stderr)
        return config.EXIT_NUMERICAL_FAILURE

    s = res["summary"]
    print("=" * 78)
    print("KELANA — VALIDASI LEAVE-ONE-OUT (MODEL REGIONAL vs BASELINE IDW)")
    print("=" * 78)
    print(f"Waktu skenario : {s['scenario']} WIB | Metode: {s['method']} | h = {s['cell_size_m']:.0f} m")
    print(f"Titik dievaluasi : {s['n_points']} (dilewati: {s['skipped_count']})")
    print("-" * 78)
    print(f"Model Laplace 2D -> MAE={s['MAE']:.4f} °C | RMSE={s['RMSE']:.4f} °C | MaxErr={s['max_error']:.4f} °C | Bias={s['bias']:+.4f} °C")
    print(f"Baseline IDW     -> MAE={s['MAE_idw']:.4f} °C | RMSE={s['RMSE_idw']:.4f} °C | MaxErr={s['max_error_idw']:.4f} °C | Bias={s['bias_idw']:+.4f} °C")
    print("-" * 78)
    print(f"Keterbatasan     : {s['limitation_statement']}")
    print(f"Laporan CSV      : {res['csv_path']}")
    if s["is_synthetic"]:
        print("[PERINGATAN] Validasi dijalankan pada fixture SYNTHETIC, bukan data BMKG nyata.")
    print("=" * 78)
    return config.EXIT_SUCCESS


def handle_locate(args: argparse.Namespace) -> int:
    """Menjalankan Location Search berdasarkan desa, koordinat, atau kecamatan."""
    out_dir: Path = args.out or config.RESULTS_DIR
    modes_selected = sum(
        1 for val in (args.village, args.coord, args.district) if val is not None
    )
    if modes_selected != 1:
        print(
            "[GAGAL] Pilih tepat satu opsi: --village, --coord, atau --district.",
            file=sys.stderr,
        )
        return config.EXIT_INVALID_ARGS

    try:
        if args.coord is not None:
            lat, lon = parse_coordinate_pair(args.coord)
        bundle = load_or_run_regional_solution(
            snapshot_path=args.snapshot or config.SNAPSHOT_MANIFEST_JSON,
            geojson_path=args.geojson or config.KECAMATAN_GEOJSON,
            adm4_csv=args.adm4,
            cell_size_m=args.cell_size,
            target_time=args.target_time,
            step=args.step,
            tol=args.tol,
            max_iter=args.max_iter,
            out_dir=out_dir,
        )
        if args.village is not None:
            res = locate_by_village(args.village, bundle, out_dir=out_dir)
        elif args.coord is not None:
            res = locate_by_coordinate(lat, lon, bundle, out_dir=out_dir)
        else:
            res = locate_by_district(
                args.district,
                bundle,
                distribution=args.distribution,
                out_dir=out_dir,
                make_plot=not args.no_plot,
            )
    except OutsideStudyAreaError as exc:
        print(f"[GAGAL] {exc}", file=sys.stderr)
        return config.EXIT_OUTSIDE_STUDY_AREA
    except FileNotFoundError as exc:
        print(f"[GAGAL] Berkas tidak ditemukan: {exc}", file=sys.stderr)
        return config.EXIT_EMPTY_OR_INVALID_DATA
    except ValueError as exc:
        print(f"[GAGAL] Input lokasi tidak valid: {exc}", file=sys.stderr)
        return config.EXIT_INVALID_ARGS

    print(format_location_result(res))
    return config.EXIT_SUCCESS if res["record"]["converged"] else config.EXIT_NUMERICAL_FAILURE


def build_parser() -> argparse.ArgumentParser:
    """Membangun parser argumen CLI sesuai PRD Bagian 13.4 dan 13.5."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--time", dest="target_time", default=None, help="Waktu skenario YYYY-MM-DD HH:MM (WIB)")
    common.add_argument("--step", choices=["now", "+3h", "+6h", "+12h"], default="now", help="Langkah waktu relatif")
    common.add_argument("--source", choices=["live", "snapshot"], default="snapshot", help="Sumber data BMKG")
    common.add_argument("--snapshot", type=Path, default=None, help="Path berkas atau direktori snapshot")
    common.add_argument("--cell-size", type=float, default=config.REGIONAL_CELL_SIZE_M, help="Resolusi grid regional (meter)")
    common.add_argument("--grid", type=int, default=10, help="Ukuran grid kanonik N")
    common.add_argument("--method", choices=["gauss", "lu", "seidel", "all"], default="all", help="Solver yang dijalankan")
    common.add_argument("--bc", choices=["synthetic", "idw"], default="idw", help="Kondisi batas model kanonik")
    common.add_argument("--tol", type=float, default=config.GS_TOLERANCE, help="Toleransi Gauss-Seidel")
    common.add_argument("--max-iter", type=int, default=config.GS_MAX_ITER, help="Maksimum iterasi Gauss-Seidel")
    common.add_argument("--repeats", type=int, default=config.TIMING_REPEATS, help="Jumlah pengulangan waktu solve")
    common.add_argument("--out", type=Path, default=config.RESULTS_DIR, help="Direktori keluaran")
    common.add_argument("--no-plot", action="store_true", help="Nonaktifkan pembuatan grafik PNG")
    common.add_argument("--no-color", action="store_true", help="Nonaktifkan warna ANSI")
    common.add_argument("--verbose", action="store_true", help="Tampilkan log DEBUG")

    parser = argparse.ArgumentParser(
        prog="kelana",
        description="KELANA — Kebumen Estimation across Locations: Analysis of Numerical Air-temperature",
    )
    subparsers = parser.add_subparsers(dest="command")

    p_demo = subparsers.add_parser("demo1d", parents=[common], help="Kasus 1D [29,28,27] dengan tiga solver")
    p_demo.add_argument("--t-left", type=float, default=30.0, help="Suhu batas kiri (°C)")
    p_demo.add_argument("--t-right", type=float, default=26.0, help="Suhu batas kanan (°C)")
    p_demo.add_argument("--points", type=int, default=3, help="Jumlah titik interior 1D")

    p_fetch = subparsers.add_parser("fetch", parents=[common], help="Ambil data BMKG atau baca snapshot")
    p_fetch.add_argument("--offline", action="store_true", help="Gunakan snapshot lokal tanpa koneksi jaringan")
    p_fetch.add_argument("--validate-only", action="store_true", help="Hanya validasi format CSV ADM4")
    p_fetch.add_argument("--adm4", type=Path, default=None, help="Path berkas kebumen_adm4.csv")
    p_fetch.add_argument("--raw-dir", type=Path, default=None, help="Direktori penyimpanan JSON mentah")

    p_proc = subparsers.add_parser("process", parents=[common], help="Bersihkan data BMKG dan bangun CSV desa")
    p_proc.add_argument("--adm4", type=Path, default=None, help="Path berkas kebumen_adm4.csv opsional")
    p_proc.add_argument("--out-temp", type=Path, default=None, help="Path keluaran temperature_data.csv")
    p_proc.add_argument("--out-villages", type=Path, default=None, help="Path keluaran kebumen_villages.csv")

    p_map = subparsers.add_parser("map", parents=[common], help="Pemetaan suhu seluruh wilayah Kebumen")
    p_map.add_argument("--geojson", type=Path, default=None, help="Path berkas kebumen_kecamatan.geojson")
    p_map.add_argument("--adm4", type=Path, default=None, help="Path berkas kebumen_adm4.csv opsional")

    p_cmp = subparsers.add_parser("compare", parents=[common], help="Perbandingan tiga metode pada satu grid")
    p_cmp.add_argument("--config", dest="config_type", choices=["canonical", "regional"], default="canonical", help="Konfigurasi model")
    p_cmp.add_argument("--geojson", type=Path, default=None, help="Path berkas kebumen_kecamatan.geojson")

    p_bench = subparsers.add_parser("benchmark", parents=[common], help="Benchmark ukuran n, regional h, dan kekokohan")
    p_bench.add_argument("--geojson", type=Path, default=None, help="Path berkas kebumen_kecamatan.geojson")
    p_bench.add_argument("--no-trend", action="store_true", help="Hanya jalankan ukuran wajib 3,5,7,10")
    p_bench.add_argument("--no-robustness", action="store_true", help="Lewati uji kekokohan")

    p_val = subparsers.add_parser("validate", parents=[common], help="Validasi leave-one-out dan baseline IDW")
    p_val.add_argument("--geojson", type=Path, default=None, help="Path berkas kebumen_kecamatan.geojson")
    p_val.add_argument("--adm4", type=Path, default=None, help="Path berkas kebumen_adm4.csv opsional")

    p_loc = subparsers.add_parser("locate", parents=[common], help="Estimasi suhu pada desa, koordinat, atau kecamatan")
    p_loc.add_argument("--village", type=str, default=None, help="Kode ADM4 atau nama desa/kelurahan")
    p_loc.add_argument("--coord", type=str, default=None, help="Koordinat 'LAT,LON'")
    p_loc.add_argument("--district", type=str, default=None, help="Nama kecamatan")
    p_loc.add_argument("--distribution", action="store_true", help="Tampilkan distribusi seluruh kecamatan")
    p_loc.add_argument("--geojson", type=Path, default=None, help="Path berkas kebumen_kecamatan.geojson")
    p_loc.add_argument("--adm4", type=Path, default=None, help="Path berkas kebumen_adm4.csv opsional")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point utama KELANA CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        print("Menu interaktif akan dilengkapi pada Fase F9. Gunakan --help untuk daftar subperintah saat ini.")
        return config.EXIT_SUCCESS

    setup_logging(verbose=getattr(args, "verbose", False))

    if args.command == "demo1d":
        return handle_demo1d(args)
    if args.command == "fetch":
        return handle_fetch(args)
    if args.command == "process":
        return handle_process(args)
    if args.command == "map":
        return handle_map(args)
    if args.command == "compare":
        return handle_compare(args)
    if args.command == "benchmark":
        return handle_benchmark(args)
    if args.command == "validate":
        return handle_validate(args)
    if args.command == "locate":
        return handle_locate(args)

    parser.print_help()
    return config.EXIT_INVALID_ARGS


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nKeluar atas permintaan pengguna (Ctrl+C).")
        sys.exit(config.EXIT_SUCCESS)
