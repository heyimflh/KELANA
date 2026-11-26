"""Titik masuk utama aplikasi CLI KELANA."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

import config
from src.laplace_model import run_laplace_1d_comparison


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

    parser.print_help()
    return config.EXIT_INVALID_ARGS


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nKeluar atas permintaan pengguna (Ctrl+C).")
        sys.exit(config.EXIT_SUCCESS)
