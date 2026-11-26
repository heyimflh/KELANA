"""Antarmuka menu interaktif berbasis terminal untuk KELANA (PRD Bagian 13.1–13.3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import pandas as pd

import config
from src.data_fetcher import fetch_bmkg_snapshot
from src.data_processor import list_available_forecast_times, process_snapshot
from src.evaluation import run_benchmark, run_compare, run_robustness_experiments
from src.grid_generator import load_kebumen_polygons
from src.history import (
    attach_run_file_logger,
    detach_run_file_logger,
    generate_run_id,
    get_run_detail,
    list_history,
    list_saved_location_results,
    prepare_run_dirs,
    record_run,
)
from src.laplace_model import run_regional_mapping
from src.location_service import (
    OutsideStudyAreaError,
    check_point_in_kebumen,
    format_location_result,
    load_or_run_regional_solution,
    locate_by_coordinate,
    locate_by_district,
    locate_by_village,
    parse_decimal_number,
)
from src.validation import run_leave_one_out


class BackToPrevious(Exception):
    """Sinyal internal untuk kembali ke layar sebelumnya."""


def _prompt_choice(
    prompt_text: str,
    valid_choices: set[str],
    input_fn: Callable[[str], str],
    print_fn: Callable[[str], None],
    normalize_digits: bool = True,
) -> str:
    """Meminta pilihan menu dengan validasi dan pengulangan prompt (FR-UI-04)."""
    while True:
        raw = input_fn(prompt_text).strip()
        cand = raw.lstrip("0") or "0" if (normalize_digits and raw.isdigit()) else raw
        norm_valid = {
            (c.lstrip("0") or "0") if (normalize_digits and c.isdigit()) else c
            for c in valid_choices
        }
        if cand in norm_valid:
            return cand
        print_fn(f"[PERINGATAN] Pilihan '{raw}' tidak valid. Silakan ulangi.")


def _prompt_yes_no(
    prompt_text: str,
    input_fn: Callable[[str], str],
    print_fn: Callable[[str], None],
) -> bool:
    """Meminta konfirmasi Y/N atau 0 untuk kembali."""
    while True:
        raw = input_fn(prompt_text).strip().lower()
        if raw in ("y", "ya", "yes"):
            return True
        if raw in ("n", "tidak", "no", "0", "00"):
            return False
        print_fn("[PERINGATAN] Masukkan 'Y' atau 'N'.")


def _discover_snapshots(base_dir: Path = config.BASE_DIR) -> list[tuple[str, Path, bool]]:
    """Menemukan daftar snapshot tersedia (data nyata di data/raw maupun fixture uji)."""
    candidates: list[tuple[str, Path, bool]] = []
    real_snap = base_dir / "data" / "raw" / "bmkg_snapshot.json"
    if real_snap.exists():
        candidates.append(("Snapshot BMKG Lokal (data/raw)", real_snap, False))

    synth_snap = base_dir / "tests" / "fixtures" / "synthetic_bmkg_snapshot" / "bmkg_snapshot.json"
    if synth_snap.exists():
        candidates.append(("Fixture Uji Offline [SYNTHETIC]", synth_snap, True))
    return candidates


def _discover_geojson(base_dir: Path = config.BASE_DIR) -> Path:
    """Menentukan path GeoJSON Kebumen nyata atau fallback ke fixture SYNTHETIC bila belum ada."""
    real_geo = base_dir / "data" / "geographic" / "kebumen_kecamatan.geojson"
    if real_geo.exists():
        return real_geo
    synth_geo = base_dir / "tests" / "fixtures" / "synthetic_kebumen_kecamatan.geojson"
    if synth_geo.exists():
        return synth_geo
    return real_geo


def _select_data_source_and_time(
    state: dict[str, Any],
    input_fn: Callable[[str], str],
    print_fn: Callable[[str], None],
    allow_reuse: bool = False,
) -> tuple[Path, Path, str | None, str]:
    """Menjalankan alur pemilihan sumber data (BMKG live/snapshot) dan waktu analisis."""
    base_dir: Path = state["base_dir"]
    if allow_reuse and state.get("last_snapshot") is not None:
        print_fn(
            f"\nSumber terakhir: {state['last_snapshot']} | "
            f"Waktu: {state.get('last_target_time') or state.get('last_step', 'now')}"
        )
        if _prompt_yes_no("Gunakan sumber data dan waktu yang sama? (Y/N): ", input_fn, print_fn):
            return (
                state["last_snapshot"],
                state["last_geojson"],
                state.get("last_target_time"),
                state.get("last_step", "now"),
            )

    print_fn("\nPilih sumber data:")
    print_fn(" [1] Ambil data terbaru dari BMKG")
    print_fn(" [2] Gunakan data yang sudah tersimpan (pilih snapshot)")
    print_fn(" [0] Kembali")
    src_choice = _prompt_choice("Pilihan Anda: ", {"0", "1", "2"}, input_fn, print_fn)
    if src_choice == "0":
        raise BackToPrevious()

    if src_choice == "1":
        try:
            print_fn("Mengambil data terbaru dari BMKG...")
            fetch_bmkg_snapshot(offline=False)
            snapshot_path = base_dir / "data" / "raw" / "bmkg_snapshot.json"
        except Exception as exc:
            print_fn(f"[GAGAL] Tidak dapat mengambil data langsung dari BMKG: {exc}")
            raise BackToPrevious() from exc
    else:
        snapshots = _discover_snapshots(base_dir)
        print_fn("\nDaftar snapshot tersedia:")
        for idx, (label, path, _) in enumerate(snapshots, start=1):
            print_fn(f" [{idx}] {label} ({path})")
        manual_idx = len(snapshots) + 1
        print_fn(f" [{manual_idx}] Masukkan path snapshot manual")
        print_fn(" [0] Kembali")

        valid_s = {"0"} | {str(i) for i in range(1, manual_idx + 1)}
        pick = _prompt_choice("Pilih snapshot: ", valid_s, input_fn, print_fn)
        if pick == "0":
            raise BackToPrevious()
        if int(pick) == manual_idx:
            custom_raw = input_fn("Path bmkg_snapshot.json atau foldernya: ").strip()
            snapshot_path = Path(custom_raw)
        else:
            snapshot_path = snapshots[int(pick) - 1][1]

    geojson_path = state.get("geojson_override") or _discover_geojson(base_dir)

    print_fn("\nPilih waktu analisis:")
    print_fn(" [1] Kondisi prakiraan saat ini     (langkah prakiraan terdekat)")
    print_fn(" [2] 3 jam berikutnya")
    print_fn(" [3] 6 jam berikutnya")
    print_fn(" [4] 12 jam berikutnya")
    print_fn(" [5] Pilih waktu secara manual     (dari daftar waktu tersedia)")
    print_fn(" [0] Kembali")

    t_choice = _prompt_choice("Pilihan Anda: ", {"0", "1", "2", "3", "4", "5"}, input_fn, print_fn)
    if t_choice == "0":
        raise BackToPrevious()

    target_time: str | None = None
    step = "now"
    if t_choice == "1":
        step = "now"
    elif t_choice == "2":
        step = "+3h"
    elif t_choice == "3":
        step = "+6h"
    elif t_choice == "4":
        step = "+12h"
    else:
        tmp_dir = state["out_dir"] / "csv"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        t_csv = tmp_dir / "_menu_time_temp.csv"
        v_csv = tmp_dir / "_menu_time_villages.csv"
        process_snapshot(snapshot_path=snapshot_path, out_temp_csv=t_csv, out_villages_csv=v_csv)
        df_t = pd.read_csv(t_csv)
        times_df = list_available_forecast_times(df_t)
        print_fn("\nWaktu prakiraan tersedia:")
        for idx, row in times_df.iterrows():
            print_fn(f" [{idx + 1}] {row['local_datetime']} ({int(row['valid_points'])} titik valid)")
        print_fn(" [0] Kembali")
        valid_t = {"0"} | {str(i + 1) for i in range(len(times_df))}
        pick_t = _prompt_choice("Pilih waktu: ", valid_t, input_fn, print_fn)
        if pick_t == "0":
            raise BackToPrevious()
        target_time = str(times_df.iloc[int(pick_t) - 1]["local_datetime"])

    state["last_snapshot"] = snapshot_path
    state["last_geojson"] = geojson_path
    state["last_target_time"] = target_time
    state["last_step"] = step
    return snapshot_path, geojson_path, target_time, step


def _handle_menu_01_mapping(
    state: dict[str, Any],
    input_fn: Callable[[str], str],
    print_fn: Callable[[str], None],
) -> None:
    """Menu [01] Pemetaan Suhu Seluruh Kebumen."""
    print_fn("\n--- [01] PEMETAAN SUHU SELURUH KEBUMEN ---")
    try:
        snapshot_path, geojson_path, target_time, step = _select_data_source_and_time(
            state, input_fn, print_fn, allow_reuse=False
        )
    except BackToPrevious:
        return

    if not _prompt_yes_no("Mulai proses pemetaan regional? (Y/N): ", input_fn, print_fn):
        return

    out_dir: Path = state["out_dir"]
    run_id = generate_run_id("map", runs_dir=out_dir / "runs")
    dirs = prepare_run_dirs(run_id, out_dir=out_dir)
    log_handler = attach_run_file_logger(dirs["reports"])

    def _progress(step_idx: int, total: int, msg: str) -> None:
        print_fn(f"[{step_idx}/{total}] {msg}...")

    try:
        res = run_regional_mapping(
            snapshot_path=snapshot_path,
            geojson_path=geojson_path,
            cell_size_m=state.get("cell_size_m", config.REGIONAL_CELL_SIZE_M),
            target_time=target_time,
            step=step,
            repeats=state.get("repeats", config.TIMING_REPEATS),
            out_csv_dir=dirs["csv"],
            out_plot_dir=dirs["plots"],
            make_plot=True,
            progress_cb=_progress,
        )
        stats = res["anchor_stats"]
        s_stats = res["summary_stats"]
        record_run(
            run_id=run_id,
            jenis="map",
            waktu_skenario=res["scenario_time"],
            parameters={
                "cell_size_m": res["cell_size_m"],
                "anchors": stats["anchor_count"],
                "unknowns": stats["unknown_count"],
            },
            summary={
                "temp_min_c": round(s_stats["temp_min_c"], 3),
                "temp_mean_c": round(s_stats["temp_mean_c"], 3),
                "temp_max_c": round(s_stats["temp_max_c"], 3),
                "gs_iterations": res["methods"]["gauss_seidel"]["result"].iterations,
            },
            summary_text=(
                f"min={s_stats['temp_min_c']:.2f}, mean={s_stats['temp_mean_c']:.2f}, "
                f"max={s_stats['temp_max_c']:.2f} C | n={stats['unknown_count']}"
            ),
            files={
                "temperature_results_csv": str(res["temperature_results_csv"]),
                "contour_plot": str(res["contour_plot_path"]),
            },
            snapshot_path=snapshot_path,
            warnings=[p["reason"] for p in stats["dropped_points"]],
            out_dir=out_dir,
            is_synthetic=res["is_synthetic"],
        )

        print_fn("\n=== RINGKASAN HASIL PEMETAAN ===")
        print_fn(f"Run ID        : {run_id}")
        print_fn(f"Waktu         : {res['scenario_time']} WIB")
        print_fn(
            f"Titik domain  : {stats['domain_nodes_count']} "
            f"({stats['anchor_count']} anchor, {stats['unknown_count']} unknown)"
        )
        print_fn(
            f"Suhu wilayah  : min {s_stats['temp_min_c']:.2f} °C | "
            f"rata2 {s_stats['temp_mean_c']:.2f} °C | maks {s_stats['temp_max_c']:.2f} °C"
        )
        for m_name, info in res["methods"].items():
            r_obj = info["result"]
            print_fn(
                f" - {m_name:<12}: median={info['time_median_s']*1000:.2f} ms, "
                f"R={r_obj.residual_inf:.2e}, iter={r_obj.iterations or '-'}"
            )
        print_fn(f"CSV hasil     : {res['temperature_results_csv']}")
        print_fn(f"Peta kontur   : {res['contour_plot_path']}")
        print_fn(f"Atribusi      : {config.BMKG_ATTRIBUTION}")
        if res["is_synthetic"]:
            print_fn("[PERINGATAN] Menggunakan fixture SYNTHETIC, bukan data BMKG nyata.")
    except Exception as exc:
        print_fn(f"[GAGAL] Pemetaan gagal: {exc}")
    finally:
        detach_run_file_logger(log_handler)


def _handle_menu_02_location(
    state: dict[str, Any],
    input_fn: Callable[[str], str],
    print_fn: Callable[[str], None],
) -> None:
    """Menu [02] Estimasi Suhu Lokasi Tertentu."""
    while True:
        print_fn("\n--- [02] ESTIMASI SUHU LOKASI TERTENTU ---")
        print_fn("Pilih metode input lokasi:")
        print_fn(" [1] Berdasarkan nama wilayah (kecamatan -> desa/kelurahan)")
        print_fn(" [2] Berdasarkan koordinat geografis")
        print_fn(" [3] Berdasarkan kecamatan")
        print_fn(" [0] Kembali")
        mode = _prompt_choice("Pilihan Anda: ", {"0", "1", "2", "3"}, input_fn, print_fn)
        if mode == "0":
            return

        try:
            snapshot_path, geojson_path, target_time, step = _select_data_source_and_time(
                state, input_fn, print_fn, allow_reuse=True
            )
            bundle = load_or_run_regional_solution(
                snapshot_path=snapshot_path,
                geojson_path=geojson_path,
                cell_size_m=state.get("cell_size_m", config.REGIONAL_CELL_SIZE_M),
                target_time=target_time,
                step=step,
                out_dir=state["out_dir"],
            )
        except BackToPrevious:
            continue
        except Exception as exc:
            print_fn(f"[GAGAL] Gagal memuat model regional: {exc}")
            continue

        out_dir: Path = state["out_dir"]
        if mode == "1":
            villages_df = bundle["villages_df"]
            districts = sorted(villages_df["kecamatan"].astype(str).unique())
            print_fn("\nDaftar Kecamatan:")
            for idx, d in enumerate(districts, start=1):
                print_fn(f" [{idx}] {d}")
            print_fn(" [0] Kembali")
            d_pick = _prompt_choice(
                "Pilih kecamatan: ",
                {"0"} | {str(i) for i in range(1, len(districts) + 1)},
                input_fn,
                print_fn,
            )
            if d_pick == "0":
                continue
            chosen_kec = districts[int(d_pick) - 1]
            v_sub = villages_df[villages_df["kecamatan"].astype(str) == chosen_kec].reset_index(drop=True)
            print_fn(f"\nDaftar Desa/Kelurahan di {chosen_kec}:")
            for idx, row in v_sub.iterrows():
                print_fn(f" [{idx + 1}] {row['desa']} ({row['adm4']})")
            print_fn(" [0] Kembali")
            v_pick = _prompt_choice(
                "Pilih desa: ",
                {"0"} | {str(i + 1) for i in range(len(v_sub))},
                input_fn,
                print_fn,
            )
            if v_pick == "0":
                continue
            chosen_row = v_sub.iloc[int(v_pick) - 1]
            print_fn(f"Lokasi dipilih: {chosen_row['desa']}, {chosen_kec} ({chosen_row['adm4']})")
            if not _prompt_yes_no("Lanjutkan estimasi? (Y/N): ", input_fn, print_fn):
                continue
            res = locate_by_village(str(chosen_row["adm4"]), bundle, out_dir=out_dir)

        elif mode == "2":
            while True:
                lat_raw = input_fn("Masukkan Latitude (atau 0 untuk kembali): ").strip()
                if lat_raw == "0":
                    res = None
                    break
                lon_raw = input_fn("Masukkan Longitude (atau 0 untuk kembali): ").strip()
                if lon_raw == "0":
                    res = None
                    break
                try:
                    lat_v = parse_decimal_number(lat_raw)
                    lon_v = parse_decimal_number(lon_raw)
                    check_point_in_kebumen(lat_v, lon_v, bundle["regency_geom_utm"])
                except OutsideStudyAreaError:
                    print_fn("[OK] Format koordinat valid.")
                    print_fn("[GAGAL] Koordinat berada di luar Kabupaten Kebumen.")
                    continue
                except ValueError as exc:
                    print_fn(f"[GAGAL] {exc}")
                    continue

                print_fn("[OK] Format koordinat valid.")
                print_fn("[OK] Lokasi berada di Kabupaten Kebumen.")
                if not _prompt_yes_no("Lanjutkan estimasi? (Y/N): ", input_fn, print_fn):
                    res = None
                    break
                res = locate_by_coordinate(lat_v, lon_v, bundle, out_dir=out_dir)
                break
            if res is None:
                continue

        else:
            districts = sorted(bundle["gdf_utm"]["kecamatan"].astype(str).unique())
            print_fn("\nDaftar Kecamatan:")
            for idx, d in enumerate(districts, start=1):
                print_fn(f" [{idx}] {d}")
            print_fn(" [0] Kembali")
            d_pick = _prompt_choice(
                "Pilih kecamatan: ",
                {"0"} | {str(i) for i in range(1, len(districts) + 1)},
                input_fn,
                print_fn,
            )
            if d_pick == "0":
                continue
            chosen_kec = districts[int(d_pick) - 1]
            print_fn("Pilih keluaran kecamatan:")
            print_fn(" [1] Suhu pada titik representatif")
            print_fn(" [2] Distribusi suhu seluruh wilayah kecamatan")
            print_fn(" [0] Kembali")
            k_mode = _prompt_choice("Pilihan Anda: ", {"0", "1", "2"}, input_fn, print_fn)
            if k_mode == "0":
                continue
            res = locate_by_district(
                chosen_kec,
                bundle,
                distribution=(k_mode == "2"),
                out_dir=out_dir,
            )

        print_fn(format_location_result(res))
        run_id = generate_run_id("locate", runs_dir=out_dir / "runs")
        record_run(
            run_id=run_id,
            jenis="locate",
            waktu_skenario=bundle["scenario_time"],
            parameters={"mode": res["mode"], "cell_size_m": state.get("cell_size_m", config.REGIONAL_CELL_SIZE_M)},
            summary={"t_gauss": round(res["record"]["t_gauss"], 3), "interp": res["record"]["interp"]},
            summary_text=f"{res['record']['village']} ({res['record']['district']}) -> {res['record']['t_gauss']:.2f} C",
            files={"location_csv": str(res["csv_path"])},
            snapshot_path=snapshot_path,
            out_dir=out_dir,
            is_synthetic=res["is_synthetic"],
        )


def _handle_menu_03_analysis(
    state: dict[str, Any],
    input_fn: Callable[[str], str],
    print_fn: Callable[[str], None],
) -> None:
    """Menu [03] Perbandingan Metode Numerik dan Validasi."""
    while True:
        print_fn("\n--- [03] PERBANDINGAN METODE NUMERIK DAN VALIDASI ---")
        print_fn(" [1] Bandingkan tiga metode pada satu grid   (kanonik NxN atau regional)")
        print_fn(" [2] Benchmark ukuran matriks                (3, 5, 7, 10, 15, 20, 30)")
        print_fn(" [3] Eksperimen kekokohan                    (pivoting, tebakan awal, toleransi)")
        print_fn(" [4] Validasi leave-one-out                  (MAE, RMSE, baseline IDW)")
        print_fn(" [0] Kembali")
        choice = _prompt_choice("Pilihan Anda: ", {"0", "1", "2", "3", "4"}, input_fn, print_fn)
        if choice == "0":
            return

        out_dir: Path = state["out_dir"]
        base_dir: Path = state["base_dir"]
        if choice == "1":
            print_fn("Pilih konfigurasi: [1] Kanonik  [2] Regional  [0] Kembali")
            cfg_pick = _prompt_choice("Pilihan: ", {"0", "1", "2"}, input_fn, print_fn)
            if cfg_pick == "0":
                continue
            run_id = generate_run_id("compare", runs_dir=out_dir / "runs")
            dirs = prepare_run_dirs(run_id, out_dir=out_dir)
            if cfg_pick == "1":
                n_raw = input_fn("Ukuran grid kanonik N (default 10): ").strip() or "10"
                try:
                    grid_n = int(n_raw)
                except ValueError:
                    print_fn("[GAGAL] N harus bilangan bulat.")
                    continue
                res = run_compare(
                    config_name="canonical",
                    grid_n=grid_n,
                    bc="synthetic",
                    repeats=state.get("repeats", config.TIMING_REPEATS),
                    out_csv_dir=dirs["csv"],
                    out_plot_dir=dirs["plots"],
                    run_id=run_id,
                )
            else:
                try:
                    snap, geo, t_time, step = _select_data_source_and_time(
                        state, input_fn, print_fn, allow_reuse=True
                    )
                except BackToPrevious:
                    continue
                res = run_compare(
                    config_name="regional",
                    cell_size_m=state.get("cell_size_m", config.REGIONAL_CELL_SIZE_M),
                    snapshot_path=snap,
                    geojson_path=geo,
                    target_time=t_time,
                    step=step,
                    repeats=state.get("repeats", config.TIMING_REPEATS),
                    out_csv_dir=dirs["csv"],
                    out_plot_dir=dirs["plots"],
                    run_id=run_id,
                )
            print_fn(res["df"].to_string(index=False))
            record_run(
                run_id=run_id,
                jenis="compare",
                waktu_skenario=res["scenario"],
                parameters={"unknowns": res["unknowns"]},
                summary={"unknowns": res["unknowns"]},
                summary_text=f"n={res['unknowns']}, scenario={res['scenario']}",
                files={"method_comparison_csv": str(res["csv_path"]), "plot": str(res["plot_path"])},
                out_dir=out_dir,
            )

        elif choice == "2":
            if not _prompt_yes_no("Jalankan benchmark lengkap (mungkin memakan beberapa detik)? (Y/N): ", input_fn, print_fn):
                continue
            run_id = generate_run_id("benchmark", runs_dir=out_dir / "runs")
            dirs = prepare_run_dirs(run_id, out_dir=out_dir)
            snaps = _discover_snapshots(base_dir)
            snap_path = snaps[0][1] if snaps else None
            geo_path = _discover_geojson(base_dir)
            res = run_benchmark(
                snapshot_path=snap_path,
                geojson_path=geo_path if geo_path.exists() else None,
                repeats=state.get("repeats", config.TIMING_REPEATS),
                out_csv_dir=dirs["csv"],
                out_plot_dir=dirs["plots"],
                run_id=run_id,
            )
            print_fn(f"Benchmark selesai: {len(res['df'])} baris. GS 100% konvergen={res['all_gs_converged']}")
            print_fn(f"CSV: {res['csv_path']} | Grafik: {res['plot_path']}")
            record_run(
                run_id=run_id,
                jenis="benchmark",
                waktu_skenario="multi_grid",
                parameters={"include_trend": True, "include_robustness": True},
                summary={"rows": len(res["df"]), "all_gs_converged": res["all_gs_converged"]},
                summary_text=f"{len(res['df'])} eksperimen; GS conv={res['all_gs_converged']}",
                files={"method_comparison_csv": str(res["csv_path"]), "plot": str(res["plot_path"])},
                snapshot_path=snap_path,
                out_dir=out_dir,
            )

        elif choice == "3":
            rows = run_robustness_experiments(repeats=3)
            df_rob = pd.DataFrame(rows)
            print_fn(df_rob[["scenario", "method", "iterations", "converged", "Ea", "notes"]].to_string(index=False))

        else:
            try:
                snap, geo, t_time, step = _select_data_source_and_time(
                    state, input_fn, print_fn, allow_reuse=True
                )
            except BackToPrevious:
                continue
            run_id = generate_run_id("validate", runs_dir=out_dir / "runs")
            dirs = prepare_run_dirs(run_id, out_dir=out_dir)
            res = run_leave_one_out(
                snapshot_path=snap,
                geojson_path=geo,
                cell_size_m=state.get("cell_size_m", config.REGIONAL_CELL_SIZE_M),
                target_time=t_time,
                step=step,
                out_csv_dir=dirs["csv"],
                run_id=run_id,
            )
            s = res["summary"]
            print_fn(
                f"Laplace LOO -> MAE={s['MAE']:.4f} °C | RMSE={s['RMSE']:.4f} °C | "
                f"Baseline IDW -> MAE={s['MAE_idw']:.4f} °C | RMSE={s['RMSE_idw']:.4f} °C"
            )
            print_fn(f"Keterbatasan: {s['limitation_statement']}")
            record_run(
                run_id=run_id,
                jenis="validate",
                waktu_skenario=s["scenario"],
                parameters={"cell_size_m": s["cell_size_m"], "n_points": s["n_points"]},
                summary={"MAE": round(s["MAE"], 4), "RMSE": round(s["RMSE"], 4)},
                summary_text=f"MAE={s['MAE']:.4f}, RMSE={s['RMSE']:.4f} ({s['n_points']} titik)",
                files={"validation_report_csv": str(res["csv_path"])},
                snapshot_path=snap,
                out_dir=out_dir,
                is_synthetic=s["is_synthetic"],
            )


def _handle_menu_04_history(
    state: dict[str, Any],
    input_fn: Callable[[str], str],
    print_fn: Callable[[str], None],
) -> None:
    """Menu [04] Riwayat dan Hasil Analisis."""
    out_dir: Path = state["out_dir"]
    while True:
        print_fn("\n--- [04] RIWAYAT DAN HASIL ANALISIS ---")
        df_hist = list_history(out_dir=out_dir)
        loc_files = list_saved_location_results(out_dir=out_dir)

        if df_hist.empty and not loc_files:
            print_fn("Belum ada riwayat analisis tersimpan.")
            return

        items: list[tuple[str, Any]] = []
        if not df_hist.empty:
            print_fn("Daftar Eksekusi (terbaru):")
            for _, row in df_hist.head(15).iterrows():
                idx = len(items) + 1
                items.append(("run", str(row["run_id"])))
                print_fn(
                    f" [{idx}] {row['run_id']} | {row['waktu_skenario']} | {row['ringkasan']}"
                )
        if loc_files:
            print_fn("Hasil Lokasi Tersimpan:")
            for lf in loc_files[:10]:
                idx = len(items) + 1
                items.append(("loc", lf))
                print_fn(f" [{idx}] {lf.name}")

        print_fn(" [0] Kembali")
        valid = {"0"} | {str(i) for i in range(1, len(items) + 1)}
        pick = _prompt_choice("Pilih nomor untuk melihat detail: ", valid, input_fn, print_fn)
        if pick == "0":
            return

        kind, payload = items[int(pick) - 1]
        if kind == "run":
            try:
                detail = get_run_detail(payload, out_dir=out_dir)
                meta = detail["meta"]
                print_fn(f"\nDetail Run ID : {detail['run_id']}")
                print_fn(f"Jenis         : {meta['jenis']}")
                print_fn(f"Skenario      : {meta['waktu_skenario']}")
                print_fn(f"Parameter     : {meta['parameters']}")
                print_fn(f"Ringkasan     : {meta['summary']}")
                print_fn("Berkas tersimpan:")
                for fp in detail["existing_files"]:
                    print_fn(f" - {fp}")
            except FileNotFoundError as exc:
                print_fn(f"[PERINGATAN] {exc}")
        else:
            df_loc = pd.read_csv(payload)
            print_fn(f"\nIsi Berkas Lokasi ({payload}):")
            print_fn(df_loc.to_string(index=False))


def run_interactive_menu(
    base_dir: Path = config.BASE_DIR,
    out_dir: Path = config.RESULTS_DIR,
    cell_size_m: float = config.REGIONAL_CELL_SIZE_M,
    repeats: int = config.TIMING_REPEATS,
    geojson_override: Path | None = None,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
) -> int:
    """Menjalankan loop menu utama interaktif KELANA."""
    state: dict[str, Any] = {
        "base_dir": base_dir,
        "out_dir": out_dir,
        "cell_size_m": cell_size_m,
        "repeats": repeats,
        "geojson_override": geojson_override,
        "last_snapshot": None,
        "last_geojson": None,
        "last_target_time": None,
        "last_step": "now",
    }

    while True:
        print_fn("\n==========================================")
        print_fn("             K E L A N A")
        print_fn("   Kebumen Temperature Estimation System")
        print_fn("   Exploring Every Coordinate of Kebumen.")
        print_fn("==========================================")
        print_fn(" Study Area : Kabupaten Kebumen, Jawa Tengah")
        print_fn("")
        print_fn(" MAIN MENU")
        print_fn(" [01] Pemetaan Suhu Seluruh Kebumen")
        print_fn(" [02] Estimasi Suhu Lokasi Tertentu")
        print_fn(" [03] Perbandingan Metode Numerik dan Validasi")
        print_fn(" [04] Riwayat dan Hasil Analisis")
        print_fn(" [00] Keluar")
        print_fn("")

        choice = _prompt_choice(
            " Pilihan Anda: ", {"0", "00", "1", "01", "2", "02", "3", "03", "4", "04"}, input_fn, print_fn
        )
        if choice == "0":
            print_fn("Terima kasih telah menggunakan KELANA.")
            return config.EXIT_SUCCESS
        if choice == "1":
            _handle_menu_01_mapping(state, input_fn, print_fn)
        elif choice == "2":
            _handle_menu_02_location(state, input_fn, print_fn)
        elif choice == "3":
            _handle_menu_03_analysis(state, input_fn, print_fn)
        elif choice == "4":
            _handle_menu_04_history(state, input_fn, print_fn)
