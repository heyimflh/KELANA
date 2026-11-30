"""Antarmuka menu interaktif berbasis terminal untuk KELANA (PRD Bagian 13.1–13.3)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import pandas as pd

import config
from src.cli_theme import (
    CliTheme,
    LiveFetchProgress,
    format_fetch_summary_panel,
    format_human_pct,
    format_line_list,
    format_multi_column_items,
    format_short_path,
)
from src.data_fetcher import fetch_bmkg_snapshot
from src.data_processor import list_available_forecast_times, process_snapshot
from src.evaluation import run_benchmark, run_compare, run_robustness_experiments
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


def _emit(print_fn: Callable[[str], None], lines: list[str]) -> None:
    """Mencetak daftar baris secara bersih sekaligus."""
    print_fn(format_line_list(lines))


def _prompt_choice(
    prompt_text: str,
    valid_choices: set[str],
    input_fn: Callable[[str], str],
    print_fn: Callable[[str], None],
    theme: CliTheme,
    normalize_digits: bool = True,
) -> str:
    """Meminta pilihan menu dengan validasi dan pengulangan prompt (FR-UI-04)."""
    styled_prompt = theme.bold_cyan(f"▸ {prompt_text}")
    while True:
        raw = input_fn(styled_prompt).strip()
        cand = raw.lstrip("0") or "0" if (normalize_digits and raw.isdigit()) else raw
        norm_valid = {
            (c.lstrip("0") or "0") if (normalize_digits and c.isdigit()) else c
            for c in valid_choices
        }
        if cand in norm_valid:
            return cand
        print_fn(theme.badge_warn(f"Pilihan '{raw}' tidak valid. Silakan ulangi."))


def _prompt_yes_no(
    prompt_text: str,
    input_fn: Callable[[str], str],
    print_fn: Callable[[str], None],
    theme: CliTheme,
) -> bool:
    """Meminta konfirmasi Y/N atau 0 untuk kembali."""
    styled_prompt = theme.bold_cyan(f"▸ {prompt_text}")
    while True:
        raw = input_fn(styled_prompt).strip().lower()
        if raw in ("y", "ya", "yes"):
            return True
        if raw in ("n", "tidak", "no", "0", "00"):
            return False
        print_fn(theme.badge_warn("Masukkan 'Y' untuk lanjut atau 'N' untuk batal."))


def _discover_snapshots(base_dir: Path = config.BASE_DIR) -> list[tuple[str, Path, bool]]:
    """Menemukan daftar snapshot tersedia (data nyata di data/raw maupun fixture uji)."""
    candidates: list[tuple[str, Path, bool]] = []
    real_snap = base_dir / "data" / "raw" / "bmkg_snapshot.json"
    if real_snap.exists():
        candidates.append(("Snapshot BMKG Lokal", real_snap, False))

    synth_snap = base_dir / "tests" / "fixtures" / "synthetic_bmkg_snapshot" / "bmkg_snapshot.json"
    if synth_snap.exists():
        candidates.append(("Fixture Uji Offline", synth_snap, True))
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
    th: CliTheme = state["theme"]

    if allow_reuse and state.get("last_snapshot") is not None:
        snap_short = format_short_path(state["last_snapshot"])
        t_label = state.get("last_target_time") or state.get("last_step", "now")
        _emit(
            print_fn,
            [
                "",
                th.badge_info(f"Sumber terakhir : {snap_short}  |  Waktu: {t_label}"),
            ],
        )
        if _prompt_yes_no("Gunakan sumber data dan waktu yang sama? (Y/N): ", input_fn, print_fn, th):
            return (
                state["last_snapshot"],
                state["last_geojson"],
                state.get("last_target_time"),
                state.get("last_step", "now"),
            )

    _emit(
        print_fn,
        [""]
        + th.panel(
            "PILIH SUMBER DATA CUACA BMKG",
            [
                "  [1] Ambil data terbaru dari BMKG      " + th.dim("(Live API ~8-10 mnt, patuhi rate limit)"),
                "  [2] Gunakan data tersimpan / Snapshot  " + th.green("(Direkomendasikan: instan & offline)"),
                "  [0] Kembali",
            ],
            accent="blue",
        ),
    )
    src_choice = _prompt_choice("Pilihan Anda [0-2]: ", {"0", "1", "2"}, input_fn, print_fn, th)
    if src_choice == "0":
        raise BackToPrevious()

    if src_choice == "1":
        raw_dir = base_dir / "data" / "raw"
        adm4_candidate = base_dir / "data" / "geographic" / "kebumen_adm4.csv"
        adm4_path = adm4_candidate if adm4_candidate.exists() else config.ADM4_CSV
        t_start = time.monotonic()
        try:
            print_fn("")
            with LiveFetchProgress(theme=th, print_fn=print_fn) as ui:
                manifest = fetch_bmkg_snapshot(
                    adm4_csv=adm4_path,
                    raw_dir=raw_dir,
                    offline=False,
                    progress_cb=ui.handle_event,
                )
            elapsed_s = time.monotonic() - t_start
            _emit(print_fn, [""] + format_fetch_summary_panel(manifest, elapsed_s, th))
            snapshot_path = raw_dir / "bmkg_snapshot.json"
        except KeyboardInterrupt:
            print_fn("")
            print_fn(th.badge_warn("Pengambilan data live BMKG dibatalkan oleh pengguna."))
            raise BackToPrevious()
        except Exception as exc:
            print_fn(th.badge_err(f"Tidak dapat mengambil data langsung dari BMKG: {exc}"))
            raise BackToPrevious() from exc
    else:
        snapshots = _discover_snapshots(base_dir)
        snap_lines: list[str] = []
        for idx, (label, path, is_synth) in enumerate(snapshots, start=1):
            badge = th.yellow("[SYNTHETIC]") if is_synth else th.green("[DATA NYATA]")
            short_p = f"{path.parent.name}/{path.name}"
            snap_lines.append(f"  [{idx}] {label:<22} {badge}  ({short_p})")
        manual_idx = len(snapshots) + 1
        snap_lines.append(f"  [{manual_idx}] Masukkan path snapshot manual")
        snap_lines.append("  [0] Kembali")
        _emit(print_fn, [""] + th.panel("DAFTAR SNAPSHOT TERSEDIA", snap_lines, accent="cyan"))

        valid_s = {"0"} | {str(i) for i in range(1, manual_idx + 1)}
        pick = _prompt_choice(f"Pilih snapshot [0-{manual_idx}]: ", valid_s, input_fn, print_fn, th)
        if pick == "0":
            raise BackToPrevious()
        if int(pick) == manual_idx:
            custom_raw = input_fn(th.bold_cyan("▸ Path bmkg_snapshot.json atau foldernya: ")).strip()
            snapshot_path = Path(custom_raw)
        else:
            snapshot_path = snapshots[int(pick) - 1][1]

    geojson_path = state.get("geojson_override") or _discover_geojson(base_dir)

    _emit(
        print_fn,
        [""]
        + th.panel(
            "PILIH WAKTU ANALISIS PRAKIRAAN",
            [
                "  [1] Kondisi prakiraan saat ini     " + th.dim("(langkah prakiraan terdekat)"),
                "  [2] 3 jam berikutnya               " + th.dim("(+3h dari waktu saat ini)"),
                "  [3] 6 jam berikutnya               " + th.dim("(+6h dari waktu saat ini)"),
                "  [4] 12 jam berikutnya              " + th.dim("(+12h dari waktu saat ini)"),
                "  [5] Pilih waktu secara manual      " + th.dim("(daftar jam prakiraan tersedia)"),
                "  [0] Kembali",
            ],
            accent="blue",
        ),
    )

    t_choice = _prompt_choice("Pilihan Anda [0-5]: ", {"0", "1", "2", "3", "4", "5"}, input_fn, print_fn, th)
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
        time_lines = [
            f"  [{idx + 1:>2}] {row['local_datetime']} WIB   ({int(row['valid_points'])} titik valid)"
            for idx, row in times_df.iterrows()
        ]
        time_lines.append("  [ 0] Kembali")
        _emit(print_fn, [""] + th.panel("WAKTU PRAKIRAAN TERSEDIA", time_lines, accent="cyan"))
        valid_t = {"0"} | {str(i + 1) for i in range(len(times_df))}
        pick_t = _prompt_choice("Pilih waktu: ", valid_t, input_fn, print_fn, th)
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
    th: CliTheme = state["theme"]
    print_fn("\n" + th.bold_cyan("KELANA › [01] Pemetaan Suhu Seluruh Kebumen"))
    try:
        snapshot_path, geojson_path, target_time, step = _select_data_source_and_time(
            state, input_fn, print_fn, allow_reuse=False
        )
    except BackToPrevious:
        return

    if not _prompt_yes_no("Mulai proses pemetaan regional? (Y/N): ", input_fn, print_fn, th):
        return

    out_dir: Path = state["out_dir"]
    run_id = generate_run_id("map", runs_dir=out_dir / "runs")
    dirs = prepare_run_dirs(run_id, out_dir=out_dir)
    log_handler = attach_run_file_logger(dirs["reports"])

    def _progress(step_idx: int, total: int, msg: str) -> None:
        print_fn(th.dim(f"  [{step_idx}/{total}] ") + f"{msg}...")

    try:
        print_fn("")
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

        m_rows: list[list[str]] = []
        for m_name, info in res["methods"].items():
            r_obj = info["result"]
            m_rows.append(
                [
                    m_name,
                    f"{info['time_median_s'] * 1000.0:.2f} ms",
                    format_human_pct(info["Er"] * 100.0),
                    f"{r_obj.residual_inf:.2e}",
                    str(r_obj.iterations or "-"),
                ]
            )

        body = [
            f"  Run ID        : {run_id}",
            f"  Waktu         : {res['scenario_time']} WIB",
            f"  Titik Domain  : {stats['domain_nodes_count']} simpul ({stats['anchor_count']} anchor, {stats['unknown_count']} unknown)",
            f"  Suhu Wilayah  : Min {s_stats['temp_min_c']:.2f} °C  |  Rata-rata {s_stats['temp_mean_c']:.2f} °C  |  Maks {s_stats['temp_max_c']:.2f} °C",
            "",
        ]
        body.extend(
            th.table(
                ["Metode", "Median Waktu", "Galat Rel (%)", "Residual", "Iterasi"],
                m_rows,
                alignments=["<", ">", ">", ">", ">"],
                indent="  ",
            )
        )
        body.extend(
            [
                "",
                "  " + th.badge_ok(f"CSV Hasil   : {format_short_path(res['temperature_results_csv'])}"),
                "  " + th.badge_ok(f"Peta Kontur : {format_short_path(res['contour_plot_path'])}"),
                f"  Atribusi      : {config.BMKG_ATTRIBUTION}",
            ]
        )
        if res["is_synthetic"]:
            body.append("  " + th.badge_warn("Menggunakan fixture SYNTHETIC, bukan data BMKG nyata."))

        _emit(print_fn, [""] + th.panel("RINGKASAN HASIL PEMETAAN", body, badge="Selesai", accent="green"))
    except Exception as exc:
        print_fn(th.badge_err(f"Pemetaan gagal: {exc}"))
    finally:
        detach_run_file_logger(log_handler)


def _handle_menu_02_location(
    state: dict[str, Any],
    input_fn: Callable[[str], str],
    print_fn: Callable[[str], None],
) -> None:
    """Menu [02] Estimasi Suhu Lokasi Tertentu."""
    th: CliTheme = state["theme"]
    use_color = None if print_fn is print else False

    while True:
        _emit(
            print_fn,
            [
                "",
                th.bold_cyan("KELANA › [02] Estimasi Suhu Lokasi Tertentu"),
            ]
            + th.panel(
                "PILIH METODE PENCARIAN LOKASI",
                [
                    "  [1] Berdasarkan nama wilayah     " + th.dim("(pilih kecamatan -> desa/kelurahan)"),
                    "  [2] Berdasarkan koordinat GPS    " + th.dim("(masukkan latitude & longitude)"),
                    "  [3] Berdasarkan kecamatan        " + th.dim("(titik tengah atau distribusi kontur)"),
                    "  [0] Kembali",
                ],
                accent="cyan",
            ),
        )
        mode = _prompt_choice("Pilihan Anda [0-3]: ", {"0", "1", "2", "3"}, input_fn, print_fn, th)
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
            print_fn(th.badge_err(f"Gagal memuat model regional: {exc}"))
            continue

        out_dir: Path = state["out_dir"]
        if mode == "1":
            villages_df = bundle["villages_df"]
            districts = sorted(villages_df["kecamatan"].astype(str).unique())
            d_items = [f"[{idx:>2}] {d}" for idx, d in enumerate(districts, start=1)]
            d_body = format_multi_column_items(
                d_items,
                num_cols=3 if len(d_items) > 12 else 1,
                col_width=27,
                indent=" ",
            )
            d_body.extend(["", "  [ 0] Kembali"])
            _emit(print_fn, [""] + th.panel(f"DAFTAR KECAMATAN ({len(districts)})", d_body, accent="blue"))

            d_pick = _prompt_choice(
                f"Pilih kecamatan [0-{len(districts)}]: ",
                {"0"} | {str(i) for i in range(1, len(districts) + 1)},
                input_fn,
                print_fn,
                th,
            )
            if d_pick == "0":
                continue
            chosen_kec = districts[int(d_pick) - 1]
            v_sub = villages_df[villages_df["kecamatan"].astype(str) == chosen_kec].reset_index(drop=True)
            v_items = [f"[{idx + 1:>2}] {row['desa']}" for idx, row in v_sub.iterrows()]
            v_body = format_multi_column_items(
                v_items,
                num_cols=3 if len(v_items) > 10 else 1,
                col_width=27,
                indent=" ",
            )
            v_body.extend(["", "  [ 0] Kembali"])
            _emit(
                print_fn,
                [""] + th.panel(f"DESA/KELURAHAN DI {chosen_kec.upper()} ({len(v_sub)})", v_body, accent="blue"),
            )
            v_pick = _prompt_choice(
                f"Pilih desa [0-{len(v_sub)}]: ",
                {"0"} | {str(i + 1) for i in range(len(v_sub))},
                input_fn,
                print_fn,
                th,
            )
            if v_pick == "0":
                continue
            chosen_row = v_sub.iloc[int(v_pick) - 1]
            print_fn(th.badge_info(f"Lokasi dipilih: {chosen_row['desa']}, Kec. {chosen_kec} ({chosen_row['adm4']})"))
            if not _prompt_yes_no("Lanjutkan estimasi? (Y/N): ", input_fn, print_fn, th):
                continue
            res = locate_by_village(str(chosen_row["adm4"]), bundle, out_dir=out_dir)

        elif mode == "2":
            print_fn(th.dim("  Contoh koordinat Kebumen: Latitude = -7.5500 | Longitude = 109.6200"))
            while True:
                lat_raw = input_fn(th.bold_cyan("▸ Masukkan Latitude  (atau 0 untuk kembali): ")).strip()
                if lat_raw == "0":
                    res = None
                    break
                lon_raw = input_fn(th.bold_cyan("▸ Masukkan Longitude (atau 0 untuk kembali): ")).strip()
                if lon_raw == "0":
                    res = None
                    break
                try:
                    lat_v = parse_decimal_number(lat_raw)
                    lon_v = parse_decimal_number(lon_raw)
                    check_point_in_kebumen(lat_v, lon_v, bundle["regency_geom_utm"])
                except OutsideStudyAreaError:
                    print_fn(th.badge_ok("Format koordinat valid."))
                    print_fn(th.badge_err("Koordinat berada di luar batas wilayah Kabupaten Kebumen."))
                    continue
                except ValueError as exc:
                    print_fn(th.badge_err(str(exc)))
                    continue

                print_fn(th.badge_ok("Format koordinat valid & berada di dalam Kabupaten Kebumen."))
                if not _prompt_yes_no("Lanjutkan estimasi? (Y/N): ", input_fn, print_fn, th):
                    res = None
                    break
                res = locate_by_coordinate(lat_v, lon_v, bundle, out_dir=out_dir)
                break
            if res is None:
                continue

        else:
            districts = sorted(bundle["gdf_utm"]["kecamatan"].astype(str).unique())
            d_items = [f"[{idx:>2}] {d}" for idx, d in enumerate(districts, start=1)]
            d_body = format_multi_column_items(
                d_items,
                num_cols=3 if len(d_items) > 12 else 1,
                col_width=27,
                indent=" ",
            )
            d_body.extend(["", "  [ 0] Kembali"])
            _emit(print_fn, [""] + th.panel(f"DAFTAR KECAMATAN ({len(districts)})", d_body, accent="blue"))
            d_pick = _prompt_choice(
                f"Pilih kecamatan [0-{len(districts)}]: ",
                {"0"} | {str(i) for i in range(1, len(districts) + 1)},
                input_fn,
                print_fn,
                th,
            )
            if d_pick == "0":
                continue
            chosen_kec = districts[int(d_pick) - 1]
            _emit(
                print_fn,
                [""]
                + th.panel(
                    f"PILIH KELUARAN KECAMATAN {chosen_kec.upper()}",
                    [
                        "  [1] Suhu pada titik representatif tengah kecamatan",
                        "  [2] Distribusi & peta kontur seluruh wilayah kecamatan",
                        "  [0] Kembali",
                    ],
                    accent="cyan",
                ),
            )
            k_mode = _prompt_choice("Pilihan Anda [0-2]: ", {"0", "1", "2"}, input_fn, print_fn, th)
            if k_mode == "0":
                continue
            res = locate_by_district(
                chosen_kec,
                bundle,
                distribution=(k_mode == "2"),
                out_dir=out_dir,
            )

        print_fn(format_location_result(res, use_color=use_color))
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
    th: CliTheme = state["theme"]
    while True:
        _emit(
            print_fn,
            [
                "",
                th.bold_cyan("KELANA › [03] Perbandingan Metode Numerik dan Validasi"),
            ]
            + th.panel(
                "PERBANDINGAN METODE & VALIDASI ILMIAH",
                [
                    "  [1] Bandingkan tiga metode pada satu grid   " + th.dim("(kanonik NxN atau regional)"),
                    "  [2] Benchmark ukuran matriks                " + th.dim("(N = 3..30 & h = 4000..1000 m)"),
                    "  [3] Eksperimen kekokohan solver             " + th.dim("(pivoting, tebakan awal, toleransi)"),
                    "  [4] Validasi Leave-One-Out (LOO)            " + th.dim("(MAE, RMSE, baseline IDW)"),
                    "  [0] Kembali",
                ],
                accent="cyan",
            ),
        )
        choice = _prompt_choice("Pilihan Anda [0-4]: ", {"0", "1", "2", "3", "4"}, input_fn, print_fn, th)
        if choice == "0":
            return

        out_dir: Path = state["out_dir"]
        base_dir: Path = state["base_dir"]
        if choice == "1":
            print_fn("\n  Pilih konfigurasi: [1] Kanonik  [2] Regional  [0] Kembali")
            cfg_pick = _prompt_choice("Pilihan [0-2]: ", {"0", "1", "2"}, input_fn, print_fn, th)
            if cfg_pick == "0":
                continue
            run_id = generate_run_id("compare", runs_dir=out_dir / "runs")
            dirs = prepare_run_dirs(run_id, out_dir=out_dir)
            if cfg_pick == "1":
                n_raw = input_fn(th.bold_cyan("▸ Ukuran grid kanonik N (default 10): ")).strip() or "10"
                try:
                    grid_n = int(n_raw)
                except ValueError:
                    print_fn(th.badge_err("N harus bilangan bulat."))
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

            cmp_rows: list[list[str]] = []
            for _, r in res["df"].iterrows():
                er_pct = float(r["Er"]) * 100.0 if pd.notna(r["Er"]) else None
                cmp_rows.append(
                    [
                        str(r["method"]),
                        f"{float(r['time_median_s']) * 1000.0:.2f} ms",
                        str(int(r["iterations"])) if pd.notna(r["iterations"]) else "-",
                        "Ya" if bool(r["converged"]) else "Tidak",
                        format_human_pct(er_pct) if er_pct is not None else "-",
                        f"{float(r['residual_inf']):.2e}" if pd.notna(r["residual_inf"]) else "-",
                    ]
                )
            body = [
                f"  Skenario  : {res['scenario']}  |  Jumlah Unknown (n) = {res['unknowns']}",
                "",
            ] + th.table(
                ["Metode", "Median Waktu", "Iterasi", "Konvergen", "Galat Rel (%)", "Residual"],
                cmp_rows,
                alignments=["<", ">", ">", "^", ">", ">"],
                indent="  ",
            )
            _emit(print_fn, [""] + th.panel("HASIL PERBANDINGAN METODE", body, accent="green"))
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
            if not _prompt_yes_no("Jalankan benchmark lengkap (mungkin memakan beberapa detik)? (Y/N): ", input_fn, print_fn, th):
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
            body = [
                "  " + th.badge_ok(f"Benchmark selesai: {len(res['df'])} baris eksperimen"),
                f"  Gauss-Seidel Konvergen 100% : {'YA' if res['all_gs_converged'] else 'TIDAK'}",
                "  " + th.badge_ok(f"CSV Hasil   : {format_short_path(res['csv_path'])}"),
                "  " + th.badge_ok(f"Grafik      : {format_short_path(res['plot_path'])}"),
            ]
            _emit(print_fn, [""] + th.panel("BENCHMARK SELESAI", body, accent="green"))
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
            rob_rows: list[list[str]] = []
            for r in rows:
                it_s = "-" if pd.isna(r.get("iterations")) else str(int(r["iterations"]))
                ea_s = "-" if pd.isna(r.get("Ea")) else f"{float(r['Ea']):.2e}"
                rob_rows.append(
                    [
                        str(r["scenario"]),
                        str(r["method"]),
                        it_s,
                        "Ya" if bool(r["converged"]) else "Gagal",
                        ea_s,
                    ]
                )
            body = th.table(
                ["Skenario Uji", "Metode", "Iter", "Konvergen", "Ea (Maks)"],
                rob_rows,
                alignments=["<", "<", ">", "^", ">"],
                indent="  ",
            )
            _emit(print_fn, [""] + th.panel("HASIL EKSPERIMEN KEKOKOHAN SOLVER", body, accent="cyan"))

        else:
            try:
                snap, geo, t_time, step = _select_data_source_and_time(
                    state, input_fn, print_fn, allow_reuse=True
                )
            except BackToPrevious:
                continue
            run_id = generate_run_id("validate", runs_dir=out_dir / "runs")
            dirs = prepare_run_dirs(run_id, out_dir=out_dir)
            print_fn(th.badge_info("Menjalankan validasi Leave-One-Out (LOO) seluruh titik valid..."))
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
            val_rows = [
                ["Model Laplace 2D", f"{s['MAE']:.4f} °C", f"{s['RMSE']:.4f} °C", f"{s['max_error']:.4f} °C"],
                ["Baseline IDW", f"{s['MAE_idw']:.4f} °C", f"{s['RMSE_idw']:.4f} °C", f"{s['max_error_idw']:.4f} °C"],
            ]
            body = [
                f"  Waktu Skenario  : {s['scenario']} WIB  |  Titik Dievaluasi: {s['n_points']} desa",
                "",
            ] + th.table(
                ["Pendekatan", "MAE", "RMSE", "Maks Galat"],
                val_rows,
                alignments=["<", ">", ">", ">"],
                indent="  ",
            ) + [
                "",
                th.dim(f"  Catatan: {s['limitation_statement']}"),
                "  " + th.badge_ok(f"CSV Laporan : {format_short_path(res['csv_path'])}"),
            ]
            _emit(print_fn, [""] + th.panel("VALIDASI LEAVE-ONE-OUT (LOO)", body, accent="green"))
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
    th: CliTheme = state["theme"]
    out_dir: Path = state["out_dir"]
    while True:
        df_hist = list_history(out_dir=out_dir)
        loc_files = list_saved_location_results(out_dir=out_dir)

        if df_hist.empty and not loc_files:
            print_fn(th.badge_info("Belum ada riwayat analisis tersimpan."))
            return

        items: list[tuple[str, Any]] = []
        body: list[str] = []
        if not df_hist.empty:
            body.append(th.bold("  Riwayat Eksekusi Terbaru:"))
            h_rows: list[list[str]] = []
            for _, row in df_hist.head(12).iterrows():
                idx = len(items) + 1
                items.append(("run", str(row["run_id"])))
                h_rows.append(
                    [f"[{idx:>2}]", str(row["run_id"]), str(row["waktu_skenario"]), str(row["ringkasan"])[:34]]
                )
            body.extend(
                th.table(
                    ["No", "Run ID", "Waktu Skenario", "Ringkasan"],
                    h_rows,
                    alignments=["^", "<", "<", "<"],
                    indent="  ",
                )
            )

        if loc_files:
            if body:
                body.append("")
            body.append(th.bold("  Hasil Lokasi Tersimpan (results/locations):"))
            loc_items: list[str] = []
            for lf in loc_files[:9]:
                idx = len(items) + 1
                items.append(("loc", lf))
                loc_items.append(f"[{idx:>2}] {lf.name}")
            body.extend(format_multi_column_items(loc_items, num_cols=2, col_width=40, indent="  "))

        body.extend(["", "  [ 0] Kembali"])
        _emit(
            print_fn,
            [
                "",
                th.bold_cyan("KELANA › [04] Riwayat dan Hasil Analisis"),
            ]
            + th.panel("ARSIP RIWAYAT & HASIL TERSIMPAN", body, accent="blue"),
        )

        valid = {"0"} | {str(i) for i in range(1, len(items) + 1)}
        pick = _prompt_choice(f"Pilih nomor untuk melihat detail [0-{len(items)}]: ", valid, input_fn, print_fn, th)
        if pick == "0":
            return

        kind, payload = items[int(pick) - 1]
        if kind == "run":
            try:
                detail = get_run_detail(payload, out_dir=out_dir)
                meta = detail["meta"]
                d_body = [
                    f"  Detail Run ID : {detail['run_id']}",
                    f"  Jenis         : {meta['jenis']}",
                    f"  Skenario      : {meta['waktu_skenario']}",
                    f"  Parameter     : {meta['parameters']}",
                    f"  Ringkasan     : {meta['summary']}",
                    "  Berkas        :",
                ] + [f"    - {format_short_path(fp)}" for fp in detail["existing_files"]]
                _emit(print_fn, [""] + th.panel(f"DETAIL RUN {detail['run_id']}", d_body, accent="cyan"))
            except FileNotFoundError as exc:
                print_fn(th.badge_warn(str(exc)))
        else:
            df_loc = pd.read_csv(payload)
            row0 = df_loc.iloc[0]
            l_body = [
                f"  Berkas      : {format_short_path(payload)}",
                f"  Lokasi      : {row0.get('village', '-')} / {row0.get('district', '-')}",
                f"  Waktu       : {row0.get('forecast_time', '-')} WIB",
                f"  Gauss / LU  : {float(row0['t_gauss']):.15f} °C  |  {float(row0['t_lu']):.15f} °C",
                f"  Gauss-Seidel: {float(row0['t_seidel']):.15f} °C  (Interpolasi: {row0.get('interp', '-')})",
            ]
            _emit(print_fn, [""] + th.panel(f"DETAIL BERKAS {payload.name}", l_body, accent="cyan"))


def run_interactive_menu(
    base_dir: Path = config.BASE_DIR,
    out_dir: Path = config.RESULTS_DIR,
    cell_size_m: float = config.REGIONAL_CELL_SIZE_M,
    repeats: int = config.TIMING_REPEATS,
    geojson_override: Path | None = None,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
    use_color: bool | None = None,
) -> int:
    """Menjalankan loop menu utama interaktif KELANA."""
    resolved_color = (False if print_fn is not print else use_color)
    th = CliTheme(use_color=resolved_color, width=96)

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
        "theme": th,
    }

    while True:
        banner_lines = th.banner(
            "K E L A N A",
            subtitle="Kebumen Estimation across Locations: Analysis of Numerical Air-temperature",
            meta_lines=[
                f"Wilayah Studi : Kabupaten Kebumen, Jawa Tengah   |   Grid Regional : h = {cell_size_m:.0f} m",
                "Solver Aktif  : Eliminasi Gauss (Utama)  •  LU Doolittle  •  Iterasi Gauss-Seidel",
            ],
        )
        menu_lines = th.panel(
            "MENU UTAMA",
            [
                "  [01] Pemetaan Suhu Seluruh Kebumen          " + th.dim("Peta kontur & tabel grid seluruh kabupaten"),
                "  [02] Estimasi Suhu Lokasi Tertentu          " + th.dim("Cari desa, koordinat GPS, atau kecamatan"),
                "  [03] Perbandingan Metode Numerik & Validasi " + th.dim("Uji Gauss vs LU vs Seidel dan validasi LOO"),
                "  [04] Riwayat dan Hasil Analisis             " + th.dim("Lihat arsip eksekusi, CSV lokasi, & laporan"),
                "  [00] Keluar                                 " + th.dim("Tutup program KELANA dengan aman"),
            ],
            accent="blue",
        )
        _emit(print_fn, [""] + banner_lines + [""] + menu_lines)

        choice = _prompt_choice(
            "Pilihan Anda [00-04]: ",
            {"0", "00", "1", "01", "2", "02", "3", "03", "4", "04"},
            input_fn,
            print_fn,
            th,
        )
        if choice == "0":
            print_fn(th.badge_ok("Terima kasih telah menggunakan KELANA."))
            return config.EXIT_SUCCESS
        if choice == "1":
            _handle_menu_01_mapping(state, input_fn, print_fn)
        elif choice == "2":
            _handle_menu_02_location(state, input_fn, print_fn)
        elif choice == "3":
            _handle_menu_03_analysis(state, input_fn, print_fn)
        elif choice == "4":
            _handle_menu_04_history(state, input_fn, print_fn)
