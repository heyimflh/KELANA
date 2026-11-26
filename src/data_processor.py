"""Pembersihan, validasi, dan pemrosesan JSON prakiraan BMKG menjadi tabel siap pakai."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from shapely.geometry import Point

import config
from src.coordinate_converter import to_utm
from src.data_fetcher import load_snapshot_manifest

logger = logging.getLogger(__name__)

TEMPERATURE_COLUMNS = [
    "adm4",
    "desa",
    "kecamatan",
    "latitude",
    "longitude",
    "easting_m",
    "northing_m",
    "local_datetime",
    "temperature_c",
    "bmkg_humidity",
    "bmkg_wind_speed",
    "bmkg_wind_dir",
    "bmkg_rain",
    "bmkg_cloud",
    "bmkg_weather_desc",
    "analysis_date",
    "fetched_at",
]

VILLAGE_COLUMNS = [
    "adm4",
    "desa",
    "kecamatan",
    "tipe",
    "latitude",
    "longitude",
    "easting_m",
    "northing_m",
]


def _safe_float(value: Any) -> float | None:
    """Mengonversi nilai menjadi float berhingga atau None bila tidak valid."""
    if value is None or value == "":
        return None
    try:
        val = float(value)
        return val if np.isfinite(val) else None
    except (TypeError, ValueError):
        return None


def _extract_location_meta(payload: dict[str, Any], data_entry: dict[str, Any] | None = None) -> dict[str, Any]:
    """Mengambil objek lokasi dari tingkat root atau elemen data BMKG."""
    root_loc = payload.get("lokasi") if isinstance(payload.get("lokasi"), dict) else {}
    entry_loc = (
        data_entry.get("lokasi")
        if data_entry is not None and isinstance(data_entry.get("lokasi"), dict)
        else {}
    )
    merged = {**root_loc, **entry_loc}
    return merged


def parse_weather(
    payload: dict[str, Any],
    fetched_at: str = "",
    tipe: str = "",
) -> list[dict[str, Any]]:
    """Mem-parsing satu payload JSON BMKG bersarang (data -> cuaca -> list -> item)."""
    if not isinstance(payload, dict):
        raise ValueError("Payload BMKG harus berupa dict JSON.")

    data_list = payload.get("data")
    if not isinstance(data_list, list):
        raise ValueError("Struktur JSON BMKG tidak memiliki list 'data'.")

    rows: list[dict[str, Any]] = []
    for entry in data_list:
        if not isinstance(entry, dict):
            continue
        loc = _extract_location_meta(payload, entry)
        adm4 = str(loc.get("adm4", "")).strip()
        desa = str(loc.get("desa", "")).strip()
        kecamatan = str(loc.get("kecamatan", "")).strip()
        lat = _safe_float(loc.get("lat"))
        lon = _safe_float(loc.get("lon"))

        cuaca_groups = entry.get("cuaca")
        if not isinstance(cuaca_groups, list):
            continue

        for sub_list in cuaca_groups:
            if isinstance(sub_list, dict):
                items = [sub_list]
            elif isinstance(sub_list, list):
                items = sub_list
            else:
                continue

            for item in items:
                if not isinstance(item, dict):
                    continue
                local_dt = str(item.get("local_datetime", "")).strip()
                temp_val = _safe_float(item.get("t"))
                analysis_dt = str(item.get("analysis_date", "")).strip()

                rows.append(
                    {
                        "adm4": adm4,
                        "desa": desa,
                        "kecamatan": kecamatan,
                        "tipe": tipe,
                        "latitude": lat,
                        "longitude": lon,
                        "local_datetime": local_dt,
                        "temperature_c": temp_val,
                        "bmkg_humidity": _safe_float(item.get("hu")),
                        "bmkg_wind_speed": _safe_float(item.get("ws")),
                        "bmkg_wind_dir": str(item.get("wd", item.get("wd_to", ""))).strip(),
                        "bmkg_rain": _safe_float(item.get("tp", item.get("rr"))),
                        "bmkg_cloud": _safe_float(item.get("tcc")),
                        "bmkg_weather_desc": str(
                            item.get("weather_desc", item.get("weather_desc_en", ""))
                        ).strip(),
                        "analysis_date": analysis_dt,
                        "fetched_at": fetched_at,
                    }
                )
    return rows


def _in_kebumen_bbox(lat: float, lon: float) -> bool:
    """Memeriksa apakah koordinat berada di kotak batas Kebumen + toleransi."""
    bbox = config.KEBUMEN_BBOX_WGS84
    return (
        bbox["min_lat"] <= lat <= bbox["max_lat"]
        and bbox["min_lon"] <= lon <= bbox["max_lon"]
    )


def process_snapshot(
    snapshot_path: Path | None = None,
    adm4_csv: Path | None = None,
    out_temp_csv: Path = config.TEMPERATURE_CSV,
    out_villages_csv: Path = config.VILLAGES_CSV,
    kebumen_polygon: Any = None,
) -> dict[str, Any]:
    """Memproses berkas snapshot JSON BMKG menjadi temperature_data.csv dan kebumen_villages.csv."""
    manifest_path, manifest = load_snapshot_manifest(snapshot_path)
    raw_dir = manifest_path.parent
    fetched_at = str(manifest.get("fetched_at", ""))
    is_synthetic = bool(manifest.get("is_synthetic", False))

    adm4_tipe_map: dict[str, str] = {}
    if adm4_csv is not None and adm4_csv.exists():
        meta_df = pd.read_csv(adm4_csv, dtype=str).fillna("")
        if "adm4" in meta_df.columns and "tipe" in meta_df.columns:
            adm4_tipe_map = dict(
                zip(meta_df["adm4"].str.strip(), meta_df["tipe"].str.strip())
            )

    file_entries = manifest.get("files", [])
    raw_rows: list[dict[str, Any]] = []
    parse_errors: list[dict[str, str]] = []

    if file_entries:
        for item in file_entries:
            rel_file = item.get("file", "")
            fpath = raw_dir / rel_file
            if not fpath.exists():
                parse_errors.append({"file": str(fpath), "error": "Berkas JSON tidak ditemukan"})
                continue
            try:
                with fpath.open("r", encoding="utf-8") as fh:
                    payload = json.load(fh)
                tipe_val = str(item.get("tipe") or adm4_tipe_map.get(str(item.get("adm4", "")), ""))
                raw_rows.extend(parse_weather(payload, fetched_at=fetched_at, tipe=tipe_val))
            except Exception as exc:
                parse_errors.append({"file": str(fpath), "error": str(exc)})
    else:
        for fpath in sorted(raw_dir.glob("bmkg_*.json")):
            if fpath.name == "bmkg_snapshot.json":
                continue
            try:
                with fpath.open("r", encoding="utf-8") as fh:
                    payload = json.load(fh)
                raw_rows.extend(parse_weather(payload, fetched_at=fetched_at))
            except Exception as exc:
                parse_errors.append({"file": str(fpath), "error": str(exc)})

    if not raw_rows:
        raise ValueError("Tidak ada baris prakiraan cuaca yang berhasil diparsing dari snapshot.")

    df_all = pd.DataFrame(raw_rows)
    warnings: list[str] = []
    excluded_rows: list[dict[str, Any]] = []

    t_min, t_max = config.TEMP_VALID_RANGE_C
    valid_records: list[dict[str, Any]] = []

    for row in df_all.to_dict(orient="records"):
        reasons: list[str] = []
        adm4 = str(row.get("adm4", "")).strip()
        lat = row.get("latitude")
        lon = row.get("longitude")
        temp = row.get("temperature_c")
        local_dt = str(row.get("local_datetime", "")).strip()

        if not adm4:
            reasons.append("adm4 kosong")
        if not local_dt:
            reasons.append("local_datetime kosong")
        if temp is None or not (t_min <= float(temp) <= t_max):
            reasons.append(f"suhu di luar rentang [{t_min}, {t_max}] °C ({temp})")
        if lat is None or lon is None or not _in_kebumen_bbox(float(lat), float(lon)):
            reasons.append(f"koordinat di luar bounding box Kebumen ({lat}, {lon})")
        elif kebumen_polygon is not None:
            if not kebumen_polygon.contains(Point(float(lon), float(lat))):
                # Catat peringatan jika di dalam bbox tapi di luar poligon tepat
                warnings.append(
                    f"ADM4 {adm4} ({row.get('desa')}) berada di tepi/luar poligon batas Kebumen."
                )

        if reasons:
            excluded_rows.append(
                {
                    "adm4": adm4,
                    "desa": row.get("desa", ""),
                    "local_datetime": local_dt,
                    "reason": "; ".join(reasons),
                }
            )
            continue

        valid_records.append(row)

    if not valid_records:
        raise ValueError(
            "Seluruh baris data gagal validasi kualitas (suhu/koordinat/waktu)."
        )

    df_clean = pd.DataFrame(valid_records)
    before_dedup = len(df_clean)
    df_clean = df_clean.sort_values(by=["fetched_at", "analysis_date"], kind="stable")
    df_clean = df_clean.drop_duplicates(subset=["adm4", "local_datetime"], keep="last").reset_index(
        drop=True
    )
    dedup_removed = before_dedup - len(df_clean)
    if dedup_removed > 0:
        warnings.append(f"{dedup_removed} baris duplikat (adm4, local_datetime) dibuang.")

    eastings, northings = to_utm(
        df_clean["longitude"].to_numpy(dtype=float),
        df_clean["latitude"].to_numpy(dtype=float),
    )
    df_clean["easting_m"] = eastings
    df_clean["northing_m"] = northings

    temp_df = df_clean[TEMPERATURE_COLUMNS].copy()
    villages_df = (
        df_clean[VILLAGE_COLUMNS]
        .drop_duplicates(subset=["adm4"], keep="last")
        .sort_values(by=["kecamatan", "desa"], kind="stable")
        .reset_index(drop=True)
    )

    out_temp_csv.parent.mkdir(parents=True, exist_ok=True)
    out_villages_csv.parent.mkdir(parents=True, exist_ok=True)
    temp_df.to_csv(out_temp_csv, index=False)
    villages_df.to_csv(out_villages_csv, index=False)

    times_df = list_available_forecast_times(temp_df)

    return {
        "snapshot_manifest": str(manifest_path),
        "fetched_at": fetched_at,
        "is_synthetic": is_synthetic,
        "total_parsed_rows": int(len(df_all)),
        "valid_rows": int(len(temp_df)),
        "excluded_count": len(excluded_rows),
        "excluded_rows": excluded_rows,
        "dedup_removed": int(dedup_removed),
        "village_count": int(len(villages_df)),
        "available_times": times_df,
        "parse_errors": parse_errors,
        "warnings": warnings,
        "temperature_csv": str(out_temp_csv),
        "villages_csv": str(out_villages_csv),
    }


def list_available_forecast_times(df: pd.DataFrame) -> pd.DataFrame:
    """Mengembalikan daftar waktu prakiraan tersedia beserta jumlah titik valid per waktu."""
    if df.empty:
        return pd.DataFrame(columns=["local_datetime", "valid_points"])
    grouped = (
        df.groupby("local_datetime", as_index=False)["adm4"]
        .nunique()
        .rename(columns={"adm4": "valid_points"})
        .sort_values(by="local_datetime", kind="stable")
        .reset_index(drop=True)
    )
    return grouped


def _parse_local_datetime(dt_str: str) -> datetime:
    """Mem-parsing string waktu lokal BMKG secara fleksibel."""
    cleaned = dt_str.strip().replace("T", " ")
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(cleaned[:19], fmt)
        except ValueError:
            continue
    return datetime.fromisoformat(dt_str)


def select_scenario_time(
    df: pd.DataFrame,
    target_time: str | None = None,
    step: str = "now",
    reference_now: datetime | None = None,
) -> tuple[str, pd.DataFrame, dict[str, Any]]:
    """Memilih satu waktu prakiraan skenario dan menyaring titik valid untuk waktu tersebut."""
    if df.empty:
        raise ValueError("Tabel suhu kosong; jalankan 'process' terlebih dahulu.")

    available = sorted(df["local_datetime"].dropna().astype(str).unique().tolist())
    if not available:
        raise ValueError("Tidak ada nilai local_datetime pada tabel suhu.")

    parsed_map = {s: _parse_local_datetime(s) for s in available}

    if target_time is not None:
        target_norm = target_time.strip()
        if target_norm in parsed_map:
            chosen = target_norm
        else:
            req_dt = _parse_local_datetime(target_norm)
            chosen = min(
                available,
                key=lambda s: abs((parsed_map[s] - req_dt).total_seconds()),
            )
    else:
        step_offsets = {"now": 0, "+3h": 3, "+6h": 6, "+12h": 12}
        if step not in step_offsets:
            raise ValueError(f"Langkah waktu tidak valid: {step!r}")
        # Hindari memilih slot waktu minoritas (risiko R5) bila ada slot mayoritas
        counts = df.groupby("local_datetime")["adm4"].nunique().to_dict()
        max_pts = max(counts.values())
        candidate_times = [
            s for s in available if counts.get(s, 0) >= max(1, int(0.5 * max_pts))
        ] or available

        now_dt = (reference_now or datetime.now()).replace(tzinfo=None)
        # Langkah terdekat dengan waktu saat ini sebagai baseline "now"
        base_str = min(
            candidate_times,
            key=lambda s: abs((parsed_map[s].replace(tzinfo=None) - now_dt).total_seconds()),
        )
        if step_offsets[step] == 0:
            chosen = base_str
        else:
            target_dt = parsed_map[base_str].replace(tzinfo=None) + timedelta(
                hours=step_offsets[step]
            )
            chosen = min(
                candidate_times,
                key=lambda s: abs(
                    (parsed_map[s].replace(tzinfo=None) - target_dt).total_seconds()
                ),
            )

    all_adm4 = set(df["adm4"].astype(str).unique())
    df_scenario = df[df["local_datetime"].astype(str) == chosen].copy().reset_index(drop=True)
    present_adm4 = set(df_scenario["adm4"].astype(str).unique())
    missing_adm4 = sorted(all_adm4 - present_adm4)

    meta = {
        "chosen_time": chosen,
        "total_villages_in_dataset": len(all_adm4),
        "valid_points_at_time": len(present_adm4),
        "missing_points_count": len(missing_adm4),
        "missing_adm4": missing_adm4,
    }
    return chosen, df_scenario, meta
