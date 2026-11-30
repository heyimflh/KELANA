"""Akuisisi data prakiraan cuaca BMKG, pembatasan laju, retry, dan arsip snapshot."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import requests

import config

logger = logging.getLogger(__name__)

_ADM4_KEBUMEN_PATTERN = re.compile(r"^33\.05\.\d{2}\.\d{4}$")
_REQUIRED_ADM4_COLUMNS = ("adm4", "desa", "kecamatan", "tipe")


def validate_adm4_csv(
    path: Path = config.ADM4_CSV,
    allow_synthetic: bool = False,
) -> dict[str, Any]:
    """Memvalidasi berkas CSV daftar ADM4 Kebumen tanpa mengarang kode wilayah."""
    result: dict[str, Any] = {
        "path": str(path),
        "exists": path.exists(),
        "valid": False,
        "row_count": 0,
        "errors": [],
        "warnings": [],
        "duplicate_adm4": [],
    }
    if not path.exists():
        result["errors"].append(
            f"Berkas daftar ADM4 tidak ditemukan: {path}. "
            "Silakan isi data nyata sesuai petunjuk di docs/DATA_TODO.md."
        )
        return result

    try:
        df = pd.read_csv(path, dtype=str).fillna("")
    except Exception as exc:
        result["errors"].append(f"Gagal membaca CSV ADM4 ({path}): {exc}")
        return result

    missing_cols = [c for c in _REQUIRED_ADM4_COLUMNS if c not in df.columns]
    if missing_cols:
        result["errors"].append(
            f"Kolom wajib hilang di {path}: {', '.join(missing_cols)}"
        )
        return result

    result["row_count"] = int(len(df))
    if df.empty:
        result["errors"].append(
            f"Berkas {path} belum memiliki baris data ADM4. "
            "Lengkapi kode wilayah resmi 33.05.xx.xxxx sesuai docs/DATA_TODO.md."
        )
        return result

    seen: set[str] = set()
    for idx, row in df.iterrows():
        adm4 = str(row["adm4"]).strip()
        desa = str(row["desa"]).strip()
        kecamatan = str(row["kecamatan"]).strip()
        row_num = int(idx) + 2  # Termasuk header CSV

        if not adm4 or not desa or not kecamatan:
            result["errors"].append(
                f"Baris {row_num}: kolom adm4, desa, atau kecamatan kosong."
            )
            continue

        if not allow_synthetic and not _ADM4_KEBUMEN_PATTERN.match(adm4):
            result["errors"].append(
                f"Baris {row_num}: kode ADM4 '{adm4}' tidak sesuai pola Kebumen (33.05.xx.xxxx)."
            )

        if adm4 in seen:
            result["duplicate_adm4"].append(adm4)
            result["warnings"].append(f"Baris {row_num}: duplikat ADM4 '{adm4}'.")
        seen.add(adm4)

    result["valid"] = len(result["errors"]) == 0
    return result


def load_adm4_list(
    path: Path = config.ADM4_CSV,
    allow_synthetic: bool = False,
) -> pd.DataFrame:
    """Membaca dan memvalidasi daftar ADM4 Kebumen dari berkas CSV."""
    report = validate_adm4_csv(path, allow_synthetic=allow_synthetic)
    if not report["valid"]:
        raise ValueError(" | ".join(report["errors"]))

    df = pd.read_csv(path, dtype=str).fillna("")
    for col in _REQUIRED_ADM4_COLUMNS:
        df[col] = df[col].astype(str).str.strip()
    df = df.drop_duplicates(subset=["adm4"], keep="first").reset_index(drop=True)
    return df


class PermanentFetchError(RuntimeError):
    """Error HTTP permanen (seperti 404 Not Found) yang tidak perlu di-retry."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def fetch_adm4_weather(
    adm4: str,
    session: requests.Session | None = None,
    url: str = config.BMKG_URL,
    timeout_s: float = config.REQUEST_TIMEOUT_S,
    max_retries: int = config.MAX_RETRIES,
    backoff_factor: float = config.RETRY_BACKOFF_FACTOR,
    sleep_fn: Callable[[float], None] = time.sleep,
    on_retry: Callable[[int, int, float, Exception], None] | None = None,
    quiet_logs: bool = False,
) -> dict[str, Any]:
    """Mengambil JSON prakiraan cuaca BMKG untuk satu kode ADM4 dengan retry terbatas."""
    owns_session = session is None
    sess = session or requests.Session()
    last_exc: Exception | None = None

    try:
        for attempt in range(max(1, max_retries)):
            try:
                resp = sess.get(url, params={"adm4": adm4}, timeout=timeout_s)
                status = int(resp.status_code)
                if status in (408, 429) or status >= 500:
                    raise requests.HTTPError(
                        f"HTTP {status} dari server BMKG untuk {adm4}",
                        response=resp,
                    )
                if 400 <= status < 500:
                    raise PermanentFetchError(
                        f"HTTP {status} ({resp.reason or 'Client Error'}): kode ADM4 {adm4} tidak tersedia di API BMKG",
                        status_code=status,
                    )
                resp.raise_for_status()
                payload = resp.json()
                if not isinstance(payload, dict):
                    raise ValueError(f"Respons JSON BMKG bukan objek dict untuk {adm4}.")
                return payload
            except PermanentFetchError:
                raise
            except (requests.RequestException, ValueError) as exc:
                last_exc = exc
                if attempt + 1 < max_retries:
                    wait_s = float(backoff_factor) ** attempt
                    if on_retry is not None:
                        on_retry(attempt + 1, max_retries, wait_s, exc)
                    log_fn = logger.debug if quiet_logs else logger.warning
                    log_fn(
                        "Gagal fetch ADM4 %s (percobaan %d/%d): %s. Menunggu %.1f dtk...",
                        adm4,
                        attempt + 1,
                        max_retries,
                        exc,
                        wait_s,
                    )
                    sleep_fn(wait_s)
    finally:
        if owns_session:
            sess.close()

    raise RuntimeError(
        f"Gagal mengambil data BMKG untuk ADM4 {adm4} setelah {max_retries} percobaan: {last_exc}"
    )


def fetch_owm_fallback(
    lat: float,
    lon: float,
    session: requests.Session | None = None,
    timeout_s: float = config.REQUEST_TIMEOUT_S,
) -> dict[str, Any]:
    """Cadangan OpenWeatherMap API (P2) bila BMKG tidak dapat diakses dan API key tersedia."""
    api_key = os.environ.get(config.OWM_API_KEY_ENV, "").strip()
    if not api_key:
        raise RuntimeError(
            f"Variabel lingkungan {config.OWM_API_KEY_ENV} belum diatur untuk cadangan OpenWeatherMap."
        )
    owns_session = session is None
    sess = session or requests.Session()
    try:
        resp = sess.get(
            config.OWM_URL,
            params={"lat": lat, "lon": lon, "appid": api_key, "units": "metric"},
            timeout=timeout_s,
        )
        resp.raise_for_status()
        return resp.json()
    finally:
        if owns_session:
            sess.close()


def _sanitize_filename_token(token: str) -> str:
    """Membersihkan token ADM4 agar aman dipakai sebagai nama berkas."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", token)


def load_snapshot_manifest(snapshot_path: Path | None = None) -> tuple[Path, dict[str, Any]]:
    """Memuat manifest bmkg_snapshot.json dari direktori atau path manifest."""
    target = snapshot_path or config.SNAPSHOT_MANIFEST_JSON
    if target.is_dir():
        manifest_path = target / "bmkg_snapshot.json"
    else:
        manifest_path = target

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest snapshot tidak ditemukan: {manifest_path}. "
            "Jalankan 'fetch' saat online atau pilih direktori snapshot yang valid."
        )

    with manifest_path.open("r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    return manifest_path, manifest


def _prune_stale_snapshot_files(raw_dir: Path, keep_filenames: set[str]) -> int:
    """Menghapus berkas JSON BMKG lama yang tidak lagi direferensikan oleh manifest baru."""
    removed = 0
    for old_file in raw_dir.glob("bmkg_*.json"):
        if old_file.name == "bmkg_snapshot.json" or old_file.name in keep_filenames:
            continue
        try:
            old_file.unlink()
            removed += 1
        except OSError:
            pass
    return removed


def fetch_bmkg_snapshot(
    adm4_csv: Path = config.ADM4_CSV,
    raw_dir: Path = config.RAW_DATA_DIR,
    delay_s: float = config.REQUEST_DELAY_S,
    timeout_s: float = config.REQUEST_TIMEOUT_S,
    max_retries: int = config.MAX_RETRIES,
    offline: bool = False,
    snapshot_path: Path | None = None,
    allow_synthetic: bool = False,
    session: requests.Session | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    prune_old: bool = True,
) -> dict[str, Any]:
    """Mengambil snapshot data BMKG secara sekuensial dengan rate limit atau memuat snapshot offline."""
    if offline:
        manifest_path, manifest = load_snapshot_manifest(snapshot_path or raw_dir)
        logger.info("Mode offline: memakai snapshot %s", manifest_path)
        return manifest

    effective_delay = max(float(delay_s), config.REQUEST_DELAY_S)
    adm4_df = load_adm4_list(adm4_csv, allow_synthetic=allow_synthetic)
    raw_dir.mkdir(parents=True, exist_ok=True)
    total_rows = int(len(adm4_df))

    fetched_dt = datetime.now(timezone.utc).astimezone()
    fetched_iso = fetched_dt.isoformat()
    ts_tag = fetched_dt.strftime("%Y%m%d_%H%M%S")

    saved_files: list[dict[str, Any]] = []
    unavailable_adm4: list[dict[str, Any]] = []
    failed_adm4: list[dict[str, Any]] = []

    owns_session = session is None
    sess = session or requests.Session()
    if hasattr(sess, "headers") and isinstance(sess.headers, dict):
        sess.headers.setdefault("User-Agent", "KELANA/2.0 (Kebumen Spatial Temperature Estimator)")
        sess.headers.setdefault("Accept", "application/json")
    last_req_ts: float | None = None
    quiet_logs = progress_cb is not None

    if progress_cb is not None:
        progress_cb({"phase": "start", "total": total_rows, "delay_s": effective_delay})

    try:
        for idx, (_, row) in enumerate(adm4_df.iterrows(), start=1):
            adm4 = str(row["adm4"])
            desa = str(row["desa"])
            kecamatan = str(row["kecamatan"])
            tipe = str(row.get("tipe", ""))

            if progress_cb is not None:
                progress_cb(
                    {
                        "phase": "fetching",
                        "index": idx,
                        "total": total_rows,
                        "adm4": adm4,
                        "desa": desa,
                        "kecamatan": kecamatan,
                    }
                )

            # Patuhi rate limit >= 1.1 detik antar-request secara sekuensial
            if last_req_ts is not None:
                elapsed = monotonic_fn() - last_req_ts
                if elapsed < effective_delay:
                    sleep_fn(effective_delay - elapsed)

            def _notify_retry(attempt_num: int, max_att: int, wait_s: float, exc: Exception) -> None:
                if progress_cb is not None:
                    progress_cb(
                        {
                            "phase": "waiting_retry",
                            "index": idx,
                            "total": total_rows,
                            "adm4": adm4,
                            "desa": desa,
                            "kecamatan": kecamatan,
                            "attempt": attempt_num,
                            "max_retries": max_att,
                            "wait_s": wait_s,
                            "reason": str(exc),
                        }
                    )

            try:
                payload = fetch_adm4_weather(
                    adm4=adm4,
                    session=sess,
                    timeout_s=timeout_s,
                    max_retries=max_retries,
                    sleep_fn=sleep_fn,
                    on_retry=_notify_retry if progress_cb is not None else None,
                    quiet_logs=quiet_logs,
                )
                last_req_ts = monotonic_fn()
                fname = f"bmkg_{_sanitize_filename_token(adm4)}_{ts_tag}.json"
                out_file = raw_dir / fname
                with out_file.open("w", encoding="utf-8") as fh:
                    json.dump(payload, fh, ensure_ascii=False, indent=2)
                saved_files.append(
                    {
                        "adm4": adm4,
                        "desa": desa,
                        "kecamatan": kecamatan,
                        "tipe": tipe,
                        "file": fname,
                    }
                )
                if progress_cb is not None:
                    progress_cb(
                        {
                            "phase": "item_done",
                            "index": idx,
                            "total": total_rows,
                            "adm4": adm4,
                            "desa": desa,
                            "kecamatan": kecamatan,
                            "status": "ok",
                        }
                    )
            except PermanentFetchError as exc:
                last_req_ts = monotonic_fn()
                log_fn = logger.debug if quiet_logs else logger.info
                log_fn(
                    "ADM4 %s (%s, Kec. %s) tidak tersedia di API BMKG (HTTP %s), dilewati.",
                    adm4,
                    desa,
                    kecamatan,
                    exc.status_code,
                )
                unavailable_adm4.append(
                    {
                        "adm4": adm4,
                        "desa": desa,
                        "kecamatan": kecamatan,
                        "status_code": exc.status_code,
                        "reason": str(exc),
                    }
                )
                if progress_cb is not None:
                    progress_cb(
                        {
                            "phase": "item_done",
                            "index": idx,
                            "total": total_rows,
                            "adm4": adm4,
                            "desa": desa,
                            "kecamatan": kecamatan,
                            "status": "unavailable",
                            "detail": str(exc),
                        }
                    )
            except Exception as exc:
                last_req_ts = monotonic_fn()
                log_fn = logger.debug if quiet_logs else logger.error
                log_fn("Gagal mengambil ADM4 %s (%s): %s", adm4, desa, exc)
                failed_adm4.append(
                    {
                        "adm4": adm4,
                        "desa": desa,
                        "kecamatan": kecamatan,
                        "error": str(exc),
                    }
                )
                if progress_cb is not None:
                    progress_cb(
                        {
                            "phase": "item_done",
                            "index": idx,
                            "total": total_rows,
                            "adm4": adm4,
                            "desa": desa,
                            "kecamatan": kecamatan,
                            "status": "failed",
                            "detail": str(exc),
                        }
                    )
    finally:
        if owns_session:
            sess.close()

    pruned_count = 0
    if prune_old and len(saved_files) > 0:
        keep_names = {str(item["file"]) for item in saved_files}
        pruned_count = _prune_stale_snapshot_files(raw_dir, keep_names)

    manifest = {
        "fetched_at": fetched_iso,
        "source": "BMKG",
        "attribution": config.BMKG_ATTRIBUTION,
        "is_synthetic": False,
        "adm4_csv": str(adm4_csv),
        "total_requested": total_rows,
        "success_count": len(saved_files),
        "unavailable_count": len(unavailable_adm4),
        "failure_count": len(failed_adm4),
        "pruned_count": pruned_count,
        "unavailable_adm4": unavailable_adm4,
        "failed_adm4": failed_adm4,
        "files": saved_files,
    }
    manifest_path = raw_dir / "bmkg_snapshot.json"
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)

    if progress_cb is not None:
        progress_cb(
            {
                "phase": "complete",
                "total": total_rows,
                "pruned_count": pruned_count,
                "manifest": manifest,
            }
        )

    if len(saved_files) == 0:
        raise RuntimeError(
            "Seluruh request ke BMKG gagal (0 sukses). "
            "Periksa koneksi internet, kode ADM4, atau jalankan dengan snapshot lokal (--offline)."
        )

    return manifest
