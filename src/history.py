"""Manajemen riwayat eksekusi, run_id, metadata JSON, dan laporan run_report.md."""

from __future__ import annotations

import json
import logging
import platform
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import config

HISTORY_COLUMNS = [
    "run_id",
    "jenis",
    "waktu_eksekusi",
    "waktu_skenario",
    "parameter",
    "snapshot",
    "ringkasan",
    "lokasi_berkas",
]


def generate_run_id(
    kind: str,
    dt: datetime | None = None,
    runs_dir: Path = config.RUNS_DIR,
) -> str:
    """Membuat run_id unik berformat YYYYMMDD-HHMMSS-<jenis>."""
    now_dt = dt or datetime.now(timezone.utc).astimezone()
    safe_kind = kind.strip().lower().replace(" ", "_")
    base_id = f"{now_dt.strftime('%Y%m%d-%H%M%S')}-{safe_kind}"
    candidate = base_id
    counter = 1
    while (runs_dir / candidate).exists():
        candidate = f"{base_id}-{counter:02d}"
        counter += 1
    return candidate


def prepare_run_dirs(
    run_id: str,
    out_dir: Path = config.RESULTS_DIR,
) -> dict[str, Path]:
    """Menyiapkan struktur folder hasil runs/<run_id>/{csv,plots,reports}."""
    run_root = out_dir / "runs" / run_id
    csv_dir = run_root / "csv"
    plot_dir = run_root / "plots"
    report_dir = run_root / "reports"
    for d in (csv_dir, plot_dir, report_dir):
        d.mkdir(parents=True, exist_ok=True)
    return {
        "root": run_root,
        "csv": csv_dir,
        "plots": plot_dir,
        "reports": report_dir,
    }


def attach_run_file_logger(report_dir: Path) -> logging.FileHandler:
    """Menambahkan file handler logging untuk run_id tertentu (NFR-09)."""
    report_dir.mkdir(parents=True, exist_ok=True)
    log_path = report_dir / "run.log"
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    logging.getLogger().addHandler(handler)
    return handler


def detach_run_file_logger(handler: logging.FileHandler | None) -> None:
    """Melepaskan dan menutup file handler logging setelah eksekusi selesai."""
    if handler is None:
        return
    logging.getLogger().removeHandler(handler)
    handler.close()


def _copy_snapshot_manifest(snapshot_path: Path | None, run_root: Path) -> str:
    """Menyalin manifest snapshot yang dipakai ke folder run_id (PRD 14.1)."""
    if snapshot_path is None:
        return ""
    manifest_file = (
        snapshot_path / "bmkg_snapshot.json"
        if snapshot_path.is_dir()
        else snapshot_path
    )
    if manifest_file.exists() and manifest_file.is_file():
        dst = run_root / "bmkg_snapshot.json"
        shutil.copy2(manifest_file, dst)
        return str(manifest_file)
    return str(snapshot_path)


def _format_run_report_md(meta: dict[str, Any]) -> str:
    """Menyusun isi run_report.md lengkap dengan parameter, hasil, dan pernyataan ilmiah."""
    lines = [
        f"# Laporan Eksekusi KELANA — `{meta['run_id']}`",
        "",
        f"- **Jenis analisis:** `{meta['jenis']}`",
        f"- **Waktu eksekusi:** `{meta['waktu_eksekusi']}`",
        f"- **Waktu skenario:** `{meta['waktu_skenario']}`",
        f"- **Versi Python / NumPy / Pandas:** `{meta['versions']['python']}` / `{meta['versions']['numpy']}` / `{meta['versions']['pandas']}`",
        f"- **Snapshot sumber:** `{meta.get('snapshot_manifest', '-')}`",
        f"- **Dataset sintetis:** `{meta.get('is_synthetic', False)}`",
        "",
    ]
    if meta.get("is_synthetic"):
        lines.extend(
            [
                "> **PERINGATAN:** Eksekusi ini memakai *fixture* uji bertanda `SYNTHETIC`, bukan data prakiraan BMKG nyata.",
                "",
            ]
        )

    lines.extend(["## Parameter", ""])
    for k, v in meta.get("parameters", {}).items():
        lines.append(f"- `{k}`: `{v}`")

    lines.extend(["", "## Ringkasan Hasil", ""])
    for k, v in meta.get("summary", {}).items():
        lines.append(f"- **{k}:** `{v}`")

    if meta.get("warnings"):
        lines.extend(["", "## Peringatan", ""])
        for w in meta["warnings"]:
            lines.append(f"- {w}")

    lines.extend(["", "## Berkas Keluaran", ""])
    for label, fpath in meta.get("files", {}).items():
        if fpath:
            lines.append(f"- **{label}:** `{fpath}`")

    lines.extend(
        [
            "",
            "## Atribusi & Pernyataan Ilmiah (PRD Bagian 2.4)",
            "",
            f"- **Atribusi wajib:** {config.BMKG_ATTRIBUTION}",
        ]
    )
    for stmt in config.SCIENTIFIC_STATEMENTS:
        lines.append(f"- {stmt}")

    lines.append("")
    return "\n".join(lines)


def record_run(
    run_id: str,
    jenis: str,
    waktu_skenario: str,
    parameters: dict[str, Any],
    summary: dict[str, Any],
    summary_text: str,
    files: dict[str, str],
    snapshot_path: Path | None = None,
    warnings: list[str] | None = None,
    out_dir: Path = config.RESULTS_DIR,
    is_synthetic: bool = False,
) -> dict[str, Any]:
    """Menyimpan run_meta.json, run_report.md, salinan manifest, dan baris history.csv."""
    dirs = prepare_run_dirs(run_id, out_dir=out_dir)
    now_iso = datetime.now(timezone.utc).astimezone().isoformat()
    copied_manifest_src = _copy_snapshot_manifest(snapshot_path, dirs["root"])

    meta = {
        "run_id": run_id,
        "jenis": jenis,
        "waktu_eksekusi": now_iso,
        "waktu_skenario": waktu_skenario,
        "is_synthetic": bool(is_synthetic),
        "snapshot_manifest": copied_manifest_src,
        "attribution": config.BMKG_ATTRIBUTION,
        "scientific_statements": config.SCIENTIFIC_STATEMENTS,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "parameters": parameters,
        "summary": summary,
        "warnings": warnings or [],
        "files": {k: str(v) for k, v in files.items() if v},
        "run_dir": str(dirs["root"]),
    }

    meta_path = dirs["reports"] / "run_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    report_path = dirs["reports"] / "run_report.md"
    report_path.write_text(_format_run_report_md(meta), encoding="utf-8")

    param_compact = "; ".join(f"{k}={v}" for k, v in parameters.items())
    row = {
        "run_id": run_id,
        "jenis": jenis,
        "waktu_eksekusi": now_iso,
        "waktu_skenario": waktu_skenario,
        "parameter": param_compact,
        "snapshot": copied_manifest_src or "-",
        "ringkasan": summary_text,
        "lokasi_berkas": str(dirs["root"]),
    }

    history_csv = out_dir / "history.csv"
    history_csv.parent.mkdir(parents=True, exist_ok=True)
    if history_csv.exists():
        df_hist = pd.read_csv(history_csv, dtype=str).fillna("")
        df_hist = pd.concat([df_hist, pd.DataFrame([row])], ignore_index=True)
    else:
        df_hist = pd.DataFrame([row], columns=HISTORY_COLUMNS)
    df_hist.to_csv(history_csv, index=False)

    return {
        "run_id": run_id,
        "run_dir": dirs["root"],
        "meta_path": meta_path,
        "report_path": report_path,
        "history_csv": history_csv,
        "meta": meta,
    }


def list_history(out_dir: Path = config.RESULTS_DIR) -> pd.DataFrame:
    """Membaca riwayat analisis dari history.csv (terbaru lebih dulu)."""
    history_csv = out_dir / "history.csv"
    if not history_csv.exists():
        return pd.DataFrame(columns=HISTORY_COLUMNS)
    df = pd.read_csv(history_csv, dtype=str).fillna("")
    if df.empty:
        return pd.DataFrame(columns=HISTORY_COLUMNS)
    return df.iloc[::-1].reset_index(drop=True)


def get_run_detail(
    run_id: str,
    out_dir: Path = config.RESULTS_DIR,
) -> dict[str, Any]:
    """Memuat detail run_meta.json dan daftar berkas hasil untuk satu run_id."""
    run_dir = out_dir / "runs" / run_id
    meta_path = run_dir / "reports" / "run_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Metadata untuk run_id '{run_id}' tidak ditemukan di {meta_path}.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    existing_files = sorted(
        str(p) for p in run_dir.rglob("*") if p.is_file()
    )
    return {
        "run_id": run_id,
        "run_dir": run_dir,
        "meta": meta,
        "existing_files": existing_files,
    }


def list_saved_location_results(out_dir: Path = config.RESULTS_DIR) -> list[Path]:
    """Mengembalikan daftar berkas CSV hasil Location Search tersimpan (FR-HIS-04)."""
    loc_dir = out_dir / "locations"
    if not loc_dir.exists():
        return []
    return sorted(loc_dir.glob("*_result.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
