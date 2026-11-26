"""Visualisasi peta kontur suhu dan grafik perbandingan performa metode numerik."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from shapely.geometry.base import BaseGeometry

import config
from src.grid_generator import Grid2D, NODE_ANCHOR, NODE_OUTSIDE, NODE_UNKNOWN


def _plot_polygon_outline(ax: plt.Axes, geom: BaseGeometry | None, **kwargs: Any) -> None:
    """Menggambar garis batas Polygon atau MultiPolygon pada sumbu Matplotlib."""
    if geom is None or geom.is_empty:
        return
    if geom.geom_type == "Polygon":
        xs, ys = geom.exterior.xy
        ax.plot(xs, ys, **kwargs)
    elif geom.geom_type == "MultiPolygon":
        for poly in geom.geoms:
            xs, ys = poly.exterior.xy
            ax.plot(xs, ys, **kwargs)
            kwargs.pop("label", None)


def plot_kebumen_contour(
    grid: Grid2D,
    out_path: Path,
    scenario_time: str,
    regency_geom_utm: BaseGeometry | None = None,
    is_synthetic: bool = False,
    title: str | None = None,
    show_markers: bool = True,
) -> Path:
    """Membuat peta kontur suhu 300 dpi dengan masking OUTSIDE, marker anchor vs estimasi, dan atribusi BMKG."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    masked_T = np.ma.masked_where(
        (grid.status == NODE_OUTSIDE) | ~np.isfinite(grid.values),
        grid.values,
    )
    if masked_T.count() == 0:
        raise ValueError("Tidak ada simpul suhu valid untuk digambar pada peta kontur.")

    fig, ax = plt.subplots(figsize=(10, 7.5))

    # Tangani kasus datar (seluruh nilai konstan) agar contourf tidak gagal
    vmin = float(np.ma.min(masked_T))
    vmax = float(np.ma.max(masked_T))
    if abs(vmax - vmin) < 1e-9:
        levels = np.linspace(vmin - 0.5, vmax + 0.5, config.CONTOUR_LEVELS)
    else:
        levels = np.linspace(vmin, vmax, config.CONTOUR_LEVELS)

    cf = ax.contourf(
        grid.X,
        grid.Y,
        masked_T,
        levels=levels,
        cmap=config.CONTOUR_CMAP,
        extend="both",
    )
    cbar = fig.colorbar(cf, ax=ax, pad=0.02)
    cbar.set_label("Temperature (°C)", fontsize=10)

    if regency_geom_utm is not None:
        _plot_polygon_outline(
            ax,
            regency_geom_utm,
            color="#1f2937",
            linewidth=1.6,
            label="Batas Wilayah Studi",
        )

    if show_markers:
        unk_mask = (grid.status == NODE_UNKNOWN) & np.isfinite(grid.values)
        anc_mask = (grid.status == NODE_ANCHOR) & np.isfinite(grid.values)
        if np.any(unk_mask):
            ax.scatter(
                grid.X[unk_mask],
                grid.Y[unk_mask],
                s=10,
                c="#111827",
                alpha=0.30,
                marker="o",
                label="Titik Estimasi (Laplace)",
                zorder=3,
            )
        if np.any(anc_mask):
            ax.scatter(
                grid.X[anc_mask],
                grid.Y[anc_mask],
                s=55,
                c="#facc15",
                edgecolors="#111827",
                linewidths=0.9,
                marker="^",
                label="Anchor BMKG" if not is_synthetic else "Anchor (SYNTHETIC)",
                zorder=4,
            )

    main_title = title or (
        "Peta Estimasi Suhu Udara Kabupaten Kebumen (Model Laplace 2D)"
        if not is_synthetic
        else "Peta Estimasi Suhu Udara Wilayah Uji (SYNTHETIC FIXTURE)"
    )
    ax.set_title(f"{main_title}\nWaktu Skenario: {scenario_time} WIB", fontsize=12, pad=10)
    ax.set_xlabel("Easting (m) — UTM Zona 49S (EPSG:32749)", fontsize=10)
    ax.set_ylabel("Northing (m) — UTM Zona 49S (EPSG:32749)", fontsize=10)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.5)
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.9)

    footer_note = config.BMKG_ATTRIBUTION
    if is_synthetic:
        footer_note = f"{config.BMKG_ATTRIBUTION} | PERINGATAN: DATA UJI SYNTHETIC"
    fig.text(
        0.5,
        0.01,
        f"{footer_note} | Metode utama: Eliminasi Gauss | h = {grid.h:.0f} m",
        ha="center",
        fontsize=8.5,
        color="#374151",
    )

    fig.savefig(out_path, dpi=config.CONTOUR_DPI, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_performance_comparison(
    comparison_df: Any,
    out_path: Path,
    config_filter: str = "canonical",
) -> Path:
    """Membuat grafik performance_plots.png: waktu vs n, iterasi vs n, dan galat vs n."""
    import pandas as pd

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = comparison_df.copy()
    if not df.empty and "config" in df.columns:
        subset = df[(df["config"] == config_filter) & (~df["scenario"].astype(str).str.startswith("robustness_"))]
        if subset.empty:
            subset = df[~df["scenario"].astype(str).str.startswith("robustness_")]
    else:
        subset = df

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    method_styles = {
        "gauss": ("Gauss Elimination", "o", "-"),
        "lu": ("LU Doolittle", "s", "--"),
        "gauss_seidel": ("Gauss-Seidel", "^", "-."),
    }

    # Panel 1: Waktu median vs unknowns (n)
    ax1 = axes[0]
    for method, (label, marker, ls) in method_styles.items():
        m_df = subset[subset["method"] == method].sort_values("unknowns")
        if m_df.empty:
            continue
        ax1.plot(
            m_df["unknowns"],
            m_df["time_median_s"] * 1000.0,
            marker=marker,
            linestyle=ls,
            label=label,
        )
    ax1.set_title("Waktu Komputasi Median vs n")
    ax1.set_xlabel("Jumlah Unknown (n)")
    ax1.set_ylabel("Waktu Solve (ms)")
    ax1.set_yscale("log")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(fontsize=8)

    # Panel 2: Iterasi Gauss-Seidel vs unknowns (n)
    ax2 = axes[1]
    gs_df = subset[subset["method"] == "gauss_seidel"].sort_values("unknowns")
    if not gs_df.empty and gs_df["iterations"].notna().any():
        ax2.plot(
            gs_df["unknowns"],
            gs_df["iterations"],
            marker="^",
            color="#d97706",
            label="Gauss-Seidel",
        )
        ax2.legend(fontsize=8)
    ax2.set_title("Jumlah Iterasi Gauss-Seidel vs n")
    ax2.set_xlabel("Jumlah Unknown (n)")
    ax2.set_ylabel("Iterasi hingga Konvergen")
    ax2.grid(True, linestyle=":", alpha=0.6)

    # Panel 3: Galat absolut Ea terhadap np.linalg.solve vs unknowns (n)
    ax3 = axes[2]
    for method, (label, marker, ls) in method_styles.items():
        m_df = subset[subset["method"] == method].sort_values("unknowns")
        if m_df.empty:
            continue
        ea_vals = np.maximum(m_df["Ea"].to_numpy(dtype=float), 1e-16)
        ax3.plot(
            m_df["unknowns"],
            ea_vals,
            marker=marker,
            linestyle=ls,
            label=label,
        )
    ax3.set_title("Galat Maksimum Ea vs n")
    ax3.set_xlabel("Jumlah Unknown (n)")
    ax3.set_ylabel("||x - x_ref||_inf")
    ax3.set_yscale("log")
    ax3.grid(True, linestyle=":", alpha=0.6)
    ax3.legend(fontsize=8)

    fig.suptitle(
        f"KELANA — Perbandingan Performa Solver ({config_filter})",
        fontsize=12,
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=config.CONTOUR_DPI, bbox_inches="tight")
    plt.close(fig)
    return out_path
