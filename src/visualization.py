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
