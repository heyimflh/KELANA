"""Pemetaan titik BMKG menjadi anchor Dirichlet pada grid model regional."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

import config
from src.grid_generator import Grid2D, NODE_ANCHOR, NODE_OUTSIDE, NODE_UNKNOWN


def assign_regional_anchors(
    grid: Grid2D,
    scenario_df: pd.DataFrame,
    max_distance_factor: float = config.SNAP_MAX_DISTANCE_FACTOR,
) -> tuple[Grid2D, dict[tuple[int, int], float], dict[str, Any]]:
    """Menyematkan titik BMKG ke simpul domain V terdekat sebagai anchor Dirichlet.

    Aturan (PRD 7.4, FR-BC-01):
    - Setiap desa di-snap ke simpul V terdekat (status != OUTSIDE).
    - Desa dengan jarak snap > max_distance_factor * h (default 2h) dibuang & dilaporkan.
    - Beberapa desa yang jatuh pada simpul sama dirata-ratakan aritmetika suhunya.
    """
    if scenario_df.empty:
        raise ValueError("Data skenario kosong; tidak ada kandidat anchor.")

    out = grid.copy()
    domain_indices = np.argwhere(out.status != NODE_OUTSIDE)
    if domain_indices.size == 0:
        raise ValueError("Domain V tidak memiliki simpul valid di dalam poligon.")

    domain_x = out.X[domain_indices[:, 0], domain_indices[:, 1]]
    domain_y = out.Y[domain_indices[:, 0], domain_indices[:, 1]]
    max_snap_m = float(max_distance_factor) * out.h

    snapped_groups: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    accepted_dists: list[float] = []
    dropped_points: list[dict[str, Any]] = []

    for row in scenario_df.to_dict(orient="records"):
        px = float(row["easting_m"])
        py = float(row["northing_m"])
        temp = float(row["temperature_c"])

        dists = np.hypot(domain_x - px, domain_y - py)
        min_pos = int(np.argmin(dists))
        min_dist = float(dists[min_pos])

        if min_dist > max_snap_m:
            dropped_points.append(
                {
                    "adm4": str(row.get("adm4", "")),
                    "desa": str(row.get("desa", "")),
                    "kecamatan": str(row.get("kecamatan", "")),
                    "distance_m": min_dist,
                    "max_allowed_m": max_snap_m,
                    "reason": f"Jarak snap {min_dist:.1f} m > 2h ({max_snap_m:.1f} m)",
                }
            )
            continue

        gi = int(domain_indices[min_pos, 0])
        gj = int(domain_indices[min_pos, 1])
        accepted_dists.append(min_dist)
        snapped_groups[(gi, gj)].append(
            {
                "adm4": str(row.get("adm4", "")),
                "desa": str(row.get("desa", "")),
                "kecamatan": str(row.get("kecamatan", "")),
                "temperature_c": temp,
                "distance_m": min_dist,
            }
        )

    if not snapped_groups:
        raise ValueError(
            "Tidak ada titik BMKG yang berhasil di-snap dalam radius 2h. "
            "Periksa kecocokan proyeksi atau poligon batas."
        )

    anchors: dict[tuple[int, int], float] = {}
    overlap_nodes_count = 0
    anchor_details: list[dict[str, Any]] = []

    for coord, entries in sorted(snapped_groups.items()):
        i, j = coord
        mean_temp = float(np.mean([e["temperature_c"] for e in entries]))
        if len(entries) > 1:
            overlap_nodes_count += 1
        out.status[i, j] = NODE_ANCHOR
        out.values[i, j] = mean_temp
        out.source[i, j] = "bmkg_anchor"
        anchors[coord] = mean_temp
        anchor_details.append(
            {
                "grid_i": i,
                "grid_j": j,
                "easting_m": float(out.X[i, j]),
                "northing_m": float(out.Y[i, j]),
                "temperature_c": mean_temp,
                "village_count": len(entries),
                "villages": [e["desa"] for e in entries],
            }
        )

    domain_count = int(len(domain_indices))
    anchor_count = len(anchors)
    unknown_count = int(np.sum(out.status == NODE_UNKNOWN))
    dist_arr = np.array(accepted_dists, dtype=float)

    stats: dict[str, Any] = {
        "input_points": int(len(scenario_df)),
        "accepted_points": int(len(accepted_dists)),
        "dropped_count": len(dropped_points),
        "dropped_points": dropped_points,
        "overlap_nodes_count": overlap_nodes_count,
        "domain_nodes_count": domain_count,
        "anchor_count": anchor_count,
        "unknown_count": unknown_count,
        "anchor_unknown_ratio": float(anchor_count / max(unknown_count, 1)),
        "max_snap_allowed_m": max_snap_m,
        "snap_distance_min_m": float(np.min(dist_arr)),
        "snap_distance_mean_m": float(np.mean(dist_arr)),
        "snap_distance_median_m": float(np.median(dist_arr)),
        "snap_distance_max_m": float(np.max(dist_arr)),
        "anchor_details": anchor_details,
    }
    return out, anchors, stats
