"""Pembangkit grid seragam 2D (kanonik & regional), masking poligon, dan pemetaan indeks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry.base import BaseGeometry

import config
from src.coordinate_converter import to_geo

NODE_ANCHOR = "ANCHOR"
NODE_BOUNDARY = "BOUNDARY"
NODE_UNKNOWN = "UNKNOWN"
NODE_OUTSIDE = "OUTSIDE"

_DISTRICT_COL_CANDIDATES = (
    "kecamatan",
    "KECAMATAN",
    "WADMKC",
    "NAMOBJ",
    "district",
    "NAME_3",
    "name",
)


@dataclass
class Grid2D:
    """Representasi grid persegi seragam 2D untuk model kanonik maupun regional."""

    n_rows: int
    n_cols: int
    h: float
    x_coords: np.ndarray
    y_coords: np.ndarray
    X: np.ndarray
    Y: np.ndarray
    status: np.ndarray
    values: np.ndarray
    source: np.ndarray
    lat: np.ndarray | None = None
    lon: np.ndarray | None = None
    is_utm: bool = False

    def copy(self) -> "Grid2D":
        """Mengembalikan salinan mendalam objek Grid2D."""
        return Grid2D(
            n_rows=self.n_rows,
            n_cols=self.n_cols,
            h=self.h,
            x_coords=self.x_coords.copy(),
            y_coords=self.y_coords.copy(),
            X=self.X.copy(),
            Y=self.Y.copy(),
            status=self.status.copy(),
            values=self.values.copy(),
            source=self.source.copy(),
            lat=None if self.lat is None else self.lat.copy(),
            lon=None if self.lon is None else self.lon.copy(),
            is_utm=self.is_utm,
        )

    def to_dataframe(self) -> pd.DataFrame:
        """Mengonversi seluruh simpul grid menjadi DataFrame sesuai skema PRD 14.2."""
        rows: list[dict[str, object]] = []
        for i in range(self.n_rows):
            for j in range(self.n_cols):
                val = float(self.values[i, j]) if np.isfinite(self.values[i, j]) else np.nan
                lat_val = float(self.lat[i, j]) if self.lat is not None else np.nan
                lon_val = float(self.lon[i, j]) if self.lon is not None else np.nan
                rows.append(
                    {
                        "grid_i": int(i),
                        "grid_j": int(j),
                        "easting_m": float(self.X[i, j]),
                        "northing_m": float(self.Y[i, j]),
                        "latitude": lat_val,
                        "longitude": lon_val,
                        "temperature_c": val,
                        "status": str(self.status[i, j]),
                        "source": str(self.source[i, j]),
                    }
                )
        return pd.DataFrame(rows)


def load_kebumen_polygons(
    geojson_path: Path = config.KECAMATAN_GEOJSON,
) -> tuple[gpd.GeoDataFrame, BaseGeometry, bool]:
    """Memuat GeoJSON poligon kecamatan, proyeksi ke UTM 49S, dan dissolve batas kabupaten."""
    if not geojson_path.exists():
        raise FileNotFoundError(
            f"Berkas GeoJSON batas kecamatan tidak ditemukan: {geojson_path}. "
            "Sediakan data poligon Kebumen sesuai docs/DATA_TODO.md."
        )

    gdf = gpd.read_file(geojson_path)
    if gdf.empty:
        raise ValueError(f"Berkas GeoJSON {geojson_path} tidak memiliki fitur poligon.")

    if gdf.crs is None:
        gdf = gdf.set_crs(config.EPSG_GEO)
    gdf_utm = gdf.to_crs(config.EPSG_UTM)

    district_col = None
    for cand in _DISTRICT_COL_CANDIDATES:
        if cand in gdf_utm.columns:
            district_col = cand
            break

    if district_col is None:
        gdf_utm["kecamatan"] = [f"Kecamatan_{i + 1}" for i in range(len(gdf_utm))]
    elif district_col != "kecamatan":
        gdf_utm["kecamatan"] = gdf_utm[district_col].astype(str).str.strip()
    else:
        gdf_utm["kecamatan"] = gdf_utm["kecamatan"].astype(str).str.strip()

    is_synthetic = bool(
        ("is_synthetic" in gdf_utm.columns and bool(gdf_utm["is_synthetic"].any()))
        or ("synthetic" in geojson_path.name.lower())
    )

    dissolved = gdf_utm.dissolve()
    regency_geom = dissolved.geometry.iloc[0]
    return gdf_utm, regency_geom, is_synthetic


def build_canonical_grid(N: int, domain_length: float = 1.0) -> Grid2D:
    """Membuat grid persegi N x N untuk model kanonik dengan tepi BOUNDARY dan interior UNKNOWN."""
    if not isinstance(N, (int, np.integer)) or isinstance(N, bool) or N < 3:
        raise ValueError(f"Ukuran grid kanonik N harus bilangan bulat >= 3, diterima {N!r}.")
    if domain_length <= 0 or not np.isfinite(domain_length):
        raise ValueError("Panjang domain harus positif dan berhingga.")

    n_int = int(N)
    h = float(domain_length) / float(n_int - 1)
    x_coords = np.linspace(0.0, float(domain_length), n_int)
    y_coords = np.linspace(0.0, float(domain_length), n_int)
    X, Y = np.meshgrid(x_coords, y_coords)

    status = np.full((n_int, n_int), NODE_UNKNOWN, dtype=object)
    status[0, :] = NODE_BOUNDARY
    status[-1, :] = NODE_BOUNDARY
    status[:, 0] = NODE_BOUNDARY
    status[:, -1] = NODE_BOUNDARY

    values = np.full((n_int, n_int), np.nan, dtype=float)
    source = np.full((n_int, n_int), "unassigned", dtype=object)

    return Grid2D(
        n_rows=n_int,
        n_cols=n_int,
        h=h,
        x_coords=x_coords,
        y_coords=y_coords,
        X=X,
        Y=Y,
        status=status,
        values=values,
        source=source,
        is_utm=False,
    )


def build_regional_grid(
    regency_geom_utm: BaseGeometry,
    cell_size_m: float = config.REGIONAL_CELL_SIZE_M,
) -> Grid2D:
    """Membangun grid persegi seragam (UTM 49S) dengan masking poligon Kebumen."""
    if cell_size_m <= 0 or not np.isfinite(cell_size_m):
        raise ValueError(f"Ukuran sel grid h harus > 0 meter, diterima {cell_size_m!r}.")
    if regency_geom_utm.is_empty:
        raise ValueError("Geometri batas kabupaten kosong.")

    h = float(cell_size_m)
    minx, miny, maxx, maxy = regency_geom_utm.bounds
    # Pastikan minimal 3 simpul per sumbu dan simpul mencakup batas poligon
    x_coords = np.arange(minx, maxx + 0.5 * h, h, dtype=float)
    y_coords = np.arange(miny, maxy + 0.5 * h, h, dtype=float)
    if x_coords.size < 2:
        x_coords = np.array([minx, minx + h], dtype=float)
    if y_coords.size < 2:
        y_coords = np.array([miny, miny + h], dtype=float)

    X, Y = np.meshgrid(x_coords, y_coords)
    pts = shapely.points(X, Y)
    inside_mask = shapely.covers(regency_geom_utm, pts)

    if not np.any(inside_mask):
        raise ValueError(
            "Tidak ada simpul grid yang berada di dalam poligon wilayah studi; periksa cell-size atau CRS."
        )

    n_rows, n_cols = X.shape
    status = np.full((n_rows, n_cols), NODE_OUTSIDE, dtype=object)
    status[inside_mask] = NODE_UNKNOWN

    values = np.full((n_rows, n_cols), np.nan, dtype=float)
    source = np.full((n_rows, n_cols), "outside", dtype=object)
    source[inside_mask] = "unassigned"

    lon, lat = to_geo(X, Y)

    return Grid2D(
        n_rows=n_rows,
        n_cols=n_cols,
        h=h,
        x_coords=x_coords,
        y_coords=y_coords,
        X=X,
        Y=Y,
        status=status,
        values=values,
        source=source,
        lat=lat,
        lon=lon,
        is_utm=True,
    )


def build_index_map(
    status: np.ndarray,
    target_status: str = NODE_UNKNOWN,
) -> tuple[dict[tuple[int, int], int], dict[int, tuple[int, int]]]:
    """Membangun pemetaan dua arah row-major untuk simpul dengan status tertentu."""
    n_rows, n_cols = status.shape
    index_map: dict[tuple[int, int], int] = {}
    inverse_map: dict[int, tuple[int, int]] = {}
    k = 0
    for i in range(n_rows):
        for j in range(n_cols):
            if status[i, j] == target_status:
                coord = (i, j)
                index_map[coord] = k
                inverse_map[k] = coord
                k += 1
    return index_map, inverse_map
