"""Pembangkit grid seragam 2D, pemetaan indeks, dan konversi tabel hasil."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

NODE_ANCHOR = "ANCHOR"
NODE_BOUNDARY = "BOUNDARY"
NODE_UNKNOWN = "UNKNOWN"
NODE_OUTSIDE = "OUTSIDE"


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
