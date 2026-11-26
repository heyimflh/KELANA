"""Konversi koordinat WGS84 (EPSG:4326) <-> UTM 49S (EPSG:32749)."""

from __future__ import annotations

from functools import lru_cache
from typing import overload

import numpy as np
from pyproj import Transformer

import config


@lru_cache(maxsize=2)
def _get_transformer(src_crs: str, dst_crs: str) -> Transformer:
    """Membuat dan menyimpan Transformer pyproj dengan always_xy=True."""
    return Transformer.from_crs(src_crs, dst_crs, always_xy=True)


@overload
def to_utm(lon: float, lat: float) -> tuple[float, float]: ...


@overload
def to_utm(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...


def to_utm(
    lon: float | np.ndarray,
    lat: float | np.ndarray,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Mengonversi koordinat geografis (longitude, latitude) ke UTM 49S (easting, northing meter)."""
    transformer = _get_transformer(config.EPSG_GEO, config.EPSG_UTM)
    easting, northing = transformer.transform(lon, lat)
    if np.isscalar(lon) and np.isscalar(lat):
        return float(easting), float(northing)
    return np.asarray(easting, dtype=float), np.asarray(northing, dtype=float)


@overload
def to_geo(easting: float, northing: float) -> tuple[float, float]: ...


@overload
def to_geo(easting: np.ndarray, northing: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...


def to_geo(
    easting: float | np.ndarray,
    northing: float | np.ndarray,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Mengonversi koordinat UTM 49S (easting, northing meter) kembali ke WGS84 (lon, lat)."""
    transformer = _get_transformer(config.EPSG_UTM, config.EPSG_GEO)
    lon, lat = transformer.transform(easting, northing)
    if np.isscalar(easting) and np.isscalar(northing):
        return float(lon), float(lat)
    return np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)
