"""Elevation from the Copernicus GLO-30 DEM (free, global, ~30 m).

Tiles are 1x1 degree Cloud Optimized GeoTIFFs on AWS open data:
https://registry.opendata.aws/copernicus-dem/
They are downloaded once and cached (see MEMORYLANE_CACHE).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
import requests
from pyproj import Transformer
from scipy.ndimage import map_coordinates

BASE_URL = "https://copernicus-dem-30m.s3.amazonaws.com"
CACHE = Path(os.environ.get("MEMORYLANE_CACHE", Path.home() / ".cache" / "memorylane")) / "dem"


def tile_name(lat_floor: int, lon_floor: int) -> str:
    ns = "N" if lat_floor >= 0 else "S"
    ew = "E" if lon_floor >= 0 else "W"
    return (f"Copernicus_DSM_COG_10_{ns}{abs(lat_floor):02d}_00_"
            f"{ew}{abs(lon_floor):03d}_00_DEM")


def fetch_tile(lat_floor: int, lon_floor: int) -> Path | None:
    """Download a tile into the cache. None means no tile (open sea)."""
    name = tile_name(lat_floor, lon_floor)
    path = CACHE / f"{name}.tif"
    missing = CACHE / f"{name}.missing"
    if path.exists():
        return path
    if missing.exists():
        return None
    CACHE.mkdir(parents=True, exist_ok=True)
    url = f"{BASE_URL}/{name}/{name}.tif"
    with requests.get(url, stream=True, timeout=60) as r:
        if r.status_code in (403, 404):
            missing.touch()
            return None
        r.raise_for_status()
        tmp = path.with_suffix(".part")
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
        tmp.rename(path)
    return path


def sample(lat: np.ndarray, lon: np.ndarray, order: int = 3) -> np.ndarray:
    """Elevation (m) at arbitrary lat/lon arrays. Sea / no data gives 0."""
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    out = np.zeros(lat.shape, dtype=np.float32)
    lat_f = np.floor(lat).astype(int)
    lon_f = np.floor(lon).astype(int)
    for la, lo in sorted(set(zip(lat_f.ravel().tolist(), lon_f.ravel().tolist()))):
        sel = (lat_f == la) & (lon_f == lo)
        path = fetch_tile(la, lo)
        if path is None:
            continue
        with rasterio.open(path) as ds:
            inv = ~ds.transform
            cols, rows = inv * (lon[sel], lat[sel])
            # Read only the window we need, with a border for the spline.
            r0 = max(int(np.floor(rows.min())) - 4, 0)
            r1 = min(int(np.ceil(rows.max())) + 5, ds.height)
            c0 = max(int(np.floor(cols.min())) - 4, 0)
            c1 = min(int(np.ceil(cols.max())) + 5, ds.width)
            win = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)
            data = ds.read(1, window=win).astype(np.float32)
            nod = ds.nodata
        if nod is not None:
            data[data == nod] = 0
        # Pixel centres are at +0.5.
        vals = map_coordinates(data, [rows - r0 - 0.5, cols - c0 - 0.5],
                               order=order, mode="nearest")
        out[sel] = vals
    return out


@dataclass
class LocalFrame:
    """A flat metric frame (transverse Mercator) centred on the route."""

    lat0: float
    lon0: float

    def __post_init__(self) -> None:
        proj = (f"+proj=tmerc +lat_0={self.lat0} +lon_0={self.lon0} "
                "+k=1 +x_0=0 +y_0=0 +ellps=WGS84 +units=m")
        self._fwd = Transformer.from_crs("EPSG:4326", proj, always_xy=True)
        self._inv = Transformer.from_crs(proj, "EPSG:4326", always_xy=True)

    def to_xy(self, lat, lon):
        return self._fwd.transform(lon, lat)

    def to_latlon(self, x, y):
        lon, lat = self._inv.transform(x, y)
        return lat, lon


@dataclass
class Terrain:
    frame: LocalFrame
    x: np.ndarray  # 1-D, metres, west to east
    y: np.ndarray  # 1-D, metres, south to north
    z: np.ndarray  # 2-D [len(y), len(x)], metres

    @property
    def width_m(self) -> float:
        return float(self.x[-1] - self.x[0])

    @property
    def height_m(self) -> float:
        return float(self.y[-1] - self.y[0])

    def height_at(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        dx = self.x[1] - self.x[0]
        dy = self.y[1] - self.y[0]
        return map_coordinates(self.z, [(np.asarray(y) - self.y[0]) / dy,
                                        (np.asarray(x) - self.x[0]) / dx],
                               order=1, mode="nearest")


def terrain_around(lat: np.ndarray, lon: np.ndarray, *, margin: float = 0.18,
                   min_margin_m: float = 800.0, max_aspect: float = 1.5,
                   max_cells: int = 1400) -> Terrain:
    """Build an elevation grid covering the route with some breathing room."""
    lat0 = float((lat.min() + lat.max()) / 2)
    lon0 = float((lon.min() + lon.max()) / 2)
    frame = LocalFrame(lat0, lon0)
    x, y = frame.to_xy(lat, lon)
    x0, x1, y0, y1 = float(np.min(x)), float(np.max(x)), float(np.min(y)), float(np.max(y))
    w, h = x1 - x0, y1 - y0
    span = max(w, h, 1.0)
    pad = max(margin * span, min_margin_m)
    w, h = w + 2 * pad, h + 2 * pad
    # Keep the block from becoming a thin strip.
    if w / h > max_aspect:
        h = w / max_aspect
    elif h / w > max_aspect:
        w = h / max_aspect
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2

    # Finer than the 30 m source so the cubic spline gives smooth slopes,
    # capped so the Blender mesh stays manageable.
    step = max(max(w, h) / max_cells, 5.0)
    nx = int(round(w / step)) + 1
    ny = int(round(h / step)) + 1
    gx = cx - w / 2 + np.arange(nx) * step
    gy = cy - h / 2 + np.arange(ny) * step
    XX, YY = np.meshgrid(gx, gy)
    glat, glon = frame.to_latlon(XX, YY)
    z = sample(glat, glon)
    return Terrain(frame, gx, gy, z)


def tiles_for(lat: np.ndarray, lon: np.ndarray) -> list[str]:
    las = range(math.floor(lat.min()), math.floor(lat.max()) + 1)
    los = range(math.floor(lon.min()), math.floor(lon.max()) + 1)
    return [tile_name(a, b) for a in las for b in los]
