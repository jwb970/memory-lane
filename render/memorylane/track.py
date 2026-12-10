"""Read a GPS track (GPX) and work out the numbers that go on the print."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import gpxpy
import numpy as np

EARTH_RADIUS_M = 6_371_008.8


@dataclass
class Track:
    """A cleaned track: one continuous line of points, oldest first."""

    lat: np.ndarray
    lon: np.ndarray
    ele: np.ndarray | None  # metres, from the device; None if the file has none
    time: list[datetime | None]
    name: str | None = None
    # Distance along the track to each point, metres (filled by __post_init__).
    dist: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        seg = haversine(self.lat[:-1], self.lon[:-1], self.lat[1:], self.lon[1:])
        self.dist = np.concatenate([[0.0], np.cumsum(seg)])

    @property
    def length_m(self) -> float:
        return float(self.dist[-1])

    @property
    def start_time(self) -> datetime | None:
        return next((t for t in self.time if t is not None), None)

    def bounds(self) -> tuple[float, float, float, float]:
        """(min_lon, min_lat, max_lon, max_lat)."""
        return (float(self.lon.min()), float(self.lat.min()),
                float(self.lon.max()), float(self.lat.max()))


@dataclass
class Stats:
    distance_km: float
    ascent_m: float
    descent_m: float
    max_ele_m: float
    min_ele_m: float
    moving_time: timedelta | None
    elapsed_time: timedelta | None
    date: datetime | None


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a))


def load_gpx(path: str | Path) -> Track:
    """Load every track segment (or, failing that, routes) as one line."""
    with open(path, encoding="utf-8-sig") as fh:
        gpx = gpxpy.parse(fh)

    tracks = [[p for seg in trk.segments for p in seg.points] for trk in gpx.tracks]
    tracks = [t for t in tracks if t]
    # Device exports often carry an old saved track next to the recorded one.
    # If some tracks have real timestamps, keep only those, in time order.
    timed = [t for t in tracks if _plausible(t[0].time) is not None]
    if timed:
        tracks = sorted(timed, key=lambda t: t[0].time)
    pts = [p for t in tracks for p in t]
    if not pts:
        pts = [p for rte in gpx.routes for p in rte.points]
    if len(pts) < 2:
        raise ValueError(f"{path}: no track or route with at least two points")

    name = gpx.name or next((t.name for t in gpx.tracks if t.name), None)
    lat = np.array([p.latitude for p in pts])
    lon = np.array([p.longitude for p in pts])
    ele_raw = [p.elevation for p in pts]
    ele = None
    if sum(e is not None for e in ele_raw) > 0.8 * len(pts):
        ele = np.array([np.nan if e is None else e for e in ele_raw], dtype=float)
        ele = _fill_nans(ele)
    times = [_plausible(p.time) for p in pts]
    return clean(Track(lat, lon, ele, times, name))


def _plausible(t: datetime | None) -> datetime | None:
    # Some exporters write placeholder times such as 1901; ignore those.
    if t is None or t.year < 1990:
        return None
    return t


def _fill_nans(a: np.ndarray) -> np.ndarray:
    ok = ~np.isnan(a)
    if ok.all():
        return a
    idx = np.arange(len(a))
    return np.interp(idx, idx[ok], a[ok])


def clean(track: Track, min_step_m: float = 2.0, max_jump_m: float = 2_000.0) -> Track:
    """Drop duplicate points and obvious GPS spikes."""
    keep = [0]
    for i in range(1, len(track.lat)):
        j = keep[-1]
        d = float(haversine(track.lat[j], track.lon[j], track.lat[i], track.lon[i]))
        if d < min_step_m:
            continue
        if d > max_jump_m and 0 < i < len(track.lat) - 1:
            continue  # single wild point
        keep.append(i)
    if keep[-1] != len(track.lat) - 1:
        keep.append(len(track.lat) - 1)
    k = np.array(keep)
    return Track(track.lat[k], track.lon[k],
                 None if track.ele is None else track.ele[k],
                 [track.time[i] for i in keep], track.name)


def smooth(values: np.ndarray, dist: np.ndarray, window_m: float) -> np.ndarray:
    """Distance-weighted moving average (handles uneven point spacing)."""
    out = np.empty_like(values)
    lo = 0
    hi = 0
    n = len(values)
    csum = np.concatenate([[0.0], np.cumsum(values)])
    half = window_m / 2
    for i in range(n):
        while dist[lo] < dist[i] - half:
            lo += 1
        while hi < n and dist[hi] <= dist[i] + half:
            hi += 1
        out[i] = (csum[hi] - csum[lo]) / (hi - lo)
    return out


def climb(ele: np.ndarray, threshold_m: float = 4.0) -> tuple[float, float]:
    """Total ascent and descent with hysteresis, so GPS jitter does not count."""
    up = down = 0.0
    ref = ele[0]
    for e in ele[1:]:
        if e - ref >= threshold_m:
            up += e - ref
            ref = e
        elif ref - e >= threshold_m:
            down += ref - e
            ref = e
    return up, down


def moving_time(track: Track, min_speed_ms: float = 0.4, max_gap_s: float = 600) -> timedelta | None:
    if sum(t is not None for t in track.time) < 0.8 * len(track.time):
        return None
    total = 0.0
    for i in range(1, len(track.time)):
        a, b = track.time[i - 1], track.time[i]
        if a is None or b is None:
            continue
        dt = (b - a).total_seconds()
        if dt <= 0 or dt > max_gap_s:
            continue
        if (track.dist[i] - track.dist[i - 1]) / dt >= min_speed_ms:
            total += dt
    return timedelta(seconds=round(total))


def compute_stats(track: Track, ele: np.ndarray) -> Stats:
    """ele: the elevation profile to use (usually DEM-sampled, smoothed)."""
    up, down = climb(ele)
    times = [t for t in track.time if t is not None]
    elapsed = (times[-1] - times[0]) if len(times) >= 2 else None
    return Stats(
        distance_km=track.length_m / 1000,
        ascent_m=up,
        descent_m=down,
        max_ele_m=float(ele.max()),
        min_ele_m=float(ele.min()),
        moving_time=moving_time(track),
        elapsed_time=elapsed,
        date=track.start_time,
    )


def resample(track: Track, step_m: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evenly spaced (lat, lon, dist) along the track, for drawing."""
    n = max(2, int(math.ceil(track.length_m / step_m)) + 1)
    d = np.linspace(0, track.length_m, n)
    return np.interp(d, track.dist, track.lat), np.interp(d, track.dist, track.lon), d
