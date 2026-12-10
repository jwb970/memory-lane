"""Rivers, lakes and roads from OpenStreetMap (via the Overpass API).

Map data © OpenStreetMap contributors, ODbL. The print must carry that credit.

Also classifies each point of the route as swim / road / off-road, so a
triathlon (or any mixed route) can show each part in its own colour.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageDraw

from .dem import LocalFrame, Terrain

ENDPOINTS = [e for e in os.environ.get("MEMORYLANE_OVERPASS", "").split(",") if e] or [
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass-api.de/api/interpreter",
]
CACHE = Path(os.environ.get("MEMORYLANE_CACHE", Path.home() / ".cache" / "memorylane")) / "osm"

# Road classes, biggest first. Width is drawn width in metres on the texture.
ROADS = {
    "motorway": 22, "trunk": 18, "primary": 15, "secondary": 12, "tertiary": 10,
    "unclassified": 8, "residential": 7, "service": 5, "living_street": 6,
    "motorway_link": 10, "trunk_link": 10, "primary_link": 9, "secondary_link": 8, "tertiary_link": 7,
}
TRAILS = {"track": 4, "path": 3, "footway": 3, "bridleway": 3, "cycleway": 4, "steps": 3}
RIVERS = {"river": 18, "canal": 12, "stream": 4}

SWIM, ROAD, OFFROAD = 0, 1, 2


@dataclass
class Features:
    rivers: list[tuple[np.ndarray, float]] = field(default_factory=list)   # (xy polyline, width m)
    lakes: list[np.ndarray] = field(default_factory=list)                  # closed xy rings
    roads: list[tuple[np.ndarray, float]] = field(default_factory=list)
    trails: list[tuple[np.ndarray, float]] = field(default_factory=list)


def query(south: float, west: float, north: float, east: float) -> dict:
    bbox = f"{south:.5f},{west:.5f},{north:.5f},{east:.5f}"
    hw = "|".join(list(ROADS) + list(TRAILS))
    q = f"""[out:json][timeout:120];
(
  way["waterway"~"^(river|canal|stream)$"]({bbox});
  way["natural"="water"]({bbox});
  relation["natural"="water"]({bbox});
  way["landuse"="reservoir"]({bbox});
  way["highway"~"^({hw})$"]({bbox});
);
out geom qt;"""
    key = hashlib.sha1(q.encode()).hexdigest()[:16]
    path = CACHE / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    last = None
    for url in ENDPOINTS:
        # Public Overpass servers often drop connections from cloud machines; keep trying.
        for attempt in range(int(os.environ.get("MEMORYLANE_OVERPASS_TRIES", "10"))):
            try:
                r = requests.post(url, data={"data": q}, timeout=180)
                body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
                if r.status_code == 200 and "elements" in body:
                    CACHE.mkdir(parents=True, exist_ok=True)
                    path.write_text(r.text)
                    return body
                last = f"{url}: HTTP {r.status_code} {str(body.get('error', ''))[:120]}"
                if "banned" in last:
                    break  # this server refuses us for good; try the next one
            except requests.RequestException as e:  # connection reset, timeout
                last = f"{url}: {e.__class__.__name__}"
            time.sleep(min(4 + 3 * attempt, 20))
    raise RuntimeError(f"OpenStreetMap download failed ({last})")


def features_for(terrain: Terrain) -> Features:
    f = terrain.frame
    lat_a, lon_a = f.to_latlon(terrain.x[[0, -1, 0, -1]], terrain.y[[0, 0, -1, -1]])
    data = query(min(lat_a), min(lon_a), max(lat_a), max(lon_a))
    return parse(data, f)


def parse(data: dict, frame: LocalFrame) -> Features:
    out = Features()

    def xy(geom):
        lat = np.array([g["lat"] for g in geom])
        lon = np.array([g["lon"] for g in geom])
        x, y = frame.to_xy(lat, lon)
        return np.stack([x, y], 1)

    for el in data.get("elements", []):
        tags = el.get("tags", {})
        if el["type"] == "way" and "geometry" in el:
            line = xy(el["geometry"])
            if tags.get("waterway") in RIVERS:
                out.rivers.append((line, RIVERS[tags["waterway"]]))
            elif tags.get("natural") == "water" or tags.get("landuse") == "reservoir":
                if len(line) > 3:
                    out.lakes.append(line)
            elif tags.get("highway") in ROADS:
                out.roads.append((line, ROADS[tags["highway"]]))
            elif tags.get("highway") in TRAILS:
                out.trails.append((line, TRAILS[tags["highway"]]))
        elif el["type"] == "relation":
            # Multipolygon lakes: join the outer ways end to end into rings.
            outers = [xy(m["geometry"]) for m in el.get("members", [])
                      if m.get("role") == "outer" and "geometry" in m]
            out.lakes.extend(_rings(outers))
    return out


def _rings(parts: list[np.ndarray], tol: float = 1.0) -> list[np.ndarray]:
    parts = [p for p in parts if len(p) > 1]
    rings = []
    while parts:
        ring = parts.pop(0)
        grown = True
        while grown and np.hypot(*(ring[0] - ring[-1])) > tol:
            grown = False
            for i, p in enumerate(parts):
                if np.hypot(*(ring[-1] - p[0])) <= tol:
                    ring = np.vstack([ring, p[1:]])
                elif np.hypot(*(ring[-1] - p[-1])) <= tol:
                    ring = np.vstack([ring, p[::-1][1:]])
                else:
                    continue
                parts.pop(i)
                grown = True
                break
        rings.append(ring)
    return rings


# ---------------------------------------------------------------------------
# rasterising onto the terrain grid

class Raster:
    """Maps local metres to pixels of an image covering the terrain grid (row 0 = north)."""

    def __init__(self, terrain: Terrain, width_px: int):
        self.x0, self.x1 = terrain.x[0], terrain.x[-1]
        self.y0, self.y1 = terrain.y[0], terrain.y[-1]
        self.w = width_px
        self.h = round(width_px * (self.y1 - self.y0) / (self.x1 - self.x0))
        self.m_per_px = (self.x1 - self.x0) / (self.w - 1)

    def px(self, line: np.ndarray) -> list[tuple[float, float]]:
        u = (line[:, 0] - self.x0) / self.m_per_px
        v = (self.y1 - line[:, 1]) / self.m_per_px
        return list(zip(u.tolist(), v.tolist()))

    def width(self, metres: float, min_px: float = 1.0) -> int:
        return max(int(round(min_px)), int(round(metres / self.m_per_px)))


def masks(feat: Features, ras: Raster, road_buffer_m: float = 12.0, water_buffer_m: float = 20.0):
    """Boolean masks (row 0 = north) for water and roads, slightly buffered for GPS error."""
    water = Image.new("L", (ras.w, ras.h), 0)
    d = ImageDraw.Draw(water)
    for ring in feat.lakes:
        d.polygon(ras.px(ring), fill=255, outline=255, width=ras.width(water_buffer_m))
    for line, w in feat.rivers:
        if w >= RIVERS["canal"]:
            d.line(ras.px(line), fill=255, width=ras.width(w + 2 * water_buffer_m), joint="curve")
    road = Image.new("L", (ras.w, ras.h), 0)
    d = ImageDraw.Draw(road)
    for line, w in feat.roads:
        d.line(ras.px(line), fill=255, width=ras.width(w + 2 * road_buffer_m), joint="curve")
    return np.asarray(water) > 0, np.asarray(road) > 0


def classify_route(route_xy: np.ndarray, dist: np.ndarray, feat: Features, terrain: Terrain,
                   min_run_m: float = 120.0) -> np.ndarray:
    """SWIM / ROAD / OFFROAD per route point, with short blips smoothed away."""
    ras = Raster(terrain, min(6000, int((terrain.x[-1] - terrain.x[0]) / 4)))
    water, road = masks(feat, ras)
    pts = np.array(ras.px(route_xy))
    u = np.clip(pts[:, 0].round().astype(int), 0, ras.w - 1)
    v = np.clip(pts[:, 1].round().astype(int), 0, ras.h - 1)
    cls = np.full(len(route_xy), OFFROAD)
    cls[road[v, u]] = ROAD
    cls[water[v, u]] = SWIM
    return _debounce(cls, dist, min_run_m)


def _debounce(cls: np.ndarray, dist: np.ndarray, min_run_m: float) -> np.ndarray:
    cls = cls.copy()
    for _ in range(3):
        starts = np.r_[0, np.nonzero(np.diff(cls))[0] + 1]
        ends = np.r_[starts[1:], len(cls)]
        changed = False
        for s, e in zip(starts, ends):
            run = dist[e - 1] - dist[s]
            if run < min_run_m and 0 < s and e < len(cls):
                cls[s:e] = cls[s - 1]
                changed = True
        if not changed:
            break
    return cls


def paint(rgb: np.ndarray, feat: Features, terrain: Terrain, style) -> np.ndarray:
    """Draw lakes, rivers, roads and trails onto the terrain texture (row 0 = south)."""
    from .styles import hex_rgb

    h, w, _ = rgb.shape
    ras = Raster(terrain, w)
    if ras.h != h:
        ras.h = h
    layers = []
    water_c = np.array(hex_rgb(style.water))
    road_c = np.array(hex_rgb(style.road))
    for colour, alpha, draw in (
        (road_c, style.trail_alpha, lambda d: [d.line(ras.px(l), fill=255, width=ras.width(w_, 1.0))
                                              for l, w_ in feat.trails]),
        (road_c, style.road_alpha, lambda d: [d.line(ras.px(l), fill=255, width=ras.width(w_, 1.5),
                                                     joint="curve") for l, w_ in feat.roads]),
        (water_c, 1.0, lambda d: ([d.polygon(ras.px(r), fill=255) for r in feat.lakes]
                                  + [d.line(ras.px(l), fill=255, width=ras.width(w_, 1.5), joint="curve")
                                     for l, w_ in feat.rivers])),
    ):
        im = Image.new("L", (w, h), 0)
        draw(ImageDraw.Draw(im))
        a = (np.asarray(im, dtype=np.float32) / 255)[::-1] * alpha  # flip: texture row 0 = south
        layers.append((colour, a))
    for colour, a in layers:
        rgb = rgb * (1 - a[..., None]) + colour * a[..., None]
    return rgb.astype(np.float32)
