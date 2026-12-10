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
]  # overpass-api.de bans many cloud addresses; add it back via MEMORYLANE_OVERPASS if yours works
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
    # (x, y, name, kind, elevation or None, rank or None); kind: city/town/village/hamlet/peak ...
    places: list[tuple] = field(default_factory=list)


def _overpass(q: str) -> dict:
    key = hashlib.sha1(q.encode()).hexdigest()[:16]
    path = CACHE / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    last = None
    tries = int(os.environ.get("MEMORYLANE_OVERPASS_TRIES", "8"))
    # Public Overpass servers often fail or drop connections; rotate and keep trying.
    for attempt in range(tries):
        url = ENDPOINTS[attempt % len(ENDPOINTS)]
        try:
            r = requests.post(url, data={"data": q}, timeout=150)
            ctype = r.headers.get("content-type", "")
            body = r.json() if ctype.startswith("application/json") else {}
            if r.status_code == 200 and "elements" in body:
                CACHE.mkdir(parents=True, exist_ok=True)
                path.write_text(r.text)
                return body
            last = f"{url}: HTTP {r.status_code} {str(body.get('error', ''))[:100]}"
        except (requests.RequestException, ValueError) as e:
            last = f"{url}: {e.__class__.__name__}"
        print(f"  map download retry {attempt + 1}/{tries} ({last})", flush=True)
        # 429 = rate limited: back right off before asking again.
        time.sleep(40 if " 429" in (last or "") else min(3 + 2 * attempt, 15))
    raise RuntimeError(f"OpenStreetMap download failed ({last})")


def query(south: float, west: float, north: float, east: float, trails: bool = True) -> dict:
    """Three small queries (water, roads, trails) so one failure doesn't sink the rest."""
    bbox = f"{south:.4f},{west:.4f},{north:.4f},{east:.4f}"
    parts = [
        f'''[out:json][timeout:90];(way["waterway"~"^(river|canal|stream)$"]({bbox});
way["natural"="water"]({bbox});relation["natural"="water"]({bbox});
way["landuse"="reservoir"]({bbox}););out geom qt;''',
        f'''[out:json][timeout:90];way["highway"~"^({"|".join(ROADS)})$"]({bbox});out geom qt;''',
    ]
    if trails:
        parts.append(f'''[out:json][timeout:90];way["highway"~"^(track|cycleway|bridleway|path)$"]({bbox});out geom qt;''')
    elements = []
    for q in parts:
        elements += _overpass(q)["elements"]
    return {"elements": elements}


GEOFABRIK = "https://download.geofabrik.de"


def _geofabrik_region(south, west, north, east) -> tuple[str, str]:
    """Smallest Geofabrik extract whose outline contains the box: (id, pbf url)."""
    idx_path = CACHE / "geofabrik-index-v1-nogeom.json"
    shp_path = CACHE / "geofabrik-index-v1.json"
    if not shp_path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        r = requests.get(f"{GEOFABRIK}/index-v1.json", timeout=120)
        r.raise_for_status()
        shp_path.write_bytes(r.content)
    del idx_path
    index = json.loads(shp_path.read_text())
    corners = [(west, south), (east, south), (west, north), (east, north)]
    best = None
    for feat in index["features"]:
        props, geom = feat["properties"], feat.get("geometry")
        url = props.get("urls", {}).get("pbf")
        if not geom or not url:
            continue
        polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        if all(any(_in_ring(c, poly[0]) for poly in polys) for c in corners):
            area = sum(_ring_area(poly[0]) for poly in polys)
            if best is None or area < best[0]:
                best = (area, props["id"], url)
    if best is None:
        raise RuntimeError("no Geofabrik region covers this route")
    return best[1], best[2]


def _in_ring(pt, ring) -> bool:
    x, y = pt
    inside = False
    for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-15) + x1:
            inside = not inside
    return inside


def _ring_area(ring) -> float:
    a = np.array(ring)
    return float(abs(np.dot(a[:, 0], np.roll(a[:, 1], 1)) - np.dot(a[:, 1], np.roll(a[:, 0], 1))) / 2)


def query_geofabrik(south, west, north, east, trails: bool = True) -> dict:
    """Same output shape as Overpass, read from a cached regional .osm.pbf file."""
    import osmium

    bbox = (round(south, 4), round(west, 4), round(north, 4), round(east, 4))
    key = hashlib.sha1(repr(("gf", bbox, trails)).encode()).hexdigest()[:16]
    out_path = CACHE / f"{key}.json"
    if out_path.exists():
        return json.loads(out_path.read_text())
    region, url = _geofabrik_region(south, west, north, east)
    pbf = CACHE / f"{region.replace('/', '_')}-latest.osm.pbf"
    if not pbf.exists():
        print(f"  downloading OpenStreetMap region {region} (one-off) ...", flush=True)
        with requests.get(url, stream=True, timeout=300) as r:
            r.raise_for_status()
            tmp = pbf.with_suffix(".part")
            with open(tmp, "wb") as fh:
                for chunk in r.iter_content(1 << 22):
                    fh.write(chunk)
            tmp.rename(pbf)
    hw_ok = set(ROADS) | ({"track", "cycleway", "bridleway", "path"} if trails else set())
    elements = []
    fp = (osmium.FileProcessor(str(pbf), osmium.osm.WAY)
          .with_locations()
          .with_filter(osmium.filter.KeyFilter("waterway", "natural", "landuse", "highway")))
    for w in fp:
        t = w.tags
        keep = (t.get("waterway") in RIVERS or t.get("natural") == "water"
                or t.get("landuse") == "reservoir" or t.get("highway") in hw_ok)
        if not keep:
            continue
        try:
            geom = [{"lat": n.lat, "lon": n.lon} for n in w.nodes]
        except osmium.InvalidLocationError:
            continue
        if not any(south <= g["lat"] <= north and west <= g["lon"] <= east for g in geom):
            continue
        elements.append({"type": "way", "tags": dict(t), "geometry": geom})
    data = {"elements": elements}
    out_path.write_text(json.dumps(data))
    return data


OPENFREEMAP = "https://tiles.openfreemap.org/planet"
# OpenMapTiles road classes -> the OSM highway values used elsewhere in this module.
OMT_ROADS = {"motorway": "motorway", "trunk": "trunk", "primary": "primary", "secondary": "secondary",
             "tertiary": "tertiary", "minor": "unclassified", "service": "service",
             "track": "track", "path": "path"}


def query_openfreemap(south, west, north, east, max_tiles: int = 120) -> dict:
    """Same output shape as Overpass, decoded from OpenFreeMap vector tiles (OpenMapTiles schema)."""
    import math
    import mapbox_vector_tile

    bbox = (round(south, 4), round(west, 4), round(north, 4), round(east, 4))
    key = hashlib.sha1(repr(("ofm2", bbox)).encode()).hexdigest()[:16]
    out_path = CACHE / f"{key}.json"
    if out_path.exists():
        return json.loads(out_path.read_text())

    def tile_xy(lat, lon, z):
        n = 2 ** z
        x = (lon + 180) / 360 * n
        y = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n
        return x, y

    z = 14
    while True:
        x0, y0 = tile_xy(north, west, z)
        x1, y1 = tile_xy(south, east, z)
        tiles = [(x, y) for x in range(int(x0), int(x1) + 1) for y in range(int(y0), int(y1) + 1)]
        if len(tiles) <= max_tiles or z <= 10:
            break
        z -= 1
    meta = requests.get(OPENFREEMAP, timeout=60).json()
    url_t = meta["tiles"][0]
    tile_dir = CACHE / "ofm-tiles" / url_t.split("/")[-4]
    tile_dir.mkdir(parents=True, exist_ok=True)
    elements = []
    n = 2 ** z
    for tx, ty in tiles:
        tp = tile_dir / f"{z}-{tx}-{ty}.pbf"
        if not tp.exists():
            for attempt in range(4):
                try:
                    r = requests.get(url_t.format(z=z, x=tx, y=ty), timeout=60)
                    if r.status_code == 200:
                        tp.write_bytes(r.content)
                        break
                    if r.status_code == 204 or r.status_code == 404:
                        tp.write_bytes(b"")
                        break
                except requests.RequestException:
                    pass
                time.sleep(2 + 2 * attempt)
            else:
                raise RuntimeError(f"OpenFreeMap tile {z}/{tx}/{ty} failed")
        raw = tp.read_bytes()
        if not raw:
            continue
        layers = mapbox_vector_tile.decode(raw, default_options={"y_coord_down": True})

        def ll(pt, extent):
            gx = (tx + pt[0] / extent) / n
            gy = (ty + pt[1] / extent) / n
            lon = gx * 360 - 180
            lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * gy))))
            return {"lat": lat, "lon": lon}

        def lines(geom):
            t, c = geom["type"], geom["coordinates"]
            if t == "LineString":
                return [c]
            if t == "MultiLineString":
                return c
            if t == "Polygon":
                return [c[0]]
            if t == "MultiPolygon":
                return [p[0] for p in c]
            return []

        for lname in ("place", "mountain_peak"):
            layer = layers.get(lname)
            if not layer:
                continue
            ext = layer.get("extent", 4096)
            for feat in layer["features"]:
                pr = feat.get("properties", {})
                g = feat["geometry"]
                if g["type"] != "Point" or not (pr.get("name:en") or pr.get("name")):
                    continue
                tags = {"name": pr.get("name:latin") or pr.get("name"), "rank": pr.get("rank")}
                if lname == "place":
                    tags["place"] = pr.get("class")
                else:
                    tags["natural"] = "peak"
                    tags["ele"] = pr.get("ele")
                pt = ll(g["coordinates"], ext)
                elements.append({"type": "node", "tags": tags, "lat": pt["lat"], "lon": pt["lon"]})
        for lname, tagger in (
            ("water", lambda p: {"natural": "water"}),
            ("waterway", lambda p: {"waterway": p.get("class")} if p.get("class") in RIVERS else None),
            ("transportation", lambda p: {"highway": OMT_ROADS[p["class"]]} if p.get("class") in OMT_ROADS else None),
        ):
            layer = layers.get(lname)
            if not layer:
                continue
            ext = layer.get("extent", 4096)
            for feat in layer["features"]:
                tags = tagger(feat.get("properties", {}))
                if not tags:
                    continue
                for line in lines(feat["geometry"]):
                    if len(line) >= 2:
                        elements.append({"type": "way", "tags": tags,
                                         "geometry": [ll(pt, ext) for pt in line]})
    data = {"elements": elements, "zoom": z}
    CACHE.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data))
    return data


def features_for(terrain: Terrain, route_xy: np.ndarray | None = None, pad: float = 0.45) -> Features:
    """Map features for the area that shows on the print: the route's box plus some
    padding (the far terrain fades out anyway), clipped to the terrain grid."""
    f = terrain.frame
    if route_xy is not None:
        x0, y0 = route_xy.min(0)
        x1, y1 = route_xy.max(0)
        p = pad * max(x1 - x0, y1 - y0, 1000)
        x0, x1 = max(x0 - p, terrain.x[0]), min(x1 + p, terrain.x[-1])
        y0, y1 = max(y0 - p, terrain.y[0]), min(y1 + p, terrain.y[-1])
    else:
        x0, x1, y0, y1 = terrain.x[0], terrain.x[-1], terrain.y[0], terrain.y[-1]
    lat_a, lon_a = f.to_latlon(np.array([x0, x1, x0, x1]), np.array([y0, y0, y1, y1]))
    box = (min(lat_a), min(lon_a), max(lat_a), max(lon_a))
    source = os.environ.get("MEMORYLANE_OSM_SOURCE", "openfreemap")
    data = {"openfreemap": query_openfreemap, "geofabrik": query_geofabrik}.get(source, query)(*box)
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
        elif el["type"] == "node" and "lat" in el:
            x, y = frame.to_xy(np.array([el["lat"]]), np.array([el["lon"]]))
            kind = "peak" if tags.get("natural") == "peak" else tags.get("place")
            if kind:
                out.places.append((float(x[0]), float(y[0]), tags.get("name"), kind,
                                   tags.get("ele"), tags.get("rank")))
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
