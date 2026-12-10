"""Command line: GPX in, print-ready PNGs out.

    python -m memorylane render ../samples/route.gpx --title "Bob Graham Round" --style paper
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image

from . import dem, layout, styles, track
from .design import RECOMMENDED, Design


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="memorylane")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render", help="render a print from a GPX file")
    r.add_argument("gpx", type=Path)
    r.add_argument("--design", type=Path, help="design JSON (see samples/designs); flags below override it")
    r.add_argument("--recommended", action="store_true", help="start from the recommended default design")
    r.add_argument("--title", help="big title (default: name in the GPX file)")
    r.add_argument("--subtitle", help="line under the title (default: the date)")
    r.add_argument("--footer", help="small line at the bottom (default: start coordinates)")
    r.add_argument("--athlete", help="personal line under the title, e.g. a name")
    r.add_argument("--finish-time", help="finish time to print, e.g. 3:41:07 (default: from the GPX)")
    r.add_argument("--date", help="date for the personal line")
    r.add_argument("--style", choices=sorted(styles.STYLES))
    r.add_argument("--mode", choices=["landscape", "block"],
                   help="landscape: full-bleed, low camera up the climb; block: terrain diorama")
    r.add_argument("--line", choices=["tube", "textured", "flat"], help="route line finish")
    r.add_argument("--markers", choices=["ring", "flag", "chequered"], help="start / finish markers")
    r.add_argument("--places", action=argparse.BooleanOptionalAction, default=None,
                   help="town and peak names")
    r.add_argument("--distance-markers", choices=["off", "km", "mi"])
    r.add_argument("--transitions", action=argparse.BooleanOptionalAction, default=None,
                   help="T1/T2 badges (with --route-colour legs)")
    r.add_argument("--profile", action=argparse.BooleanOptionalAction, default=None,
                   help="elevation chart at the bottom")
    r.add_argument("--units", choices=["metric", "imperial"])
    r.add_argument("--out", type=Path, default=Path("out"))
    r.add_argument("--name", help="output file stem (default: gpx name + style)")
    r.add_argument("--preview", type=float, default=0.0, metavar="SCALE",
                   help="render a quick proof at this fraction of A1 (e.g. 0.25); no size exports")
    r.add_argument("--sizes", default="A1,A2,A3,A4,A5", help="sizes to export from the A1 master")
    r.add_argument("--samples", type=int, default=64, help="Cycles samples (quality vs time)")
    r.add_argument("--azimuth", type=float, default=None,
                   help="camera bearing, degrees (default: landscape looks up the climb, block from the south)")
    r.add_argument("--elevation", type=float, default=None, help="camera height angle, degrees")
    r.add_argument("--exaggeration", type=float, default=None, help="vertical exaggeration (default: automatic)")
    r.add_argument("--threads", type=int, default=0)
    r.add_argument("--route-colour", choices=["solid", "gradient", "legs"],
                   help="solid; gradient = by steepness; legs = water / road / off-road in their own colours")
    r.add_argument("--no-map", action="store_true", help="skip OpenStreetMap rivers, lakes and roads")
    r.add_argument("--no-labels", action="store_true", help="hide the altitude labels")
    r.add_argument("--wall", type=float, default=None,
                   help="height of the see-through wall rising off the route, 0 (none) to 1")
    a = ap.parse_args(argv)
    if a.cmd == "render":
        render_cmd(a)


def design_from_args(a: argparse.Namespace) -> Design:
    import copy
    dz = Design.load(a.design) if a.design else copy.deepcopy(RECOMMENDED) if a.recommended else Design()
    dz.override(title=a.title, subtitle=a.subtitle, footer=a.footer, athlete=a.athlete,
                finish_time=a.finish_time, date=a.date, style=a.style, mode=a.mode, line=a.line,
                markers=a.markers, places=a.places, distance_markers=a.distance_markers,
                transitions=a.transitions, profile=a.profile, units=a.units, azimuth=a.azimuth,
                elevation=a.elevation, exaggeration=a.exaggeration, route_colour=a.route_colour,
                wall=a.wall)
    if a.no_map:
        dz.map_details = False
    if a.no_labels:
        dz.altitude_labels = False
    return dz


def render_cmd(a: argparse.Namespace) -> None:
    t0 = time.time()
    dz = design_from_args(a)
    a.mode = dz.mode
    style = styles.get(dz.style)
    trk = track.load_gpx(a.gpx)
    print(f"track: {len(trk.lat)} points, {trk.length_m / 1000:.2f} km")

    if a.mode == "landscape":
        terrain = dem.terrain_around(trk.lat, trk.lon, margin=1.2, min_margin_m=4500, max_aspect=1.2,
                                     max_cells=1600)
    else:
        terrain = dem.terrain_around(trk.lat, trk.lon)
    print(f"terrain: {terrain.z.shape[1]}x{terrain.z.shape[0]} grid, "
          f"{terrain.width_m / 1000:.1f} x {terrain.height_m / 1000:.1f} km, "
          f"{terrain.z.min():.0f}-{terrain.z.max():.0f} m")

    # Route drawn and profiled from DEM heights: consistent with the terrain
    # and immune to barometer drift; GPS heights are noisy on most devices.
    step = float(terrain.x[1] - terrain.x[0]) / 2
    lat, lon, dist = track.resample(trk, step)
    x, y = terrain.frame.to_xy(lat, lon)
    # Iron out GPS zig-zags so the tube doesn't kink at print size.
    x = track.smooth(np.asarray(x), dist, window_m=max(20.0, 4 * step))
    y = track.smooth(np.asarray(y), dist, window_m=max(20.0, 4 * step))
    ele = dem.sample(lat, lon, order=1)
    # The DEM is a surface model: bridges, buildings and trees show up as spikes.
    # A running median removes them before the usual smoothing.
    from scipy.ndimage import median_filter
    ele = median_filter(ele, size=max(3, int(200 / step) | 1), mode="nearest")
    ele = track.smooth(ele, dist, window_m=80)
    stats = track.compute_stats(trk, np.interp(trk.dist, dist, ele))

    W, H = layout.A_SIZES_PX["A1"]
    scale = a.preview or 1.0
    page = layout.Page(round(W * scale), round(H * scale))
    _, _, aw, ah = page.art_box

    stem = (a.name or a.gpx.stem + f"_{style.name}") + ("_preview" if a.preview else "")
    a.out.mkdir(parents=True, exist_ok=True)
    art_png = a.out / f"{stem}_art.png"

    marks = None
    credits = ["Elevation © DLR, Airbus (Copernicus DEM)"]
    if a.mode == "landscape":
        from . import landscape  # imports bpy; keep it out of the light commands
        shot = landscape.Shot(azimuth=dz.azimuth, wall=dz.wall, route_colour=dz.route_colour, line=dz.line)
        # Flat routes look best from higher up with the ground lifted more;
        # mountain routes from low down, nearly true to scale.
        climb_m = float(np.percentile(ele, 98) - np.percentile(ele, 2))
        auto_el, auto_ex = (62.0, 4.0) if climb_m < 120 else (45.0, 2.2) if climb_m < 450 else (30.0, 1.35)
        shot.elevation = dz.elevation if dz.elevation is not None else auto_el
        shot.exaggeration = dz.exaggeration if dz.exaggeration is not None else auto_ex
        features = legs = None
        xy = np.stack([x, y], 1)
        if dz.map_details or dz.places or dz.route_colour == "legs":
            from . import osm
            try:
                features = osm.features_for(terrain, xy)
                print(f"map: {len(features.rivers)} rivers, {len(features.lakes)} lakes, "
                      f"{len(features.roads)} roads, {len(features.trails)} trails, "
                      f"{len(features.places)} places")
                legs = osm.classify_route(xy, dist, features, terrain)
            except RuntimeError as e:
                print(f"map: skipped ({e})")
                if shot.route_colour == "legs":
                    raise SystemExit("route_colour legs needs the OpenStreetMap download")
        draw_features = features if dz.map_details else None
        if draw_features is None and features is not None:
            from . import osm
            draw_features = osm.Features()
        labels = _label_points(dz, xy, dist, ele, terrain, features, legs)
        facts = landscape.render_landscape(terrain, xy, dist, ele, style, art_png,
                                           (aw, ah), shot=shot, samples=a.samples, threads=a.threads,
                                           features=draw_features, legs=legs,
                                           points=[p["xy"] for p in labels])
        marks = {**facts, "full_bleed": True, "labels": dz.altitude_labels, "markers": dz.markers, "units": dz.units,
                 "places_px": [], "distance_px": [], "transitions_px": []}
        for p, (px, py, vis) in zip(labels, facts.pop("points_px")):
            if not vis:
                continue
            if p["kind"] == "distance":
                marks["distance_px"].append((p["label"], (px, py)))
            elif p["kind"] == "transition":
                marks["transitions_px"].append((p["label"], (px, py)))
            elif sum(q[1] == p["kind"] for q in marks["places_px"]) < 4:  # a few of each, best first
                marks["places_px"].append((p["label"], p["kind"], p.get("ele"), (px, py)))
        marks.pop("points_px", None)
        if features is not None and (dz.map_details or marks["places_px"]):
            credits.append("Map data © OpenStreetMap contributors")
        if legs is not None and shot.route_colour == "legs":
            step_d = np.diff(dist, prepend=dist[0])
            marks["legs_km"] = [float(step_d[legs == k].sum() / 1000) for k in range(3)]
    else:
        from . import scene
        view = scene.View(exaggeration=dz.exaggeration)
        if dz.azimuth is not None:
            view.azimuth = dz.azimuth
        if dz.elevation is not None:
            view.elevation = dz.elevation
        facts = scene.render(terrain, np.stack([x, y], 1), style, art_png, (aw, ah),
                             view=view, samples=a.samples, threads=a.threads)

    date_txt = dz.date or (stats.date.strftime("%-d %B %Y") if stats.date else "")
    personal = " · ".join(p for p in (dz.athlete, dz.finish_time, dz.date if dz.athlete else None) if p)
    text = layout.Text(
        title=dz.title or trk.name or a.gpx.stem.replace("-", " "),
        subtitle=dz.subtitle if dz.subtitle is not None else date_txt,
        footer=dz.footer if dz.footer is not None else _coords(trk.lat[0], trk.lon[0]),
        personal=personal.upper(),
        time_text=dz.finish_time,
    )
    poster = layout.compose(Image.open(art_png), page, style, text, stats, dist, ele, marks,
                            credits=" · ".join(credits), profile=dz.profile, units=dz.units)

    if a.preview:
        out = a.out / f"{stem}.png"
        poster.save(out, dpi=(round(layout.DPI * scale),) * 2)
        files = [out]
    else:
        files = layout.export_sizes(poster, a.out, stem, [s.strip() for s in a.sizes.split(",")])
    jpg = a.out / f"{stem}_web.jpg"
    web = poster.copy()
    web.thumbnail((1400, 1400), Image.LANCZOS)
    web.save(jpg, quality=90)

    meta = {
        "gpx": str(a.gpx), "design": asdict(dz), "style": style.name, "title": text.title, "subtitle": text.subtitle,
        "distance_km": round(stats.distance_km, 2), "ascent_m": round(stats.ascent_m),
        "max_ele_m": round(stats.max_ele_m),
        "moving_time": layout.fmt_duration(stats.moving_time),
        "terrain_km": [round(terrain.width_m / 1000, 2), round(terrain.height_m / 1000, 2)],
        "files": [str(f) for f in files + [jpg]],
        "seconds": round(time.time() - t0, 1), **facts,
    }
    (a.out / f"{stem}.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


def _label_points(dz: Design, xy, dist, ele, terrain, features, legs) -> list[dict]:
    """Map positions to label: a few places and peaks, distance markers, T1/T2."""
    out: list[dict] = []
    if dz.places and features is not None and features.places:
        x0, x1 = float(terrain.x.min()), float(terrain.x.max())
        y0, y1 = float(terrain.y.min()), float(terrain.y.max())
        pad = 0.08 * (x1 - x0)
        town_rank = {"city": 0, "town": 1, "village": 2, "suburb": 3, "hamlet": 4}
        peaks, towns, seen = [], [], set()
        for (px, py, name, kind, pe, _rank) in features.places:
            if not name or name in seen or not (x0 + pad < px < x1 - pad and y0 + pad < py < y1 - pad):
                continue
            seen.add(name)
            if kind == "peak":
                try:
                    h = float(str(pe).split()[0].replace(",", "."))
                except (TypeError, ValueError):
                    continue
                d = float(np.min(np.hypot(xy[:, 0] - px, xy[:, 1] - py)))
                if d < 5000:  # peaks near the route, not the far skyline
                    peaks.append((-h, px, py, name, h))
            elif kind in town_rank:
                d = float(np.min(np.hypot(xy[:, 0] - px, xy[:, 1] - py)))
                towns.append((town_rank[kind], d, px, py, name))
        towns.sort()
        peaks.sort()
        for _, _, px, py, name in towns[:10]:
            out.append({"kind": "town", "label": name, "xy": (px, py)})
        for _, px, py, name, h in peaks[:10]:
            out.append({"kind": "peak", "label": name, "xy": (px, py),
                        "ele": h})
    if dz.distance_markers in ("km", "mi"):
        unit = 1000.0 if dz.distance_markers == "km" else 1609.344
        total = dist[-1] / unit
        every = next((e for e in (1, 2, 5, 10, 20, 50) if total / e <= 10), 100)
        for n in np.arange(every, total - every * 0.4, every):
            i = int(np.searchsorted(dist, n * unit))
            out.append({"kind": "distance", "label": f"{n:g}", "xy": (float(xy[i, 0]), float(xy[i, 1]))})
    # T1/T2 only for a real triathlon: the route must start with a swim.
    if dz.transitions and dz.route_colour == "legs" and legs is not None and legs[0] == 0 \
            and (legs == 0).mean() > 0.01:
        change = np.flatnonzero(np.diff(legs) != 0) + 1
        for n, i in enumerate(change[:2], start=1):
            out.append({"kind": "transition", "label": f"T{n}", "xy": (float(xy[i, 0]), float(xy[i, 1]))})
    return out


def _coords(lat: float, lon: float) -> str:
    return f"{abs(lat):.4f}° {'N' if lat >= 0 else 'S'}   {abs(lon):.4f}° {'E' if lon >= 0 else 'W'}"


if __name__ == "__main__":
    main()
