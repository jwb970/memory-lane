"""Command line: GPX in, print-ready PNGs out.

    python -m memorylane render ../samples/route.gpx --title "Bob Graham Round" --style paper
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from . import dem, layout, styles, track


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="memorylane")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render", help="render a print from a GPX file")
    r.add_argument("gpx", type=Path)
    r.add_argument("--title", help="big title (default: name in the GPX file)")
    r.add_argument("--subtitle", help="line under the title (default: the date)")
    r.add_argument("--footer", help="small line at the bottom (default: start coordinates)")
    r.add_argument("--style", default="sage", choices=sorted(styles.STYLES))
    r.add_argument("--mode", default="landscape", choices=["landscape", "block"],
                   help="landscape: full-bleed, low camera up the climb; block: terrain diorama")
    r.add_argument("--out", type=Path, default=Path("out"))
    r.add_argument("--preview", type=float, default=0.0, metavar="SCALE",
                   help="render a quick proof at this fraction of A1 (e.g. 0.25); no size exports")
    r.add_argument("--sizes", default="A1,A2,A3,A4,A5", help="sizes to export from the A1 master")
    r.add_argument("--samples", type=int, default=64, help="Cycles samples (quality vs time)")
    r.add_argument("--azimuth", type=float, default=None,
                   help="camera bearing, degrees (default: landscape looks up the climb, block from the south)")
    r.add_argument("--elevation", type=float, default=None, help="camera height angle, degrees")
    r.add_argument("--exaggeration", type=float, default=None, help="vertical exaggeration (default: automatic)")
    r.add_argument("--threads", type=int, default=0)
    r.add_argument("--route-colour", default="solid", choices=["solid", "gradient", "legs"],
                   help="solid; gradient = by steepness; legs = water / road / off-road in their own colours")
    r.add_argument("--gradient-colour", action="store_true", help="same as --route-colour gradient")
    r.add_argument("--no-map", action="store_true", help="skip OpenStreetMap rivers, lakes and roads")
    r.add_argument("--no-labels", action="store_true", help="hide the altitude labels")
    r.add_argument("--wall", type=float, default=0.5,
                   help="height of the see-through wall rising off the route, 0 (none) to 1")
    a = ap.parse_args(argv)
    if a.cmd == "render":
        render_cmd(a)


def render_cmd(a: argparse.Namespace) -> None:
    t0 = time.time()
    style = styles.get(a.style)
    trk = track.load_gpx(a.gpx)
    print(f"track: {len(trk.lat)} points, {trk.length_m / 1000:.2f} km")

    if a.mode == "landscape":
        terrain = dem.terrain_around(trk.lat, trk.lon, margin=1.2, min_margin_m=2500, max_aspect=1.2,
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

    stem = a.gpx.stem + f"_{style.name}" + ("_preview" if a.preview else "")
    a.out.mkdir(parents=True, exist_ok=True)
    art_png = a.out / f"{stem}_art.png"

    marks = None
    credits = ["Elevation © DLR, Airbus (Copernicus DEM)"]
    if a.mode == "landscape":
        from . import landscape  # imports bpy; keep it out of the light commands
        shot = landscape.Shot(azimuth=a.azimuth, wall=a.wall,
                              route_colour="gradient" if a.gradient_colour else a.route_colour)
        # Flat routes look best from higher up with the ground lifted more;
        # mountain routes from low down, nearly true to scale.
        climb_m = float(np.percentile(ele, 98) - np.percentile(ele, 2))
        auto_el, auto_ex = (62.0, 4.0) if climb_m < 120 else (45.0, 2.2) if climb_m < 450 else (30.0, 1.35)
        shot.elevation = a.elevation if a.elevation is not None else auto_el
        shot.exaggeration = a.exaggeration if a.exaggeration is not None else auto_ex
        features = legs = None
        if not a.no_map:
            from . import osm
            try:
                features = osm.features_for(terrain, np.stack([x, y], 1))
                print(f"map: {len(features.rivers)} rivers, {len(features.lakes)} lakes, "
                      f"{len(features.roads)} roads, {len(features.trails)} trails")
                legs = osm.classify_route(np.stack([x, y], 1), dist, features, terrain)
            except RuntimeError as e:
                print(f"map: skipped ({e})")
                if shot.route_colour == "legs":
                    raise SystemExit("--route-colour legs needs the OpenStreetMap download")
        facts = landscape.render_landscape(terrain, np.stack([x, y], 1), dist, ele, style, art_png,
                                           (aw, ah), shot=shot, samples=a.samples, threads=a.threads,
                                           features=features, legs=legs)
        marks = {**facts, "full_bleed": True, "labels": not a.no_labels}
        if features is not None:
            credits.append("Map data © OpenStreetMap contributors")
        if legs is not None and shot.route_colour == "legs":
            step_d = np.diff(dist, prepend=dist[0])
            marks["legs_km"] = [float(step_d[legs == k].sum() / 1000) for k in range(3)]
    else:
        from . import scene
        view = scene.View(exaggeration=a.exaggeration)
        if a.azimuth is not None:
            view.azimuth = a.azimuth
        if a.elevation is not None:
            view.elevation = a.elevation
        facts = scene.render(terrain, np.stack([x, y], 1), style, art_png, (aw, ah),
                             view=view, samples=a.samples, threads=a.threads)

    text = layout.Text(
        title=a.title or trk.name or a.gpx.stem.replace("-", " "),
        subtitle=a.subtitle if a.subtitle is not None else
        (stats.date.strftime("%-d %B %Y") if stats.date else ""),
        footer=a.footer if a.footer is not None else _coords(trk.lat[0], trk.lon[0]),
    )
    poster = layout.compose(Image.open(art_png), page, style, text, stats, dist, ele, marks,
                            credits=" · ".join(credits))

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
        "gpx": str(a.gpx), "style": style.name, "title": text.title, "subtitle": text.subtitle,
        "distance_km": round(stats.distance_km, 2), "ascent_m": round(stats.ascent_m),
        "max_ele_m": round(stats.max_ele_m),
        "moving_time": layout.fmt_duration(stats.moving_time),
        "terrain_km": [round(terrain.width_m / 1000, 2), round(terrain.height_m / 1000, 2)],
        "files": [str(f) for f in files + [jpg]],
        "seconds": round(time.time() - t0, 1), **facts,
    }
    (a.out / f"{stem}.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


def _coords(lat: float, lon: float) -> str:
    return f"{abs(lat):.4f}° {'N' if lat >= 0 else 'S'}   {abs(lon):.4f}° {'E' if lon >= 0 else 'W'}"


if __name__ == "__main__":
    main()
