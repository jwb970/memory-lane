# Memory Lane

Personalised 3D route prints: a customer's GPX track drawn on real terrain,
with the title, date and stats laid out as a poster, print-ready at A5 to A1.

This repo holds the **art engine** (`render/`). The shop (Lovable + Supabase +
Stripe) will live alongside it later.

## Quick start (macOS / Linux / WSL)

You need Python **3.13** (the Blender `bpy` wheel is built for exactly that
version) and [uv](https://docs.astral.sh/uv/) or plain `pip`.

```bash
uv venv -p 3.13 .venv && source .venv/bin/activate
uv pip install -e "render[dev]"          # pulls Blender 5.3 as a Python module (~400 MB)

cd render
python -m memorylane render ../samples/korita-zbevnica.gpx \
    --title "Korita to Zbevnica" --style paper --preview 0.25 --out ../out
```

`--preview 0.25` makes a quick proof (about A5 resolution, ~20 s).
Leave it out for the real thing: an A1 master at 300 dpi, scaled down to
A2, A3, A4 and A5 (`--sizes` to choose). Elevation tiles are cached in
`~/.cache/memorylane/dem` after the first run.

In VS Code: open the repo folder, pick `.venv` as the interpreter, and use the
Run and Debug launchers ("Preview render" / "Full print render"). Tests run in
the Testing panel or with `cd render && pytest`.

## Options

Every look option lives in one **design file** (JSON), meant to map one-to-one onto the
website designer's saved settings. See `samples/designs/` (`recommended.json` is the
default product look). Flags override the file:

    python -m memorylane render ../samples/alpe-d-huez.gpx --design ../samples/designs/recommended.json --line textured

| Option (JSON / flag) | Default | Meaning |
|---|---|---|
| `style` / `--style` | `sage` | `sage`, `neon`, `cartographer`, `paper`, `midnight`, `alpine` |
| `mode` / `--mode` | `landscape` | `landscape` (full bleed, camera up the climb) or `block` (v1 diorama) |
| `line` / `--line` | `tube` | `tube` (glossy 3D), `textured` (tube with a painted centre stripe), `flat` (drawn on the map) |
| `route_colour` / `--route-colour` | `solid` | `solid`, `gradient` (steepness) or `legs` (swim / road / trail colours + legend) |
| `wall` / `--wall` | `0.5` | See-through wall rising off the line, 0 to 1 |
| `markers` / `--markers` | `ring` | Start/finish: `ring` (ring + dot), `flag`, `chequered` |
| `altitude_labels` / `--no-labels` | on | Heights at start, summit, finish |
| `places` / `--places`, `--no-places` | on | Up to 4 towns and 4 peaks (with heights) from OpenStreetMap, hidden when behind a hill |
| `distance_markers` / `--distance-markers` | `off` | `km` or `mi` discs; interval picked so there are at most 10 |
| `transitions` / `--transitions` | on | T1/T2 badges, only when `legs` is on and the route starts with a swim |
| `profile` / `--profile`, `--no-profile` | on | Elevation chart at the bottom |
| `units` / `--units` | `metric` | `imperial` gives miles and feet |
| `athlete`, `finish_time`, `date` | none | Personal line under the title; finish time also replaces the GPX time |
| `title`, `subtitle`, `footer` | from GPX | Subtitle defaults to the date, footer to start coordinates |
| `azimuth`, `elevation`, `exaggeration` | auto | Camera bearing, angle, vertical stretch |
| `map_details` / `--no-map` | on | Rivers, lakes, roads from OpenStreetMap |

Other flags: `--recommended`, `--name` (output stem), `--preview SCALE`, `--samples`, `--sizes`, `--out`.

Map data comes from OpenFreeMap vector tiles by default (`MEMORYLANE_OSM_SOURCE=geofabrik`
or `overpass` to switch).

## How it works

1. **`track.py`**: reads GPX with `gpxpy`, keeps the recorded (timestamped) track,
   drops duplicate points and GPS spikes, works out distance, moving time and climb.
2. **`dem.py`**: fetches Copernicus GLO-30 elevation tiles (free, global, 30 m) from
   AWS open data, and builds a metric grid around the route (local transverse Mercator).
   Route heights come from the DEM, not the GPS, so the line sits on the ground and
   the climb figure is not thrown by barometer drift.
3. **`surface.py`**: paints the terrain texture in numpy: elevation tint plus contour
   lines with even width on any slope.
4. **`scene.py`**: headless Blender (Cycles): terrain mesh, block sides, route as a
   tube, start/finish markers, low sun from the upper left, soft shadow on the
   floor; the camera auto-frames the block.
5. **`layout.py`**: Pillow composes the poster: render, title, date, elevation profile,
   stats row, coordinates; exports each A-size at 300 dpi.

| Size | mm | px at 300 dpi |
|---|---|---|
| A1 | 594 x 841 | 7016 x 9933 |
| A2 | 420 x 594 | 4961 x 7016 |
| A3 | 297 x 420 | 3508 x 4961 |
| A4 | 210 x 297 | 2480 x 3508 |
| A5 | 148 x 210 | 1748 x 2480 |

## Data and licences

- Elevation: Copernicus DEM GLO-30, © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018,
  provided under COPERNICUS by the European Union and ESA. Free for commercial use
  with that attribution.
- Fonts: Inter (SIL OFL 1.1), bundled in `render/fonts`.
- Sample GPX files: from the gpxpy test suite (Apache-2.0); see `samples/README.md`.

## Push to GitHub

```bash
gh repo create memory-lane --private --source . --push
# or: create an empty private repo on github.com, then
git remote add origin git@github.com:<you>/memory-lane.git && git push -u origin main
```

## Next up (phase 1 to 2)

- Render 3 of your own activities and print at A3.
- Bleed and safe area once Prodigi's file spec per product is confirmed.
- Combined / grid layouts for multi-day events (Three Peaks).
- `.FIT` and `.TCX` input (`fitdecode`).
- Optional OSM context (lakes, peaks, towns) and UK LIDAR for sharper fells.
