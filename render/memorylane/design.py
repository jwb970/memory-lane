"""Every look option for one print, in one place.

A design can be saved as JSON (see `samples/designs/`) and is meant to map
one-to-one onto the website designer's saved settings. Command-line flags
override whatever the file says.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass
class Design:
    # Text
    title: str | None = None          # default: name in the GPX file
    subtitle: str | None = None       # default: the date
    athlete: str | None = None        # personal line, e.g. "Jamie Pollard"
    finish_time: str | None = None    # e.g. "3:41:07"; default: moving time from the GPX
    date: str | None = None           # override the date on the personal line
    footer: str | None = None         # default: start coordinates

    # Look
    style: str = "sage"               # sage | neon | cartographer | paper | midnight | alpine
    mode: str = "landscape"           # landscape | block
    line: str = "tube"                # tube | textured | flat
    route_colour: str = "solid"       # solid | gradient | legs
    wall: float = 0.5                 # see-through wall above the line, 0-1 (tube/textured only)

    # Markers and labels
    markers: str = "ring"             # ring (start ring, finish dot) | flag | chequered
    altitude_labels: bool = True      # heights at start, summit, finish
    places: bool = True               # sparse town and peak names from OpenStreetMap
    distance_markers: str = "off"     # off | km | mi
    transitions: bool = True          # T1/T2 badges when route_colour is "legs"

    # Bottom panel
    profile: bool = True              # elevation chart
    units: str = "metric"             # metric | imperial (stats)

    # Camera (None = automatic)
    azimuth: float | None = None
    elevation: float | None = None
    exaggeration: float | None = None

    # Map
    map_details: bool = True          # rivers, lakes, roads

    @classmethod
    def load(cls, path: str | Path | None) -> "Design":
        if not path:
            return cls()
        data = json.loads(Path(path).read_text())
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise SystemExit(f"{path}: unknown design options {sorted(unknown)}")
        return cls(**data)

    def override(self, **kw) -> "Design":
        for k, v in kw.items():
            if v is not None:
                setattr(self, k, v)
        return self

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


# The combination we recommend as the default product look.
RECOMMENDED = Design(style="sage", line="tube", markers="ring", altitude_labels=True, places=True,
                     distance_markers="off", profile=True, wall=0.5)
