"""Colour and lighting presets. Each one is a complete look for a print."""

from __future__ import annotations

from dataclasses import dataclass


def hex_rgb(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))  # type: ignore[return-value]


@dataclass(frozen=True)
class Style:
    name: str
    background: str          # poster paper colour
    text: str                # main text colour
    muted: str               # labels, footer
    terrain: tuple[tuple[float, str], ...]  # hypsometric ramp, 0 = lowest, 1 = highest
    contour: str
    contour_alpha: float
    sides: str               # cut faces of the terrain block
    route: str
    route_glow: float        # emission strength on the route line
    start: str
    finish: str
    profile_fill: str
    water: str = "#C9D6D6"
    sun_strength: float = 3.2
    sun_elevation: float = 32.0   # degrees above horizon
    world_strength: float = 0.55
    shadow_strength: float = 0.55


STYLES: dict[str, Style] = {
    "paper": Style(
        name="paper",
        background="#F4F0E8",
        text="#26241F",
        muted="#8A8478",
        terrain=((0.0, "#BFC6AA"), (0.30, "#D6D3BC"), (0.60, "#E6DFCD"),
                 (0.85, "#EDE7DA"), (1.0, "#F5F2EA")),
        contour="#6E6656",
        contour_alpha=0.30,
        sides="#CFC6B3",
        route="#E2482B",
        route_glow=0.6,
        start="#26241F",
        finish="#E2482B",
        profile_fill="#E2482B",
    ),
    "midnight": Style(
        name="midnight",
        background="#0E1826",
        text="#EEF2F7",
        muted="#7F8EA3",
        terrain=((0.0, "#1A2838"), (0.35, "#26384D"), (0.7, "#4A607A"),
                 (1.0, "#AEBDD0")),
        contour="#A9BCD4",
        contour_alpha=0.22,
        sides="#132031",
        route="#FFB23E",
        route_glow=4.0,
        start="#EEF2F7",
        finish="#FFB23E",
        profile_fill="#FFB23E",
        water="#0A121D",
        sun_strength=2.6,
        sun_elevation=26.0,
        world_strength=0.35,
        shadow_strength=0.7,
    ),
    "alpine": Style(
        name="alpine",
        background="#FFFFFF",
        text="#1F2A2E",
        muted="#7D8A8E",
        terrain=((0.0, "#8FAE7E"), (0.30, "#B8C792"), (0.55, "#D9D2AF"),
                 (0.78, "#C9BBA6"), (0.92, "#ECE8E2"), (1.0, "#FFFFFF")),
        contour="#4F5B4A",
        contour_alpha=0.25,
        sides="#B9B2A2",
        route="#C8102E",
        route_glow=0.5,
        start="#1F2A2E",
        finish="#C8102E",
        profile_fill="#C8102E",
        water="#A9C8D8",
    ),
}


def get(name: str) -> Style:
    try:
        return STYLES[name]
    except KeyError:
        raise SystemExit(f"Unknown style {name!r}. Choose from: {', '.join(STYLES)}")
