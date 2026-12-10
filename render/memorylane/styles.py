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
    route_flat: str = "#F0A46C"   # route colour on flat ground (gradient ramps to `route`)
    halo: str = "#FFFFFF"         # outline behind the route
    slope_tint: str | None = None  # colour steep slopes lean towards
    road: str = "#FFFFFF"          # OSM roads drawn on the terrain
    road_alpha: float = 0.42
    trail_alpha: float = 0.20
    leg_swim: str = "#1F7FC4"      # route colours in --route-colour legs mode
    leg_road: str = "#C92E10"
    leg_offroad: str = "#E39B2D"
    title_font: str = "InterDisplay-SemiBold.otf"
    subtitle_font: str = "Inter-Light.otf"
    glow: float = 0.0              # 2D bloom around the route (neon looks), 0 = off
    contour_every_m: float | None = None  # fixed contour interval; None = automatic
    sun_strength: float = 3.2
    sun_elevation: float = 32.0   # degrees above horizon
    world_strength: float = 0.55
    shadow_strength: float = 0.55


STYLES: dict[str, Style] = {
    "neon": Style(
        name="neon",
        background="#0B0F14",
        text="#F2EEE6",
        muted="#7D8794",
        terrain=((0.0, "#141B23"), (0.3, "#1B2530"), (0.65, "#2A3644"), (1.0, "#4A5868")),
        contour="#5E7085",
        contour_alpha=0.22,
        sides="#0F151C",
        route="#FF6A1A",
        route_glow=2.2,
        start="#FF6A1A",
        finish="#FF6A1A",
        profile_fill="#FF6A1A",
        water="#0D1620",
        route_flat="#FFB070",
        halo="#0B0F14",
        slope_tint="#0E1319",
        road="#3A4757",
        road_alpha=0.55,
        trail_alpha=0.3,
        leg_swim="#33C3FF",
        leg_road="#FF6A1A",
        leg_offroad="#FFD23F",
        glow=0.7,
        sun_strength=2.2,
        sun_elevation=24.0,
        world_strength=0.25,
    ),
    "cartographer": Style(
        name="cartographer",
        background="#F3EBDA",
        text="#2E2418",
        muted="#7E6E58",
        terrain=((0.0, "#EFE6D0"), (0.25, "#E6D9B8"), (0.55, "#D8C49C"),
                 (0.8, "#C8AE86"), (1.0, "#F2ECE0")),
        contour="#8A5A32",
        contour_alpha=0.42,
        sides="#CDBB98",
        route="#B3121F",
        route_glow=0.05,
        start="#2E2418",
        finish="#B3121F",
        profile_fill="#8A5A32",
        water="#9EC3D2",
        route_flat="#D9775F",
        halo="#FBF6EA",
        slope_tint="#9B7B57",
        road="#6B5A45",
        road_alpha=0.45,
        trail_alpha=0.35,
        leg_swim="#1F6F9F",
        leg_road="#B3121F",
        leg_offroad="#4F6B2A",
        title_font="Caladea-Bold.ttf",
        subtitle_font="Caladea-Regular.ttf",
        sun_strength=3.2,
        sun_elevation=35.0,
    ),
    "sage": Style(
        name="sage",
        background="#F5F1E8",
        text="#1F2622",
        muted="#7E857F",
        terrain=((0.0, "#F1ECE0"), (0.15, "#E4E3D6"), (0.4, "#C4CCC0"),
                 (0.7, "#A3B1A7"), (1.0, "#D9DED8")),
        contour="#66746B",
        contour_alpha=0.16,
        sides="#B9BFB5",
        route="#C92E10",
        route_glow=0.1,
        start="#D23A1C",
        finish="#D23A1C",
        profile_fill="#D23A1C",
        water="#A9CFE0",
        route_flat="#EC9A62",
        halo="#FFF9F0",
        slope_tint="#7F9187",
        sun_strength=3.6,
        sun_elevation=30.0,
    ),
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
        road="#5B6E86",
        leg_swim="#59B7FF",
        leg_road="#FFB23E",
        leg_offroad="#E8E2D0",
        route_flat="#9C7A45",
        halo="#0E1826",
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
