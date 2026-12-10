"""Poster layout: paper sizes, the text block and the elevation profile.

Everything is measured as a fraction of the page width, so one layout works
at every A-size (they all share the 1:sqrt(2) shape).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .styles import Style, hex_rgb
from .track import Stats

FONTS = Path(__file__).resolve().parent.parent / "fonts"
DPI = 300

# Paper sizes in mm (portrait) and pixels at 300 dpi.
A_SIZES_MM = {"A1": (594, 841), "A2": (420, 594), "A3": (297, 420), "A4": (210, 297), "A5": (148, 210)}


def px_at_300(mm: tuple[int, int]) -> tuple[int, int]:
    return tuple(round(v / 25.4 * DPI) for v in mm)  # type: ignore[return-value]


A_SIZES_PX = {k: px_at_300(v) for k, v in A_SIZES_MM.items()}  # A1 = 7016 x 9933


@dataclass
class Text:
    title: str
    subtitle: str = ""
    footer: str = ""
    personal: str = ""          # e.g. "JAMIE POLLARD · 3:41:07"
    time_text: str | None = None  # finish time for the stats row, overrides the GPX time


@dataclass
class Page:
    """Where things go on a page W x H pixels."""

    W: int
    H: int

    @property
    def margin(self) -> int:
        return round(self.W * 0.075)

    @property
    def art_box(self) -> tuple[int, int, int, int]:
        """(left, top, width, height) of the 3D render."""
        m = self.margin
        top = round(m * 0.8)
        return m, top, self.W - 2 * m, round(self.H * 0.64) - top

    def u(self, f: float) -> int:
        """A length given as a fraction of page width."""
        return max(1, round(self.W * f))


def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / name), size)


def tracked(draw: ImageDraw.ImageDraw, xy, text: str, f: ImageFont.FreeTypeFont, fill,
            tracking: float = 0.0, anchor: str = "l") -> int:
    """Draw letter-spaced text. tracking is in ems. Returns the drawn width."""
    space = f.size * tracking
    widths = [f.getlength(ch) for ch in text]
    total = sum(widths) + space * max(len(text) - 1, 0)
    x, y = xy
    if anchor == "c":
        x -= total / 2
    elif anchor == "r":
        x -= total
    for ch, w in zip(text, widths):
        draw.text((x, y), ch, font=f, fill=fill, anchor="ls")
        x += w + space
    return round(total)


def fmt_duration(td: timedelta | None) -> str:
    if td is None:
        return ""
    s = int(td.total_seconds())
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def stat_items(stats: Stats, units: str = "metric", time_text: str | None = None) -> list[tuple[str, str, str]]:
    """(label, value, unit) for the stats row; skips what we don't know."""
    if units == "imperial":
        items = [("DISTANCE", f"{stats.distance_km / 1.609344:,.1f}", "mi"),
                 ("ELEVATION GAIN", f"{stats.ascent_m * 3.28084:,.0f}", "ft"),
                 ("HIGHEST POINT", f"{stats.max_ele_m * 3.28084:,.0f}", "ft")]
    else:
        items = [("DISTANCE", f"{stats.distance_km:,.1f}", "km"),
                 ("ELEVATION GAIN", f"{stats.ascent_m:,.0f}", "m"),
                 ("HIGHEST POINT", f"{stats.max_ele_m:,.0f}", "m")]
    if time_text:
        items.append(("TIME", time_text, ""))
        return items
    t = stats.moving_time or stats.elapsed_time
    if t and t.total_seconds() > 60:
        items.append(("TIME", fmt_duration(t), ""))
    return items


def compose(art_rgba: Image.Image, page: Page, style: Style, text: Text, stats: Stats,
            profile_dist_m: np.ndarray, profile_ele_m: np.ndarray,
            marks: dict | None = None, credits: str = "", profile: bool = True,
            units: str = "metric") -> Image.Image:
    bg = tuple(round(c * 255) for c in hex_rgb(style.background))
    ink = tuple(round(c * 255) for c in hex_rgb(style.text))
    muted = tuple(round(c * 255) for c in hex_rgb(style.muted))
    accent = tuple(round(c * 255) for c in hex_rgb(style.profile_fill))

    img = Image.new("RGB", (page.W, page.H), bg)
    left, top, aw, ah = page.art_box

    # The render's shadow catcher is black with alpha; soften it slightly.
    art = art_rgba.convert("RGBA")
    if not (marks and marks.get("full_bleed")):
        art = feather(art)
    if style.glow:
        art = bloom(art, style.route, style.glow)
    k = aw / art.width
    if art.width != aw:
        art = art.resize((aw, round(art.height * k)), Image.LANCZOS)
    # A wide block renders shorter than the box: centre it in the space.
    oy = top + max(0, (ah - art.height) // 2)
    img.paste(art, (left, oy), art)
    if marks:
        _marks(img, page, style, marks, left, oy, k, profile_ele_m)

    d = ImageDraw.Draw(img)
    cx = page.W // 2
    m = page.margin
    y = top + ah + page.u(0.075)

    # Title and subtitle.
    title = text.title.upper()
    tsize = page.u(0.068)
    tf = font(style.title_font, tsize)
    while tf.getlength(title) * 1.15 > page.W - 2 * m and tsize > page.u(0.03):
        tsize = round(tsize * 0.94)
        tf = font(style.title_font, tsize)
    tracked(d, (cx, y), title, tf, ink, tracking=0.12, anchor="c")
    y += page.u(0.040)
    if text.subtitle:
        sf = font(style.subtitle_font, page.u(0.0185))
        tracked(d, (cx, y), text.subtitle.upper(), sf, muted, tracking=0.28, anchor="c")
    y += page.u(0.040)

    if text.personal:
        pf = font("Inter-Medium.otf", page.u(0.0145))
        tracked(d, (cx, y - page.u(0.006)), text.personal.upper(), pf, ink, tracking=0.2, anchor="c")
        y += page.u(0.030)

    # Elevation profile (optional).
    pw = page.W - 2 * m
    if profile:
        ph = page.u(0.075)
        _profile(img, (m, y, pw, ph), profile_dist_m, profile_ele_m, accent, bg)
        y += ph + page.u(0.050)
    else:
        d.line([(m + pw * 0.3, y), (m + pw * 0.7, y)], fill=muted, width=max(1, page.u(0.0005)))
        y += page.u(0.055)

    # Stats row: label above, value below, evenly spaced columns.
    items = stat_items(stats, units, text.time_text)
    col_w = pw / len(items)
    lf = font("Inter-Medium.otf", page.u(0.0105))
    vf = font("InterDisplay-Light.otf", page.u(0.034))
    uf = font("Inter-Light.otf", page.u(0.016))
    for i, (label, value, unit) in enumerate(items):
        x = m + col_w * (i + 0.5)
        tracked(d, (x, y), label, lf, muted, tracking=0.22, anchor="c")
        vy = y + page.u(0.046)
        vw = vf.getlength(value)
        uw = uf.getlength(unit) + (page.u(0.006) if unit else 0)
        x0 = x - (vw + uw) / 2
        d.text((x0, vy), value, font=vf, fill=ink, anchor="ls")
        if unit:
            d.text((x0 + vw + page.u(0.006), vy), unit, font=uf, fill=muted, anchor="ls")
        if i:
            sx = round(m + col_w * i)
            d.line([(sx, y - page.u(0.012)), (sx, vy + page.u(0.004))], fill=muted, width=max(1, page.u(0.0004)))

    # Legend for water / road / off-road colouring, with the distance of each.
    if marks and marks.get("legs_km"):
        _legend(img, page, style, marks["legs_km"], y + page.u(0.085))

    # Credits for map data, small, bottom right.
    if credits:
        cf = font("Inter-Regular.otf", page.u(0.0065))
        d.text((page.W - m, page.H - round(m * 0.45)), credits, font=cf, fill=muted, anchor="rs")

    # Footer.
    if text.footer:
        ff = font("Inter-Regular.otf", page.u(0.0095))
        tracked(d, (cx, page.H - round(m * 0.75)), text.footer.upper(), ff, muted, tracking=0.3, anchor="c")
    return img


def _legend(img, page, style, km, y):
    d = ImageDraw.Draw(img)
    names = ("WATER", "ROAD", "TRAIL")
    cols = (style.leg_swim, style.leg_road, style.leg_offroad)
    items = [(n, c, k) for n, c, k in zip(names, cols, km) if k >= 0.05]
    lf = font("Inter-Medium.otf", page.u(0.0105))
    gap = page.u(0.05)
    parts = [f"{n}  {k:,.1f} KM" for n, _, k in items]
    sw = page.u(0.028)
    widths = [sw + page.u(0.012) + lf.getlength(p) * 1.2 for p in parts]
    x = (page.W - sum(widths) - gap * (len(items) - 1)) / 2
    muted = tuple(round(c * 255) for c in hex_rgb(style.muted))
    for (n, c, k), p, w in zip(items, parts, widths):
        rgb = tuple(round(v * 255) for v in hex_rgb(c))
        d.line([(x, y - lf.size * 0.35), (x + sw, y - lf.size * 0.35)], fill=rgb, width=page.u(0.004))
        tracked(d, (x + sw + page.u(0.012), y), p, lf, muted, tracking=0.2)
        x += w + gap


def _marks(img, page, style, marks, ox, oy, k, ele):
    """Markers and labels drawn flat on top of the render: place names, distance markers,
    T1/T2 badges, start/finish markers and altitude labels."""
    d = ImageDraw.Draw(img)
    red = tuple(round(c * 255) for c in hex_rgb(style.route))
    halo = tuple(round(c * 255) for c in hex_rgb(style.halo))
    ink = tuple(round(c * 255) for c in hex_rgb(style.text))
    muted = tuple(round(c * 255) for c in hex_rgb(style.muted))
    boxes: list[tuple[float, float, float, float]] = []

    def free(b, grow=0.0):
        x0, y0, x1, y1 = b[0] - grow, b[1] - grow, b[2] + grow, b[3] + grow
        return all(x1 < c[0] or x0 > c[2] or y1 < c[1] or y0 > c[3] for c in boxes)

    def at(xy):
        return ox + xy[0] * k, oy + xy[1] * k

    r = page.u(0.011)
    imperial = marks.get("units") == "imperial"

    def height(m: float) -> str:
        return f"{m * 3.28084:,.0f} ft" if imperial else f"{m:,.0f} m"

    sx, sy = at(marks["px_start"])
    fx, fy = at(marks["px_finish"])
    loop = marks.get("loop", False) or np.hypot(sx - fx, sy - fy) < r * 2
    for (x, y) in ((sx, sy), (fx, fy)):
        boxes.append((x - r * 2, y - r * 2, x + r * 2, y + r * 2))
    sw = page.u(0.0028)

    # Place names and peaks: small, muted, never over the route ends or each other.
    pf = font("Inter-Medium.otf", page.u(0.0105))
    pk = font("Inter-Regular.otf", page.u(0.0095))
    for name, kind, elev, px in marks.get("places_px", []):
        x, y = at(px)
        txt = name.upper() if kind != "peak" else name
        f_ = pf if kind != "peak" else pk
        tw = f_.getlength(txt)
        b = (x - tw / 2, y - f_.size * 1.9, x + tw / 2, y + f_.size * (1.3 if elev else 0.3))
        if not free(b, page.u(0.004)):
            continue
        boxes.append(b)
        if kind == "peak":
            d.polygon([(x, y - r * 0.55), (x - r * 0.4, y + r * 0.1), (x + r * 0.4, y + r * 0.1)], fill=muted)
            d.text((x, y - r * 0.8), txt, font=f_, fill=ink, anchor="ms", stroke_width=sw, stroke_fill=halo)
            if elev:
                d.text((x, y + r * 1.4), height(float(elev)), font=pk, fill=muted, anchor="ms",
                       stroke_width=sw, stroke_fill=halo)
        else:
            d.ellipse([x - r * 0.22, y - r * 0.22, x + r * 0.22, y + r * 0.22], fill=ink)
            tracked(d, (x, y - r * 0.6), txt, f_, ink, tracking=0.12, anchor="c")

    # Distance markers: small numbered discs along the line.
    df = font("Inter-SemiBold.otf", page.u(0.0082))
    for lbl, px in marks.get("distance_px", []):
        x, y = at(px)
        rr = r * 0.78
        b = (x - rr, y - rr, x + rr, y + rr)
        if not free(b):
            continue
        boxes.append(b)
        d.ellipse(b, fill=halo, outline=red, width=page.u(0.0018))
        d.text((x, y + df.size * 0.36), lbl, font=df, fill=ink, anchor="ms")

    # Triathlon transitions.
    tf = font("Inter-SemiBold.otf", page.u(0.0095))
    for lbl, px in marks.get("transitions_px", []):
        x, y = at(px)
        w2 = tf.getlength(lbl) / 2 + r * 0.45
        b = (x - w2, y - r * 2.4, x + w2, y - r * 0.9)
        d.line([(x, y), (x, y - r * 0.9)], fill=ink, width=page.u(0.0015))
        d.rounded_rectangle(b, radius=r * 0.3, fill=ink)
        d.text((x, b[3] - (b[3] - b[1]) * 0.28), lbl, font=tf, fill=halo, anchor="ms")
        boxes.append(b)

    # Start and finish.
    style_m = marks.get("markers", "ring")
    if style_m == "flag":
        def flag(x, y, colour, chequer=False):
            pole = r * 3.2
            d.line([(x, y), (x, y - pole)], fill=ink, width=page.u(0.0022))
            fw, fh = r * 2.0, r * 1.3
            if chequer:
                n = 4
                for i in range(n):
                    for j in range(3):
                        c = ink if (i + j) % 2 == 0 else halo
                        d.rectangle([x + fw * i / n, y - pole + fh * j / 3,
                                     x + fw * (i + 1) / n, y - pole + fh * (j + 1) / 3], fill=c)
            else:
                d.polygon([(x, y - pole), (x + fw, y - pole + fh / 2), (x, y - pole + fh)], fill=colour)
            d.ellipse([x - r * 0.3, y - r * 0.3, x + r * 0.3, y + r * 0.3], fill=ink)
        flag(sx, sy, red)
        if not loop:
            flag(fx, fy, red, chequer=True)
    elif style_m == "chequered":
        d.ellipse([sx - r, sy - r, sx + r, sy + r], fill=halo, outline=red, width=page.u(0.0042))
        # Chequered finish banner laid across the line.
        n, cw = 6, r * 0.55
        x0, y0 = fx - n * cw / 2, fy - cw
        d.rectangle([x0 - 2, y0 - 2, x0 + n * cw + 2, y0 + 2 * cw + 2], fill=halo)
        for i in range(n):
            for j in range(2):
                d.rectangle([x0 + i * cw, y0 + j * cw, x0 + (i + 1) * cw, y0 + (j + 1) * cw],
                            fill=ink if (i + j) % 2 == 0 else halo)
    else:
        if not loop:
            d.ellipse([fx - r * 0.85, fy - r * 0.85, fx + r * 0.85, fy + r * 0.85], fill=red,
                      outline=halo, width=page.u(0.0025))
        d.ellipse([sx - r, sy - r, sx + r, sy + r], fill=halo, outline=red, width=page.u(0.0042))

    lf = font("Inter-SemiBold.otf", page.u(0.0135))

    def label(x, y, txt, above=True):
        dy = -r * 1.9 if above else r * 2.6
        if style_m == "flag" and above:
            dy -= r * 2.6
        d.text((x, y + dy), txt, font=lf, fill=ink, anchor="ms", stroke_width=sw, stroke_fill=halo)

    if not marks.get("labels", True):
        return
    label(sx, sy, height(ele[0]), above=False)
    tx, ty = at(marks["px_summit"])
    i = marks.get("summit_index", int(np.argmax(ele)))
    if np.hypot(tx - sx, ty - sy) > r * 6:
        d.polygon([(tx, ty - r * 0.9), (tx - r * 0.55, ty + r * 0.1), (tx + r * 0.55, ty + r * 0.1)],
                  fill=ink)
        label(tx, ty - r * 0.6, height(ele[i]))
    if not loop and np.hypot(fx - tx, fy - ty) > r * 6:
        label(fx, fy, height(ele[-1]), above=style_m != "flag")


def bloom(art: Image.Image, route_hex: str, strength: float) -> Image.Image:
    """Neon glow: blur the pixels that are the route's colour and add them back (screen blend)."""
    from PIL import ImageFilter
    a = np.asarray(art).astype(np.float32) / 255
    rgb = a[..., :3]
    target = np.array(hex_rgb(route_hex))
    dist = np.linalg.norm(rgb - target, axis=-1)
    sat = rgb.max(-1) - rgb.min(-1)
    mask = np.clip(1 - dist / 0.45, 0, 1) * np.clip(sat / 0.4, 0, 1)
    src = Image.fromarray((rgb * mask[..., None] * 255).astype(np.uint8))
    w = art.width
    glow = np.zeros_like(rgb)
    for r, k in ((w * 0.004, 0.9), (w * 0.012, 0.7), (w * 0.03, 0.45)):
        glow += np.asarray(src.filter(ImageFilter.GaussianBlur(r))).astype(np.float32) / 255 * k
    glow *= strength
    out = 1 - (1 - rgb) * (1 - np.clip(glow, 0, 1))
    res = np.concatenate([out, a[..., 3:]], -1)
    return Image.fromarray((np.clip(res, 0, 1) * 255).astype(np.uint8), "RGBA")


def feather(art: Image.Image, frac: float = 0.03) -> Image.Image:
    """Fade the render's alpha to zero at its edges so floor shadows never end in a hard line."""
    w, h = art.size
    f = max(2, round(min(w, h) * frac))
    ramp_x = np.clip(np.minimum(np.arange(w), np.arange(w)[::-1]) / f, 0, 1)
    ramp_y = np.clip(np.minimum(np.arange(h), np.arange(h)[::-1]) / f, 0, 1)
    mask = np.outer(ramp_y, ramp_x)
    mask = mask * mask * (3 - 2 * mask)  # smoothstep
    a = np.asarray(art)[..., 3].astype(np.float32) * mask
    out = art.copy()
    out.putalpha(Image.fromarray(a.round().astype(np.uint8)))
    return out


def _profile(img: Image.Image, box, dist, ele, colour, bg):
    x, y, w, h = box
    # Draw at 3x then downsample for clean anti-aliasing.
    k = 3
    layer = Image.new("RGBA", (w * k, h * k), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    lo, hi = float(ele.min()), float(ele.max())
    span = max(hi - lo, 1.0)
    floor = lo - span * 0.15
    xs = (dist - dist[0]) / max(dist[-1] - dist[0], 1) * (w * k - 1)
    ys = (1 - (ele - floor) / (hi - floor)) * (h * k - 1)
    pts = list(zip(xs.tolist(), ys.tolist()))
    d.polygon(pts + [(w * k - 1, h * k - 1), (0, h * k - 1)], fill=colour + (46,))
    d.line(pts, fill=colour + (255,), width=max(2, round(h * k * 0.018)), joint="curve")
    layer = layer.resize((w, h), Image.LANCZOS)
    img.paste(layer, (x, y), layer)
    # Hairline baseline.
    ImageDraw.Draw(img).line([(x, y + h), (x + w, y + h)], fill=colour, width=max(1, round(h * 0.006)))


def export_sizes(master: Image.Image, out_dir: Path, stem: str, sizes: list[str]) -> list[Path]:
    """Scale the master down to each A-size at 300 dpi."""
    out = []
    for name in sizes:
        wpx, hpx = A_SIZES_PX[name]
        im = master if master.size == (wpx, hpx) else master.resize((wpx, hpx), Image.LANCZOS)
        p = out_dir / f"{stem}_{name}_300dpi.png"
        im.save(p, dpi=(DPI, DPI), optimize=False)
        out.append(p)
    return out
