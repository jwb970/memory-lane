"""The colour texture laid over the terrain: elevation tint plus contour lines.

Done in numpy rather than in Blender shader nodes so line widths stay even
on any slope, and so the browser preview (three.js) can reuse the same image.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import zoom

from .styles import Style, hex_rgb

NICE_INTERVALS = (2, 5, 10, 20, 25, 50, 100, 200, 250, 500)


def contour_interval(relief_m: float, target_lines: int = 22) -> float:
    raw = max(relief_m, 1.0) / target_lines
    return float(min(NICE_INTERVALS, key=lambda i: abs(np.log(i / raw))))


def ramp(t: np.ndarray, stops) -> np.ndarray:
    pos = np.array([p for p, _ in stops])
    cols = np.array([hex_rgb(c) for _, c in stops])
    return np.stack([np.interp(t, pos, cols[:, k]) for k in range(3)], axis=-1)


def build_texture(z: np.ndarray, style: Style, width_px: int, cell_m: float | None = None) -> np.ndarray:
    """RGB float image [rows, cols, 3], row 0 = south edge (matches grid order)."""
    f = max(1.0, width_px / z.shape[1])
    zz = zoom(z, f, order=3) if f > 1.01 else z.astype(np.float32)

    land = zz > 0.5
    lo = float(zz[land].min()) if land.any() else 0.0
    hi = float(zz.max())
    t = np.clip((zz - lo) / max(hi - lo, 1.0), 0, 1)
    rgb = ramp(t, style.terrain)
    rgb[~land] = hex_rgb(style.water)

    # Steep ground takes the slope colour, so mountainsides read against valleys.
    if cell_m and style.slope_tint:
        gy_, gx_ = np.gradient(zz, cell_m / f)
        steep = np.clip(np.hypot(gx_, gy_) / 0.9, 0, 1) ** 0.8
        st = np.array(hex_rgb(style.slope_tint))
        rgb = rgb * (1 - steep[..., None] * 0.55) + st * steep[..., None] * 0.55

    # Contours: distance (in pixels) from each pixel to the nearest contour level.
    interval = style.contour_every_m or contour_interval(hi - lo)
    gy, gx = np.gradient(zz)
    g = np.hypot(gx, gy) + 1e-6
    line_px = max(0.6, zz.shape[1] / 3200)
    cc = hex_rgb(style.contour)
    for every, width, alpha in ((1, line_px, style.contour_alpha),
                                (5, line_px * 1.8, style.contour_alpha * 1.5)):
        step = interval * every
        r = np.mod(zz, step)
        d = np.minimum(r, step - r) / g
        a = np.clip(width / 2 + 0.5 - d, 0, 1) * min(alpha, 1.0)
        a[~land] = 0
        rgb = rgb * (1 - a[..., None]) + np.array(cc) * a[..., None]
    return rgb.astype(np.float32)
