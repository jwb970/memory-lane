"""Full-bleed landscape render: the camera sits low and looks up the climb,
the route is the hero, and far terrain fades into the paper.

Returns the pixel positions of key points so layout.py can draw crisp
markers and altitude labels on top.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

from .dem import Terrain
from .scene import _grid_mesh, _lin, _link, _mesh_from_arrays, _principled
from .styles import Style, hex_rgb
from .surface import build_texture

SPAN = 10.0  # scene units across the route's bounding box


@dataclass
class Shot:
    azimuth: float | None = None   # camera bearing from the route, degrees; None = look up the climb
    elevation: float = 30.0        # camera angle above horizontal
    lens_mm: float = 55.0
    exaggeration: float = 1.35
    margin: float = 0.10           # route keeps this far from the frame edge
    route_width: float = 0.005    # route tube radius as a fraction of frame width (approx)
    route_colour: str = "solid"    # solid | gradient (by steepness) | legs (swim / road / off-road)
    wall: float = 0.5              # height of the see-through wall rising off the route, 0 (none) to 1
    line: str = "tube"             # tube | textured (painted centre stripe) | flat (drawn on the map)


def climb_bearing(x, y, z) -> float:
    """Bearing (deg) from the lowest to the highest point of the route.
    The camera stands on the low side so the route climbs away from the viewer."""
    lo, hi = int(np.argmin(z)), int(np.argmax(z))
    dx, dy = x[hi] - x[lo], y[hi] - y[lo]
    if math.hypot(dx, dy) < 1e-6:
        return 0.0
    return math.degrees(math.atan2(dx, dy)) % 360


def gradient(dist: np.ndarray, ele: np.ndarray, window_m: float = 150.0) -> np.ndarray:
    """Smoothed slope (rise/run) along the route."""
    g = np.gradient(ele, dist, edge_order=1)
    n = max(1, int(window_m / max(np.median(np.diff(dist)), 1e-3)))
    k = np.ones(n) / n
    return np.convolve(np.pad(g, (n // 2, n - 1 - n // 2), mode="edge"), k, mode="valid")


def render_landscape(terrain: Terrain, route_xy: np.ndarray, route_dist: np.ndarray,
                     route_ele: np.ndarray, style: Style, out_png: Path,
                     size_px: tuple[int, int], *, shot: Shot = Shot(), samples: int = 64,
                     threads: int = 0, features=None, legs: np.ndarray | None = None,
                     points: list[tuple[float, float]] | None = None) -> dict:
    """points: extra map positions (local metres) to project into the picture for labels."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    rx, ry = route_xy[:, 0], route_xy[:, 1]
    span_m = max(np.ptp(rx), np.ptp(ry), 300.0)
    s = SPAN / span_m
    cx, cy = (rx.min() + rx.max()) / 2, (ry.min() + ry.max()) / 2
    z0 = float(np.percentile(terrain.z, 1))
    exag = shot.exaggeration

    def to_scene(x, y, z):
        return ((np.asarray(x) - cx) * s, (np.asarray(y) - cy) * s, (np.asarray(z) - z0) * s * exag)

    # Terrain.
    XX, YY = np.meshgrid(terrain.x, terrain.y)
    vx, vy, vz = to_scene(XX, YY, terrain.z)
    land = _grid_mesh("terrain", vx, vy, vz)
    tex = build_texture(terrain.z, style, int(min(8192, max(2048, size_px[0] * 1.6))),
                        cell_m=float(terrain.x[1] - terrain.x[0]))
    if features is not None:
        from .osm import paint
        tex = paint(tex, features, terrain, style)
    tex = _contact_shadow(tex, terrain, route_xy, width_m=span_m * 0.012)

    # Route geometry.
    rz = terrain.height_at(rx, ry)
    px, py, pz = to_scene(rx, ry, rz)
    pts = np.stack([px, py, pz], 1)

    # Camera direction: from the low end, looking up the climb.
    az = shot.azimuth if shot.azimuth is not None else (climb_bearing(rx, ry, rz) + 180) % 360
    cam_data = bpy.data.cameras.new("camera")
    cam_data.lens = shot.lens_mm
    cam_data.clip_end = 1000
    cam = bpy.data.objects.new("camera", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam

    r = scene.render
    r.engine = "CYCLES"
    r.resolution_x, r.resolution_y = size_px
    r.resolution_percentage = 100
    r.film_transparent = True
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGBA"
    if threads:
        r.threads_mode, r.threads = "FIXED", threads
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 4
    scene.view_settings.view_transform = "Standard"

    # Frame on the route (plus a little ground under it), not on the whole grid.
    frame_pts = [Vector(p) for p in pts[:: max(1, len(pts) // 400)]]
    # Short routes: keep at least ~1.6 km of country in view so the mountains read.
    min_span = 1600.0
    if span_m < min_span:
        h = min_span / 2
        for dx, dy in ((-h, -h), (h, -h), (-h, h), (h, h)):
            gx, gy = cx + dx, cy + dy
            gz = float(terrain.height_at(np.array([gx]), np.array([gy]))[0])
            frame_pts.append(Vector(np.array(to_scene(gx, gy, gz), dtype=float)))
    dist_cam = _frame(scene, cam, frame_pts, az, shot)

    # Route width tied to what the camera sees, so it reads the same on any route.
    view_w = dist_cam * 36 / shot.lens_mm
    radius = shot.route_width * view_w
    pts = _chaikin(pts, 2)
    # Float the tube a touch above the ground so its own shadow shows beneath it.
    pts[:, 2] += radius * 1.15
    grade = gradient(route_dist, route_ele)
    if legs is not None:
        legs = np.asarray(legs)
    n_new = len(pts)
    src_idx = np.linspace(0, len(route_dist) - 1, n_new)
    grade = np.interp(src_idx, np.arange(len(grade)), grade)
    if legs is not None:
        legs = legs[np.round(src_idx).astype(int)]
    if shot.route_colour == "gradient":
        colours = _grade_colours(grade, style)
    elif shot.route_colour == "legs" and legs is not None:
        pal = np.array([_lin(hex_rgb(c)) for c in (style.leg_swim, style.leg_road, style.leg_offroad)])
        colours = pal[legs]
    else:
        colours = np.repeat(np.array(_lin(hex_rgb(style.route)))[None, :], n_new, 0)
    if shot.line == "flat":
        # Classic map line: painted onto the ground texture, with a dark edge.
        tex = _paint_line(tex, terrain, route_xy, colours_srgb(colours), width_m=2.2 * radius / s,
                          edge=style.outline or _darken(style.route, 0.45))
    else:
        tube = _link("route", _tube_mesh(pts, radius, colours))
        tube.data.materials.append(_vertex_colour_material(style))
        if shot.wall > 0:
            wall_h = view_w * (0.006 + 0.03 * shot.wall)
            wall = _link("route_wall", _wall_mesh(pts, wall_h, colours))
            wall.data.materials.append(_wall_material())
        halo = _link("route_halo", _tube_mesh(pts, radius * 1.12, None))
        halo.data.materials.append(_halo_material(style))
        if shot.line == "textured":
            stripe_pts = pts + np.array([0, 0, radius * 0.78])
            stripe = _link("route_stripe", _tube_mesh(stripe_pts, radius * 0.3, None, with_s=True))
            stripe.data.materials.append(_stripe_material(dash=radius * 5))

    # Terrain fades to transparent with distance, so its far edge melts into the paper.
    near = dist_cam * 0.95
    far = dist_cam * 2.1
    land.data.materials.append(_terrain_material(tex, near, far))

    _lights(scene, style, az)

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    r.filepath = str(out_png)
    bpy.ops.render.render(write_still=True)

    # Where key points land in the picture (pixels from top-left).
    def pix(i):
        p = world_to_camera_view(scene, cam, Vector(pts[i]))
        return [float(p.x * r.resolution_x), float((1 - p.y) * r.resolution_y)]

    # Key points by position along the (smoothed, denser) tube.
    def along(i_old: int) -> int:
        return int(round(i_old * (len(pts) - 1) / max(len(route_ele) - 1, 1)))
    top_old = int(np.argmax(route_ele))
    top = along(top_old)
    loop = bool(np.hypot(rx[0] - rx[-1], ry[0] - ry[-1]) < 150)

    # Extra label points: pixel position, and whether a hill hides them.
    depsgraph = bpy.context.evaluated_depsgraph_get()
    projected = []
    for (qx, qy) in points or []:
        qz = float(terrain.height_at(np.array([qx]), np.array([qy]))[0])
        wp = Vector(np.array(to_scene(qx, qy, qz), dtype=float)) + Vector((0, 0, radius * 2))
        cv = world_to_camera_view(scene, cam, wp)
        inside = 0.02 < cv.x < 0.98 and 0.03 < cv.y < 0.97 and cv.z > 0
        ray = wp - cam.location
        hit, loc, *_ = scene.ray_cast(depsgraph, cam.location, ray.normalized(), distance=ray.length)
        hidden = bool(hit and (loc - cam.location).length < ray.length - radius * 4)
        # Far away = faded out by the distance fog: don't label what can't be seen.
        far_away = ray.length > dist_cam * 1.7
        projected.append([float(cv.x * r.resolution_x), float((1 - cv.y) * r.resolution_y),
                          bool(inside and not hidden and not far_away)])
    return {"loop": loop, "exaggeration": exag, "azimuth": round(az, 1), "render_px": [r.resolution_x, r.resolution_y],
            "px_start": pix(0), "px_finish": pix(len(pts) - 1), "px_summit": pix(top),
            "summit_index": top_old, "points_px": projected}


# ---------------------------------------------------------------------------

def _frame(scene, cam, pts, az_deg, shot: Shot) -> float:
    target = sum(pts, Vector()) / len(pts)
    az, el = math.radians(az_deg), math.radians(shot.elevation)
    direction = Vector((math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)))
    rx, ry = scene.render.resolution_x, scene.render.resolution_y
    big = max(rx, ry)
    dist = SPAN * 2.5
    cam.data.shift_x = cam.data.shift_y = 0.0
    m = shot.margin
    for _ in range(50):
        cam.location = target + direction * dist
        cam.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()
        uv = [world_to_camera_view(scene, cam, p) for p in pts]
        u0, u1 = min(p.x for p in uv), max(p.x for p in uv)
        v0, v1 = min(p.y for p in uv), max(p.y for p in uv)
        cam.data.shift_x += ((u0 + u1) / 2 - 0.5) * rx / big
        cam.data.shift_y += ((v0 + v1) / 2 - 0.5) * ry / big
        fill = max((u1 - u0) / (1 - 2 * m), (v1 - v0) / (1 - 2 * m))
        if abs(fill - 1) < 1e-3:
            break
        dist *= fill ** 0.9
    return dist


def _grade_colours(grade: np.ndarray, style: Style) -> np.ndarray:
    """Pale on the flat, deep on the steep (climbs only; descents stay pale)."""
    t = np.clip(grade / 0.14, 0, 1) ** 0.8
    a = np.array(_lin(hex_rgb(style.route_flat)))
    b = np.array(_lin(hex_rgb(style.route)))
    return a[None, :] * (1 - t[:, None]) + b[None, :] * t[:, None]


def _chaikin(pts: np.ndarray, rounds: int) -> np.ndarray:
    """Corner-cutting: rounds off GPS kinks so the tube bends smoothly."""
    for _ in range(rounds):
        q = 0.75 * pts[:-1] + 0.25 * pts[1:]
        r = 0.25 * pts[:-1] + 0.75 * pts[1:]
        mid = np.empty((2 * len(q), 3))
        mid[0::2], mid[1::2] = q, r
        pts = np.vstack([pts[:1], mid, pts[-1:]])
    return pts


def _tube_mesh(pts: np.ndarray, radius: float, colours: np.ndarray | None, sides: int = 16,
               with_s: bool = False):
    """A round tube along pts (parallel-transport frames), with optional per-point colour."""
    n = len(pts)
    tang = np.gradient(pts, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-12
    normal = np.cross(tang[0], [0, 0, 1.0])
    if np.linalg.norm(normal) < 1e-6:
        normal = np.array([1.0, 0, 0])
    normal /= np.linalg.norm(normal)
    N = np.empty_like(pts)
    for i in range(n):
        normal = normal - tang[i] * np.dot(normal, tang[i])
        normal /= np.linalg.norm(normal) + 1e-12
        N[i] = normal
    B = np.cross(tang, N)
    ang = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    ring = (np.cos(ang)[None, :, None] * N[:, None, :] + np.sin(ang)[None, :, None] * B[:, None, :])
    verts = (pts[:, None, :] + radius * ring).reshape(-1, 3)
    # End caps: one centre vertex at each end.
    verts = np.concatenate([verts, pts[[0, -1]]]).astype(np.float32)
    idx = np.arange(n * sides).reshape(n, sides)
    a = idx[:-1]
    b = np.roll(idx[:-1], -1, axis=1)
    c = np.roll(idx[1:], -1, axis=1)
    d = idx[1:]
    quads = np.stack([a.ravel(), b.ravel(), c.ravel(), d.ravel()], 1)
    c0, c1 = n * sides, n * sides + 1
    caps = [list(idx[0][::-1]), list(idx[-1])]
    me = _mesh_from_arrays("tube", verts, quads, extra_faces=caps)
    del c0, c1
    me.shade_smooth()
    if with_s:
        seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        sv = np.concatenate([np.repeat(seg, sides), seg[[0, -1]]]).astype(np.float32)
        a = me.attributes.new("s", "FLOAT", "POINT")
        a.data.foreach_set("value", sv)
    if colours is not None:
        col = np.concatenate([np.repeat(colours, sides, 0), colours[[0, -1]]])
        attr = me.color_attributes.new("grade", "FLOAT_COLOR", "POINT")
        rgba = np.concatenate([col, np.ones((len(col), 1))], 1).astype(np.float32)
        attr.data.foreach_set("color", rgba.ravel())
    return me


def _contact_shadow(rgb: np.ndarray, terrain: Terrain, route_xy: np.ndarray, width_m: float) -> np.ndarray:
    """A soft dark band painted on the ground under the route, so the line sits on the land."""
    from PIL import Image, ImageDraw, ImageFilter
    from .osm import Raster
    h, w, _ = rgb.shape
    ras = Raster(terrain, w)
    ras.h = h
    im = Image.new("L", (w, h), 0)
    ImageDraw.Draw(im).line(ras.px(route_xy), fill=255, width=ras.width(float(width_m), 2), joint="curve")
    im = im.filter(ImageFilter.GaussianBlur(float(max(1.0, float(width_m) / float(ras.m_per_px) * 0.6))))
    a = (np.asarray(im, dtype=np.float32) / 255)[::-1] * 0.35
    return (rgb * (1 - a[..., None])).astype(np.float32)


def _wall_mesh(pts: np.ndarray, height: float, colours: np.ndarray):
    """A vertical sheet standing on the route; attribute `t` runs 0 at the ground to 1 at the top."""
    n = len(pts)
    top = pts + np.array([0, 0, height])
    verts = np.concatenate([pts, top]).astype(np.float32)
    i = np.arange(n - 1)
    quads = np.stack([i, i + 1, i + 1 + n, i + n], 1)
    me = _mesh_from_arrays("wall", verts, quads)
    t = me.attributes.new("t", "FLOAT", "POINT")
    t.data.foreach_set("value", np.r_[np.zeros(n), np.ones(n)].astype(np.float32))
    col = me.color_attributes.new("grade", "FLOAT_COLOR", "POINT")
    rgba = np.concatenate([np.vstack([colours, colours]), np.ones((2 * n, 1))], 1).astype(np.float32)
    col.data.foreach_set("color", rgba.ravel())
    return me


def _wall_material():
    """Solid route colour at the ground, paler and see-through towards the top (like the designer)."""
    mat = bpy.data.materials.new("wall")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    col = nt.nodes.new("ShaderNodeAttribute")
    col.attribute_name = "grade"
    t = nt.nodes.new("ShaderNodeAttribute")
    t.attribute_name = "t"
    pale = nt.nodes.new("ShaderNodeMix")
    pale.data_type = "RGBA"
    nt.links.new(t.outputs["Fac"], pale.inputs["Factor"])
    nt.links.new(col.outputs["Color"], pale.inputs["A"])
    pale.inputs["B"].default_value = (1, 1, 1, 1)
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = 1.0
    nt.links.new(pale.outputs["Result"], em.inputs["Color"])
    # Opacity: 0.85 at the ground falling to 0 at the top.
    alpha = nt.nodes.new("ShaderNodeMapRange")
    alpha.inputs["To Min"].default_value = 0.85
    alpha.inputs["To Max"].default_value = 0.0
    nt.links.new(t.outputs["Fac"], alpha.inputs["Value"])
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(alpha.outputs["Result"], mix.inputs["Fac"])
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return mat


def _vertex_colour_material(style: Style):
    mat = bpy.data.materials.new("route")
    p = _principled(mat)
    nt = mat.node_tree
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_name = "grade"
    nt.links.new(at.outputs["Color"], p.inputs["Base Color"])
    nt.links.new(at.outputs["Color"], p.inputs["Emission Color"])
    p.inputs["Emission Strength"].default_value = style.route_glow
    # Glossy enamel: a soft specular streak along the top gives the tube its roundness.
    p.inputs["Roughness"].default_value = 0.28
    p.inputs["Coat Weight"].default_value = 0.6
    p.inputs["Coat Roughness"].default_value = 0.12
    return mat


def colours_srgb(lin: np.ndarray) -> np.ndarray:
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(np.clip(lin, 0, None), 1 / 2.4) - 0.055)


def _paint_line(rgb, terrain, route_xy, colours, width_m, edge):
    """Draw the route on the ground texture (row 0 = south), coloured per point, with an edge."""
    from PIL import Image, ImageDraw
    from .osm import Raster
    h, w, _ = rgb.shape
    ras = Raster(terrain, w)
    ras.h = h
    # colours has one row per smoothed tube point; map back to route points.
    idx = np.linspace(0, len(colours) - 1, len(route_xy)).round().astype(int)
    cols = colours[idx]
    pts = ras.px(route_xy)
    wpx = ras.width(width_m, 2)
    img = Image.fromarray((np.clip(rgb[::-1], 0, 1) * 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    e = tuple(round(c * 255) for c in hex_rgb(edge))
    d.line(pts, fill=e, width=round(wpx * 1.45), joint="curve")
    # Runs of the same colour as one polyline, so joints stay round.
    key = [tuple(np.round(c, 3)) for c in cols]
    start = 0
    for i in range(1, len(pts) + 1):
        if i == len(pts) or key[i] != key[start]:
            seg = pts[max(0, start - 1):i]
            if len(seg) >= 2:
                c = tuple(int(round(v * 255)) for v in cols[start])
                d.line(seg, fill=c, width=wpx, joint="curve")
            start = i
    return (np.asarray(img, dtype=np.float32) / 255)[::-1].copy()


def _stripe_material(dash: float):
    """White painted dashes along the line (like a road's centre line)."""
    mat = bpy.data.materials.new("stripe")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_name = "s"
    div = nt.nodes.new("ShaderNodeMath")
    div.operation = "DIVIDE"
    div.inputs[1].default_value = dash
    fr = nt.nodes.new("ShaderNodeMath")
    fr.operation = "FRACT"
    gt = nt.nodes.new("ShaderNodeMath")
    gt.operation = "GREATER_THAN"
    gt.inputs[1].default_value = 0.45
    nt.links.new(at.outputs["Fac"], div.inputs[0])
    nt.links.new(div.outputs[0], fr.inputs[0])
    nt.links.new(fr.outputs[0], gt.inputs[0])
    pb = nt.nodes.new("ShaderNodeBsdfPrincipled")
    pb.inputs["Base Color"].default_value = (0.95, 0.93, 0.88, 1)
    pb.inputs["Roughness"].default_value = 0.6
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(gt.outputs[0], mix.inputs["Fac"])
    nt.links.new(pb.outputs[0], mix.inputs[1])
    nt.links.new(tr.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return mat


def _darken(hex_colour: str, k: float) -> str:
    r, g, b = hex_rgb(hex_colour)
    return "#%02x%02x%02x" % tuple(round(c * 255 * k) for c in (r, g, b))


def _halo_material(style: Style):
    """Shows only the far half of a fat tube: reads as an outline behind the route."""
    mat = bpy.data.materials.new("halo")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*_lin(hex_rgb(style.outline or _darken(style.route, 0.45))), 1)
    em.inputs["Strength"].default_value = 1.0
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(geo.outputs["Backfacing"], mix.inputs["Fac"])
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return mat


def _terrain_material(rgb: np.ndarray, near: float, far: float):
    h, w, _ = rgb.shape
    img = bpy.data.images.new("terrain_colour", width=w, height=h, alpha=False, float_buffer=True)
    img.colorspace_settings.name = "Linear Rec.709"
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    img.pixels.foreach_set(np.concatenate([lin, np.ones((h, w, 1), np.float32)], 2).ravel())
    img.pack()

    mat = bpy.data.materials.new("terrain")
    p = _principled(mat)
    p.inputs["Roughness"].default_value = 0.95
    nt = mat.node_tree
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.interpolation = "Cubic"
    tex.extension = "EXTEND"
    nt.links.new(tex.outputs["Color"], p.inputs["Base Color"])

    camd = nt.nodes.new("ShaderNodeCameraData")
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = near
    mr.inputs["From Max"].default_value = far
    mr.interpolation_type = "SMOOTHERSTEP"
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    out = nt.nodes["Material Output"]
    nt.links.new(camd.outputs["View Distance"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], mix.inputs["Fac"])
    nt.links.new(p.outputs[0], mix.inputs[1])
    nt.links.new(tr.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return mat


def _lights(scene, style: Style, cam_az: float):
    light_az = math.radians(cam_az + 120)
    for nm, az_off, elev, k, shadow in (("sun", 0, style.sun_elevation, 1.0, True),
                                         ("fill", 180, 40, 0.30, False),
                                         ("top", 0, 89, 0.2, False)):
        a2, e2 = light_az + math.radians(az_off), math.radians(elev)
        d = Vector((math.sin(a2) * math.cos(e2), math.cos(a2) * math.cos(e2), math.sin(e2)))
        ld = bpy.data.lights.new(nm, "SUN")
        ld.energy = style.sun_strength * k
        ld.angle = math.radians(3)
        ld.use_shadow = shadow
        ob = bpy.data.objects.new(nm, ld)
        ob.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(ob)
    world = bpy.data.worlds.new("world")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = style.world_strength * 0.5
    scene.world = world
