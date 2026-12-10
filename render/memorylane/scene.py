"""Build and render the 3D terrain block with Blender (bpy), headless.

Scene units: the longest side of the terrain block is 10 units.
Axes: +X east, +Y north, +Z up.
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
from .styles import Style, hex_rgb
from .surface import build_texture

BLOCK_SIZE = 10.0


@dataclass
class View:
    azimuth: float = 180.0      # where the camera stands, degrees clockwise from north (180 = south)
    elevation: float = 38.0     # camera angle above the horizon, degrees
    lens_mm: float = 60.0
    exaggeration: float | None = None  # vertical; None = automatic
    margin: float = 0.045       # empty border inside the render, as a fraction


def auto_exaggeration(terrain: Terrain) -> float:
    """Flat ground gets lifted more, big mountains less, so every print has shape."""
    relief = float(np.percentile(terrain.z, 99.5) - np.percentile(terrain.z, 0.5))
    extent = max(terrain.width_m, terrain.height_m)
    ratio = relief / extent  # e.g. 0.08 for a lakeland fell round
    return float(np.clip(0.11 / max(ratio, 1e-3), 1.3, 4.0))


def render(terrain: Terrain, route_xy: np.ndarray, style: Style, out_png: Path,
           size_px: tuple[int, int], *, view: View = View(), samples: int = 64,
           threads: int = 0) -> dict:
    """Render the block to a transparent PNG (shadow kept in alpha). Returns scene facts."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    exag = view.exaggeration or auto_exaggeration(terrain)
    s = BLOCK_SIZE / max(terrain.width_m, terrain.height_m)
    cx = (terrain.x[0] + terrain.x[-1]) / 2
    cy = (terrain.y[0] + terrain.y[-1]) / 2
    z_floor = float(terrain.z.min())
    base = 0.035 * BLOCK_SIZE + 0.02 * BLOCK_SIZE  # thickness of the block under the lowest point

    def to_scene(x, y, z):
        return ((np.asarray(x) - cx) * s, (np.asarray(y) - cy) * s,
                (np.asarray(z) - z_floor) * s * exag + base)

    # --- terrain surface -------------------------------------------------
    XX, YY = np.meshgrid(terrain.x, terrain.y)
    vx, vy, vz = to_scene(XX, YY, terrain.z)
    top = _grid_mesh("terrain", vx, vy, vz)
    tex_w = int(min(8192, max(1024, size_px[0] * 1.1)))
    tex = build_texture(terrain.z, style, tex_w)
    top.data.materials.append(_texture_material(tex))

    # --- block sides -----------------------------------------------------
    sides = _skirt("sides", vx, vy, vz)
    sides.data.materials.append(_flat_material("sides", style.sides, rough=0.85))

    # --- route -----------------------------------------------------------
    rx, ry = route_xy[:, 0], route_xy[:, 1]
    rz = terrain.height_at(rx, ry)
    px, py, pz = to_scene(rx, ry, rz)
    radius = 0.0030 * BLOCK_SIZE
    route = _tube("route", np.stack([px, py, pz + radius * 0.55], 1), radius)
    route.data.materials.append(_route_material(style))

    is_loop = np.hypot(rx[0] - rx[-1], ry[0] - ry[-1]) < 150
    mk = radius * 2.6
    _marker("start", (px[0], py[0], pz[0] + mk * 0.6), mk, style.start)
    if not is_loop:
        _marker("finish", (px[-1], py[-1], pz[-1] + mk * 0.6), mk, style.finish)

    # --- ground shadow, lights, world -----------------------------------
    bpy.ops.mesh.primitive_plane_add(size=BLOCK_SIZE * 8, location=(0, 0, 0))
    ground = bpy.context.object
    ground.name = "shadow_catcher"
    ground.is_shadow_catcher = True

    light_az = math.radians(view.azimuth + 135)  # upper-left of the picture
    el = math.radians(style.sun_elevation)
    to_sun = Vector((math.sin(light_az) * math.cos(el), math.cos(light_az) * math.cos(el), math.sin(el)))
    sun_data = bpy.data.lights.new("sun", "SUN")
    sun_data.energy = style.sun_strength
    sun_data.angle = math.radians(4.0)
    sun = bpy.data.objects.new("sun", sun_data)
    sun.rotation_euler = (-to_sun).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(sun)
    # Shadowless fill lights stand in for most of the sky light: a bright
    # world would also grey the whole shadow-catcher floor.
    for nm, az_off, elev, k in (("fill", 180.0, 35.0, 0.28), ("top", 0.0, 89.0, 0.30)):
        a2, e2 = light_az + math.radians(az_off), math.radians(elev)
        d2 = Vector((math.sin(a2) * math.cos(e2), math.cos(a2) * math.cos(e2), math.sin(e2)))
        ld = bpy.data.lights.new(nm, "SUN")
        ld.energy = style.sun_strength * k
        ld.use_shadow = False
        lo = bpy.data.objects.new(nm, ld)
        lo.rotation_euler = (-d2).to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(lo)

    world = bpy.data.worlds.new("world")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (*_lin(hex_rgb("#FFFFFF")), 1)
    bg.inputs["Strength"].default_value = style.world_strength * 0.35
    scene.world = world

    # --- camera ----------------------------------------------------------
    cam_data = bpy.data.cameras.new("camera")
    cam_data.lens = view.lens_mm
    cam_data.sensor_fit = "AUTO"
    cam = bpy.data.objects.new("camera", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam

    # --- render settings -------------------------------------------------
    r = scene.render
    r.engine = "CYCLES"
    r.resolution_x, r.resolution_y = size_px
    r.resolution_percentage = 100
    r.film_transparent = True
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGBA"
    r.image_settings.color_depth = "8"
    if threads:
        r.threads_mode = "FIXED"
        r.threads = threads
    cy_ = scene.cycles
    cy_.device = "CPU"
    cy_.samples = samples
    cy_.use_adaptive_sampling = True
    cy_.use_denoising = True
    cy_.max_bounces = 4
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"

    corners = _block_corners(vx, vy, vz)
    w_used, h_used = _frame_camera(scene, cam, corners, view)
    # Trim empty space above and below a wide block, then fit again.
    want_h = round(h_used * size_px[1] + 2 * view.margin * size_px[0])
    if want_h < size_px[1] * 0.97:
        r.resolution_y = want_h
        _frame_camera(scene, cam, corners, view)

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    r.filepath = str(out_png)
    bpy.ops.render.render(write_still=True)
    return {"exaggeration": round(exag, 2), "render_px": [r.resolution_x, r.resolution_y],
            "texture_px": tex.shape[1]}


# ---------------------------------------------------------------------------
# geometry helpers

def _grid_mesh(name: str, vx, vy, vz):
    ny, nx = vx.shape
    verts = np.stack([vx.ravel(), vy.ravel(), vz.ravel()], 1).astype(np.float32)
    idx = np.arange(nx * ny).reshape(ny, nx)
    a = idx[:-1, :-1].ravel()
    b = idx[:-1, 1:].ravel()
    c = idx[1:, 1:].ravel()
    d = idx[1:, :-1].ravel()
    quads = np.stack([a, b, c, d], 1)
    me = _mesh_from_arrays(name, verts, quads)
    # UVs straight from grid position.
    u = (np.arange(nx) / (nx - 1))[None, :].repeat(ny, 0).ravel()
    v = (np.arange(ny) / (ny - 1))[:, None].repeat(nx, 1).ravel()
    uv = me.uv_layers.new(name="UVMap")
    loop_vert = quads.ravel()
    uv.data.foreach_set("uv", np.stack([u[loop_vert], v[loop_vert]], 1).ravel().astype(np.float32))
    me.shade_smooth()
    return _link(name, me)


def _skirt(name: str, vx, vy, vz):
    # Walk the border anticlockwise and drop a wall from each edge to z=0.
    ring = np.concatenate([
        np.stack([np.zeros(vx.shape[1], int), np.arange(vx.shape[1])], 1),               # south row
        np.stack([np.arange(1, vx.shape[0]), np.full(vx.shape[0] - 1, vx.shape[1] - 1)], 1),  # east col
        np.stack([np.full(vx.shape[1] - 1, vx.shape[0] - 1), np.arange(vx.shape[1] - 2, -1, -1)], 1),  # north
        np.stack([np.arange(vx.shape[0] - 2, 0, -1), np.zeros(vx.shape[0] - 2, int)], 1),  # west
    ])
    tx, ty, tz = vx[ring[:, 0], ring[:, 1]], vy[ring[:, 0], ring[:, 1]], vz[ring[:, 0], ring[:, 1]]
    n = len(ring)
    verts = np.concatenate([np.stack([tx, ty, tz], 1), np.stack([tx, ty, np.zeros(n)], 1)]).astype(np.float32)
    i = np.arange(n)
    j = (i + 1) % n
    quads = np.stack([i + n, j + n, j, i], 1)
    walls = np.array([list(range(2 * n - 1, n - 1, -1))])  # bottom face
    me = _mesh_from_arrays(name, verts, quads, extra_faces=walls)
    return _link(name, me)


def _mesh_from_arrays(name, verts, quads, extra_faces=None):
    me = bpy.data.meshes.new(name)
    faces = [quads]
    loops = [quads.ravel()]
    sizes = [np.full(len(quads), 4)]
    if extra_faces is not None:
        for f in extra_faces:
            loops.append(np.asarray(f))
            sizes.append(np.array([len(f)]))
    loops = np.concatenate(loops).astype(np.int32)
    sizes = np.concatenate(sizes).astype(np.int32)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int32)
    me.vertices.add(len(verts))
    me.vertices.foreach_set("co", verts.ravel())
    me.loops.add(len(loops))
    me.loops.foreach_set("vertex_index", loops)
    me.polygons.add(len(sizes))
    me.polygons.foreach_set("loop_start", starts)
    me.update(calc_edges=True)
    me.validate(clean_customdata=False)
    del faces
    return me


def _tube(name: str, pts: np.ndarray, radius: float):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_mode = "ROUND"
    cu.bevel_depth = radius
    cu.bevel_resolution = 4
    cu.use_fill_caps = True
    sp = cu.splines.new("POLY")
    sp.points.add(len(pts) - 1)
    co = np.concatenate([pts, np.ones((len(pts), 1))], 1).astype(np.float32)
    sp.points.foreach_set("co", co.ravel())
    return _link(name, cu)


def _marker(name, loc, r, colour):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=loc, segments=32, ring_count=16)
    ob = bpy.context.object
    ob.name = name
    ob.data.shade_smooth()
    ob.data.materials.append(_flat_material(name, colour, rough=0.4, emission=0.3))
    return ob


def _link(name, data):
    ob = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def _block_corners(vx, vy, vz):
    zmax = float(vz.max())
    pts = []
    for x in (vx.min(), vx.max()):
        for y in (vy.min(), vy.max()):
            for z in (0.0, zmax):
                pts.append(Vector((float(x), float(y), z)))
    return pts


def _frame_camera(scene, cam, corners, view: View):
    """Point the camera at the block and fit it inside the frame with a margin."""
    target = sum(corners, Vector()) / len(corners)
    az, el = math.radians(view.azimuth), math.radians(view.elevation)
    direction = Vector((math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)))
    dist = BLOCK_SIZE * 3
    cam.data.shift_x = cam.data.shift_y = 0.0
    rx, ry = scene.render.resolution_x, scene.render.resolution_y
    big = max(rx, ry)
    m = view.margin
    for _ in range(40):
        cam.location = target + direction * dist
        cam.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()
        uv = [world_to_camera_view(scene, cam, c) for c in corners]
        us = [p.x for p in uv]
        vs = [p.y for p in uv]
        u0, u1, v0, v1 = min(us), max(us), min(vs), max(vs)
        # Recentre with lens shift (keeps perspective), then rescale by distance.
        cam.data.shift_x += ((u0 + u1) / 2 - 0.5) * rx / big
        cam.data.shift_y += ((v0 + v1) / 2 - 0.5) * ry / big
        fill = max((u1 - u0) / (1 - 2 * m), (v1 - v0) / (1 - 2 * m))
        if abs(fill - 1) < 1e-3 and abs((u0 + u1) / 2 - 0.5) < 1e-3 and abs((v0 + v1) / 2 - 0.5) < 1e-3:
            break
        dist *= fill ** 0.9
    return u1 - u0, v1 - v0


# ---------------------------------------------------------------------------
# materials

def _lin(rgb):
    """sRGB to linear, for colours typed into Blender sockets."""
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb)


def _principled(mat):
    mat.use_nodes = True
    return mat.node_tree.nodes["Principled BSDF"]


def _flat_material(name, colour, rough=0.8, emission=0.0):
    mat = bpy.data.materials.new(name)
    p = _principled(mat)
    col = (*_lin(hex_rgb(colour)), 1)
    p.inputs["Base Color"].default_value = col
    p.inputs["Roughness"].default_value = rough
    if emission:
        p.inputs["Emission Color"].default_value = col
        p.inputs["Emission Strength"].default_value = emission
    return mat


def _route_material(style: Style):
    mat = _flat_material("route", style.route, rough=0.35, emission=style.route_glow)
    return mat


def _texture_material(rgb: np.ndarray):
    h, w, _ = rgb.shape
    img = bpy.data.images.new("terrain_colour", width=w, height=h, alpha=False, float_buffer=True)
    img.colorspace_settings.name = "Linear Rec.709"
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    px = np.concatenate([lin, np.ones((h, w, 1), np.float32)], 2)
    img.pixels.foreach_set(px.ravel().astype(np.float32))  # row 0 = bottom = south
    img.pack()

    mat = bpy.data.materials.new("terrain")
    p = _principled(mat)
    p.inputs["Roughness"].default_value = 0.92
    nt = mat.node_tree
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.interpolation = "Cubic"
    tex.extension = "EXTEND"
    nt.links.new(tex.outputs["Color"], p.inputs["Base Color"])
    return mat
