import numpy as np

from memorylane import osm
from memorylane.dem import LocalFrame, Terrain


def _terrain():
    x = np.linspace(-2000, 2000, 201)
    y = np.linspace(-2000, 2000, 201)
    return Terrain(LocalFrame(54.0, -3.0), x, y, np.zeros((201, 201)))


def test_route_legs_water_road_trail():
    t = _terrain()
    lake = np.array([[-1800, -500], [-1000, -500], [-1000, 500], [-1800, 500], [-1800, -500]], float)
    road = np.array([[-900, 0], [900, 0]], float)
    feat = osm.Features(lakes=[lake], roads=[(road, 8)])
    xs = np.linspace(-1700, 1700, 341)
    route = np.stack([xs, np.zeros_like(xs)], 1)
    dist = xs - xs[0]
    legs = osm.classify_route(route, dist, feat, t)
    assert legs[0] == osm.SWIM
    assert legs[len(xs) // 2] == osm.ROAD
    assert legs[-1] == osm.OFFROAD


def test_short_blips_are_smoothed():
    cls = np.array([1] * 50 + [2] * 3 + [1] * 50)
    dist = np.arange(len(cls)) * 10.0
    assert (osm._debounce(cls, dist, 120) == 1).all()


def test_rings_join_outer_ways():
    a = np.array([[0, 0], [10, 0], [10, 10]], float)
    b = np.array([[0, 0], [0, 10], [10, 10]], float)
    rings = osm._rings([a, b])
    assert len(rings) == 1 and np.allclose(rings[0][0], rings[0][-1])
