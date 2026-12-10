from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from memorylane import track
from memorylane.layout import A_SIZES_PX, fmt_duration
from memorylane.surface import contour_interval
from memorylane.dem import tile_name

SAMPLES = Path(__file__).resolve().parents[2] / "samples"


def test_haversine_one_degree_latitude():
    assert track.haversine(0.0, 0.0, 1.0, 0.0) == pytest.approx(111_195, rel=1e-3)


def test_climb_ignores_jitter():
    ele = np.array([100, 102, 99, 101, 100, 150, 148, 151, 100])
    up, down = track.climb(ele, threshold_m=4)
    assert up == pytest.approx(51, abs=2)
    assert down == pytest.approx(51, abs=2)


def test_smooth_keeps_constant():
    d = np.cumsum(np.r_[0, np.random.default_rng(1).uniform(1, 20, 99)])
    v = np.full(100, 7.0)
    assert np.allclose(track.smooth(v, d, 50), 7.0)


def test_load_keeps_only_recorded_tracks():
    t = track.load_gpx(SAMPLES / "korita-zbevnica.gpx")
    # The file also holds an untimed saved track elsewhere; it must be dropped.
    assert 6.0 < t.length_m / 1000 < 6.6
    assert t.start_time == datetime(2010, 10, 3, 9, 36, 30, tzinfo=timezone.utc)


def test_placeholder_times_are_ignored():
    t = track.load_gpx(SAMPLES / "Mojstrovka.gpx")
    assert t.start_time is None
    assert track.moving_time(t) is None


def test_moving_time_excludes_stops():
    lat = np.array([0, 0.001, 0.001, 0.002])
    lon = np.zeros(4)
    t0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
    times = [t0, t0 + timedelta(seconds=60), t0 + timedelta(seconds=360), t0 + timedelta(seconds=420)]
    tr = track.Track(lat, lon, None, times)
    # Second gap: no movement for 5 min, so it does not count.
    assert track.moving_time(tr, min_speed_ms=0.4) == timedelta(seconds=120)


def test_a_sizes_at_300dpi():
    assert A_SIZES_PX["A1"] == (7016, 9933)
    assert A_SIZES_PX["A4"] == (2480, 3508)
    assert A_SIZES_PX["A5"] == (1748, 2480)


def test_misc_formatting():
    assert fmt_duration(timedelta(hours=1, minutes=2, seconds=3)) == "1:02:03"
    assert contour_interval(1000) in (50,)
    assert tile_name(54, -4) == "Copernicus_DSM_COG_10_N54_00_W004_00_DEM"
