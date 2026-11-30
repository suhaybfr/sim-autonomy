import math
import numpy as np
import pytest
import config as C
from sim.robot import DiffDriveRobot
from sim.track import Track, wrap_angle
from sim.world import World


def test_robot_circle():
    r = DiffDriveRobot(0, 0, 0)
    vl, vr = 0.3, 0.5  # v = 0.4, omega = 0.2/0.15 -> R = 0.3 m
    for _ in range(2000):
        r.step(vl, vr, 0.005)
    R = 0.4 / (0.2 / C.WHEEL_TRACK)
    assert math.hypot(r.x - 0.0, r.y - R) == pytest.approx(R, abs=1e-9)


@pytest.mark.parametrize("seed", [1, 2, 3, 11])
def test_track_geometry(seed):
    tr = Track(seed)
    assert tr.xy.min() >= 0 and tr.xy.max() <= C.ARENA
    assert C.LANE_W_MIN - 1e-9 <= tr.width.min() and tr.width.max() <= C.LANE_W_MAX + 1e-9
    # curvature agrees with d(psi)/ds
    dpsi = wrap_angle(np.roll(tr.psi, -1) - tr.psi) / tr.ds
    k_mid = 0.5 * (tr.kappa + np.roll(tr.kappa, -1))
    assert np.abs(dpsi - k_mid).max() < 0.02
    # closed loop: turning number +1 (counter-clockwise)
    assert wrap_angle(np.diff(np.r_[tr.psi, tr.psi[0]])).sum() == pytest.approx(2 * np.pi, abs=1e-6)
    assert set(np.unique(tr.surface)) == {0, 1}
    assert all(b - a >= 2.0 - 1e-9 for a, b, _ in tr.segments)


def test_errors_sign_convention():
    tr = Track(1)
    s0 = 5.0
    p, psi = tr.point(s0), tr.heading(s0)
    n = np.array([-np.sin(psi), np.cos(psi)])
    q = tr.drive_point(s0) + 0.1 * n  # 10 cm to the LEFT of the driving line (left-lane centre)
    s, _, e_ct, e_psi = tr.errors(q[0], q[1], psi + 0.2)
    assert s == pytest.approx(s0, abs=0.02) and e_ct == pytest.approx(0.1, abs=1e-3)
    if C.TWO_LANE:  # the driving line is half a lane LEFT of the centreline (left-hand traffic)
        assert np.dot(tr.drive_point(s0) - p, n) == pytest.approx(tr.width_at(s0) / 2, abs=1e-6)
    assert e_psi == pytest.approx(0.2, abs=1e-3)


def test_world_objects_valid():
    for seed in (1, 2, 3):
        w = World(Track(seed))
        assert w.of_kind("stop") and w.of_kind("light")
        for o in w.objects:
            assert o.class_name(0.0) in C.NAME_TO_ID.keys()
            tr = w.track
            c, psi = tr.point(o.s), tr.heading(o.s)
            lat = np.dot(o.pos - c, [-np.sin(psi), np.cos(psi)])
            if C.TWO_LANE and C.TRAFFIC_SIDE == "left":
                assert lat > tr.width_at(o.s)       # left verge, off the two-lane road (half_road = lane width)
            else:
                assert lat < -tr.width_at(o.s) / 2
