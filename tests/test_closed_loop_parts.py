import math

import pytest

import config as C
from control.messaging import DelayLine, Watchdog
from control.supervisor import Supervisor


def test_mock_gpio_round_trip():
    from gpiozero import Device
    from control.gpio_actuator import MockGpioActuator
    act = MockGpioActuator()
    try:
        act.apply(0.42, 1, 0.77, -1)
        assert act.read() == (pytest.approx(0.42), 1, pytest.approx(0.77), -1)
        assert Device.pin_factory.pin(C.PIN_IN1).state == 1 and Device.pin_factory.pin(C.PIN_IN4).state == 1
        act.apply(0.9, 0, 0.3, 1)                   # direction 0 -> brake: duty forced to 0, both pins low
        assert act.read() == (0.0, 0, pytest.approx(0.3), 1)
    finally:
        act.close()
        Device.pin_factory.reset()


def test_delay_line_latency_and_ordering():
    d = DelayLine(latency_ms=100)
    d.push(0.0, "a")
    assert d.poll(0.05) is None
    assert d.poll(0.10)[1] == "a"
    d2 = DelayLine(latency_ms=100, jitter_ms=90, seed=1)
    for i in range(20):
        d2.push(i * 0.05, i)
    got = [d2.poll(i * 0.05)[1] if d2.poll(i * 0.05) else None for i in range(40)]
    seen = [g for g in got if g is not None]
    assert seen == sorted(seen)                     # never goes back to an older capture


def test_watchdog_300ms():
    w = Watchdog()
    assert not w.check(1.0, 0.8) and w.check(1.35, 1.0) and w.trips == 1


def cnn(v_nom=0.9, omega=1.8, kappa=1.5, sigma=0.1):
    return dict(v_nom=v_nom, omega=omega, kappa=kappa, sigma_kappa=sigma)


def test_supervisor_min_and_yaw_modes():
    out = {}
    for yaw in ("raw", "scaled", "curv"):
        s = Supervisor(yaw=yaw)
        s.reset_speed(0.25)
        out[yaw] = s.step(cnn(), v_sign=0.25)
    assert out["raw"]["active"] == "sign" and out["raw"]["v_cmd"] == pytest.approx(0.25)
    assert out["raw"]["omega_cmd"] == pytest.approx(1.8)                       # learned at 0.9 m/s: too much at 0.25
    assert out["scaled"]["omega_cmd"] == pytest.approx(1.8 * 0.25 / 0.9)       # curvature preserved
    k_pp = 1.8 / 0.9
    assert out["curv"]["omega_cmd"] == pytest.approx(0.25 * (1.5 + 0.5 * (k_pp - 1.5)))
    s = Supervisor()
    assert s.step(cnn(), v_sign=0.0)["omega_cmd"] == 0.0                       # forced 0 while v_sign = 0
    s = Supervisor(uncert=True)
    r = s.step(cnn(kappa=0.5, sigma=0.4), v_sign=1.0)
    assert r["v_curv"] == pytest.approx(math.sqrt(C.AY_MAX / (0.5 + C.EPS_KAPPA + 0.4)))
