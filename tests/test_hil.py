"""HIL server (gpiozero mock pins, Flask test client), client helpers, and calibration fitting."""
import importlib.util
import os
import time

import numpy as np
import pytest

import config as C
from control.hil import rpm_to_wheel_speed
from control.motor_calib import fit_static, fit_step

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("hil_server", os.path.join(ROOT, "pi", "hil_server.py"))
hil_server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hil_server)


@pytest.fixture
def server():
    app, wheel, emu = hil_server.create_app(enc_pin=24, slots=20, watchdog_s=0.3, mock=True, emulate=True,
                                            emu_kwargs=dict(u_min=0.2, tau=0.1, rpm_max=180.0))
    yield app.test_client(), wheel
    emu.stop()
    wheel.close()
    from gpiozero import Device
    Device.pin_factory.reset()


def test_wheel_command_sets_the_pi_pins(server):
    client, wheel = server
    r = client.get("/wheel?duty=0.6&dir=1&seq=7").get_json()
    assert r["ok"] and r["seq"] == "7" and r["encoder"]
    assert wheel.pwm.value == pytest.approx(0.6) and wheel.in1.value == 1 and wheel.in2.value == 0
    client.get("/wheel?duty=0.4&dir=-1")
    assert wheel.pwm.value == pytest.approx(0.4) and wheel.in1.value == 0 and wheel.in2.value == 1
    client.get("/wheel?duty=0.9&dir=0")                     # dir 0 = stop: duty forced to 0, both pins low
    assert wheel.pwm.value == 0 and wheel.in1.value == 0 and wheel.in2.value == 0
    assert client.get("/wheel?duty=0.5&dir=3").status_code == 400


def test_watchdog_stops_motor_after_300ms(server):
    client, wheel = server
    client.get("/wheel?duty=0.7&dir=1")
    time.sleep(0.15)
    assert wheel.pwm.value == pytest.approx(0.7)
    time.sleep(0.3)
    assert wheel.pwm.value == 0 and wheel.watchdog_trips == 1


def test_encoder_rpm_from_pulses(server):
    client, wheel = server
    t_end = time.monotonic() + 1.0
    while time.monotonic() < t_end:                         # keep the watchdog fed
        r = client.get("/wheel?duty=0.8&dir=1").get_json()
        time.sleep(0.05)
    assert r["rpm"] == pytest.approx(180 * (0.8 - 0.2) / 0.8, rel=0.1)
    assert rpm_to_wheel_speed(r["rpm"], -1) < 0


def test_fit_static_recovers_deadzone():
    duty = np.arange(0, 1.01, 0.05)
    rpm = np.where(duty > 0.23, 200 * (duty - 0.23) / 0.77, 0) + np.random.default_rng(0).normal(0, 1, duty.size).clip(0)
    f = fit_static(duty, rpm)
    assert f["u_min"] == pytest.approx(0.23, abs=0.02) and f["rpm_full"] == pytest.approx(200, rel=0.03)


def test_fit_step_recovers_time_constant():
    slots, tau, rpm_ss, td = 20, 0.08, 150.0, 0.01
    t, ts, phase = 0.0, [], 0.0
    while t < 1.5:                                          # integrate the true response into pulse times
        rpm = rpm_ss * (1 - np.exp(-(t - td) / tau)) if t > td else 0.0
        phase += rpm / 60 * slots * 1e-4
        if phase >= 1:
            phase -= 1
            ts.append(t)
        t += 1e-4
    f = fit_step(ts, 0.0, slots)
    assert f["tau"] == pytest.approx(tau, rel=0.15) and f["rpm_ss"] == pytest.approx(rpm_ss, rel=0.03)


def test_calibration_applies_to_both_motors(tmp_path):
    import json
    from control.actuation import speed_to_pwm
    from control.motor_calib import load_calibration
    from sim.motor import Motor
    saved_u, saved_cal = dict(C.U_MIN), dict(C.MOTOR_CALIB)
    try:
        path = tmp_path / "cal.json"
        json.dump(dict(battery_v=6.0, left=dict(u_min=0.25, tau=0.12, v_full=0.7)), open(path, "w"))
        load_calibration(str(path))
        L, R = Motor("L"), Motor("R")
        assert L.tau == R.tau == 0.12 and L.u_min == 0.25 and R.u_min == pytest.approx(0.25 + saved_u["R"] - saved_u["L"])
        d, s = speed_to_pwm(0.35, "L", "comp")
        assert d == pytest.approx(0.25 + 0.75 * 0.35)          # Eq. 9 now uses the measured deadzone
        assert L.steady_speed(1.0, 1, 6.0) == pytest.approx(0.7)
    finally:
        C.U_MIN.clear(); C.U_MIN.update(saved_u)
        C.MOTOR_CALIB.clear(); C.MOTOR_CALIB.update(saved_cal)
