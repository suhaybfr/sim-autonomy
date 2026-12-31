"""HIL server (gpiozero mock pins, Flask test client), client helpers, and calibration fitting."""
import importlib.util
import os
import sys
import time

import numpy as np
import pytest

import config as C
from control.hil import rpm_to_wheel_speed
from control.motor_calib import fit_static, fit_step

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pi"))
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


def test_stream_never_waits_sends_only_the_newest_and_ends_with_stop(monkeypatch):
    import time
    from control import hil
    log = []

    def slow_send(self, duty, direction, seq=None, turn=None):
        time.sleep(0.05)
        log.append(duty)
        return dict(ok=True, rtt_ms=50.0, rpm=None)
    monkeypatch.setattr(hil.HilClient, "send", slow_send)
    monkeypatch.setattr(hil.HilClient, "stop", lambda self: log.append("stop"))
    stream = hil.HilStream("http://nowhere")
    t0 = time.monotonic()
    for i in range(100):
        stream.send(i / 100, 1)
        time.sleep(0.002)
    assert time.monotonic() - t0 < 0.45               # waiting for each reply would take 5 s
    time.sleep(0.12)
    assert log[-1] == 0.99 and len(log) < 12          # skipped the old ones, delivered the last one
    assert stream.send(0.5, 1)["ok"]
    stream.stop()
    assert log[-1] == "stop"
    time.sleep(0.1)
    assert log[-1] == "stop"


@pytest.fixture
def arrow_server():
    app, wheel, _ = hil_server.create_app(watchdog_s=0.3, mock=True, servo_pin=13)
    yield app.test_client(), wheel
    wheel.close()
    from gpiozero import Device
    Device.pin_factory.reset()


def hold(client, turn, seconds):
    t_end = time.monotonic() + seconds
    while time.monotonic() < t_end:
        assert client.get(f"/wheel?duty=0.5&dir=1&turn={turn}").status_code == 200
        time.sleep(0.05)


def test_arrow_turns_both_ways_is_limited_and_goes_quiet(arrow_server):
    client, wheel = arrow_server
    hold(client, 1, 0.45)
    assert wheel.arrow.servo.angle == pytest.approx(60)
    hold(client, -9, 0.7)                                   # out of range: limited, never past the end stop
    assert wheel.arrow.servo.angle == pytest.approx(-60)
    assert wheel.pwm.value == pytest.approx(0.5)            # the motor is not disturbed
    hold(client, -1, 0.5)
    assert wheel.arrow.servo.angle is None                  # arrived: pulses off
    assert client.get("/wheel?duty=0.5&dir=1&turn=nan").status_code == 400


def test_arrow_centres_when_commands_stop(arrow_server):
    client, wheel = arrow_server
    hold(client, 1, 0.45)
    time.sleep(1.8)
    assert wheel.arrow.angle == 0 and wheel.arrow.servo.angle is None and wheel.pwm.value == 0


def test_turn_signal():
    from control.hil import turn_signal
    assert turn_signal(0.5, 0.3) == pytest.approx(0.4)      # turning left at 0.6 1/m
    assert turn_signal(0.5, -9) == -1 and turn_signal(0.0, 0.3) == 0


def test_hardware_pwm_writes_the_right_pulses(tmp_path, monkeypatch):
    """HardPWM/HardServo against a fake /sys/class/pwm folder."""
    import hard_pwm
    for channel in (0, 1):
        (tmp_path / f"pwm{channel}").mkdir()
    monkeypatch.setattr(hard_pwm, "CHIP", str(tmp_path))
    calls = []
    monkeypatch.setattr(hard_pwm.subprocess, "run", lambda cmd, **_: calls.append(cmd))
    read = lambda channel, name: int((tmp_path / f"pwm{channel}" / name).read_text())
    motor, servo = hard_pwm.HardPWM(12, 100), hard_pwm.HardServo(13)
    motor.value = 0.25
    assert (read(0, "period"), read(0, "duty_cycle"), read(0, "enable")) == (10_000_000, 2_500_000, 1)
    motor.close()
    assert read(0, "duty_cycle") == 0
    assert (read(1, "period"), read(1, "duty_cycle")) == (20_000_000, 1_450_000)      # centre = 1.45 ms
    servo.angle = 60
    assert read(1, "duty_cycle") == pytest.approx(2_083_333, abs=1)
    servo.detach()
    assert read(1, "duty_cycle") == 0 and servo.angle is None
    assert calls == [["pinctrl", "set", "12", "a0"], ["pinctrl", "set", "13", "a0"]]
