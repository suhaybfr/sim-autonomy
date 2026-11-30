"""Motor calibration maths (used by scripts/calibrate_motor.py, unit-tested in tests/test_hil.py).

Static sweep -> u_min (duty deadzone) and rpm at full duty: linear fit rpm = k * (duty - u_min) over the points where
the wheel turns. Step response -> first-order time constant tau (+ dead time) from the encoder pulse timestamps:
instantaneous speed from pulse intervals, fitted with rpm(t) = rpm_ss * (1 - exp(-(t - t_d) / tau)) for t > t_d.

A calibration JSON (written by the script) can be loaded into the simulator with load_calibration(path): the LEFT motor
model then uses the measured u_min / tau / full speed, and the controller's Eq. 9 uses the measured u_min.
"""
import json
import math

import numpy as np

import config as C


def fit_static(duty, rpm, floor_frac=0.05):
    duty, rpm = np.asarray(duty, float), np.asarray(rpm, float)
    turning = rpm > floor_frac * rpm.max()
    if turning.sum() < 3:
        raise ValueError("wheel turned at fewer than 3 duty levels")
    k, b = np.polyfit(duty[turning], rpm[turning], 1)
    pred = k * duty[turning] + b
    r2 = 1 - ((rpm[turning] - pred) ** 2).sum() / ((rpm[turning] - rpm[turning].mean()) ** 2).sum()
    return dict(u_min=float(-b / k), rpm_per_duty=float(k), rpm_full=float(k + b), r2=float(r2),
                breakaway_duty=float(duty[turning].min()))


def pulses_to_rpm(ts, slots):
    """Pulse timestamps -> (t_mid, rpm) from consecutive intervals."""
    ts = np.asarray(ts, float)
    if len(ts) < 2:
        return np.array([]), np.array([])
    dt = np.diff(ts)
    return (ts[1:] + ts[:-1]) / 2, 60.0 / (slots * dt)


def fit_step(ts, t_cmd, slots):
    """Fit a first-order step response from pulse timestamps (Pi clock) after a duty step at t_cmd."""
    from scipy.optimize import curve_fit
    tm, rpm = pulses_to_rpm(ts, slots)
    m = tm > t_cmd
    tm, rpm = tm[m] - t_cmd, rpm[m]
    if len(tm) < 6:
        raise ValueError("too few pulses for a step fit")
    rpm_ss0 = float(np.median(rpm[-max(3, len(rpm) // 4):]))

    def model(t, rpm_ss, tau, td):
        return np.where(t > td, rpm_ss * (1 - np.exp(-(t - td) / np.maximum(tau, 1e-3))), 0.0)

    p, _ = curve_fit(model, tm, rpm, p0=(rpm_ss0, 0.1, 0.02), bounds=([0, 0.005, 0.0], [10 * rpm_ss0 + 1, 2.0, 0.5]))
    resid = rpm - model(tm, *p)
    return dict(rpm_ss=float(p[0]), tau=float(p[1]), dead_time=float(p[2]), rmse_rpm=float(np.sqrt((resid ** 2).mean())),
                n_pulses=int(len(tm) + 1))


def rpm_to_v(rpm, radius=C.WHEEL_RADIUS):
    return rpm * 2 * math.pi * radius / 60.0


def load_calibration(path):
    """Apply a calibration JSON to the running process (config is the single source of motor parameters).

    Only the LEFT motor is measured. It is taken as the motor TYPE: both sides get the measured tau and full speed, and the
    brief's left/right differences are kept on top (right gain x MOTOR_GAIN[R]/MOTOR_GAIN[L], right deadzone + the
    brief's offset). Calibrating one side only would make the simulated robot badly lopsided.
    The controller's Eq. 9 then uses the measured deadzones too (that is what the calibration is for).
    """
    cal = json.load(open(path))
    left = cal["left"]
    du = C.U_MIN["R"] - C.U_MIN["L"]
    for side, u in (("L", left["u_min"]), ("R", left["u_min"] + du)):
        C.U_MIN[side] = u
        C.MOTOR_CALIB[side] = dict(u_min=u, tau=left["tau"], v_full=left["v_full"],
                                   gain=C.MOTOR_GAIN[side] / C.MOTOR_GAIN["L"],
                                   battery_v=cal.get("battery_v", C.BATTERY_V_FRESH))
    return cal
