"""4xAA battery + L298N + DC gearmotor model: (PWM duty, direction pins) -> actual wheel surface speed.

Per wheel, with V_m = V_batt - DRIVER_DROP_V and V_m0 = the same at a fresh battery:

    drive = duty * V_m - u_min * V_m0          # u_min is a duty deadzone at a fresh battery, i.e. a stiction voltage
    v_ss  = dir * gain * V_WHEEL_FULL * max(0, drive) / ((1 - u_min) * V_m0)
    tau * dv/dt = v_ss - v                      # first-order lag

So at a fresh battery, duty 1 gives gain * V_WHEEL_FULL. As the battery sags, top speed drops AND the
effective duty deadzone grows (u_min * V_m0 / V_m), which the controller's compensation does not know about.
Direction: (IN_a, IN_b) = (1, 0) forward, (0, 1) reverse, anything else = brake (target speed 0).
"""
import numpy as np

import config as C


class Battery:
    def __init__(self, sag: bool = False, v_fresh=C.BATTERY_V_FRESH, v_sagged=C.BATTERY_V_SAGGED,
                 duration=C.BATTERY_SAG_DURATION_S):
        self.sag, self.v_fresh, self.v_sagged, self.duration = sag, v_fresh, v_sagged, duration

    def voltage(self, t: float) -> float:
        if not self.sag:
            return self.v_fresh
        return self.v_fresh - (self.v_fresh - self.v_sagged) * min(1.0, t / self.duration)


def pins_to_direction(in_a: int, in_b: int) -> int:
    if in_a and not in_b:
        return 1
    if in_b and not in_a:
        return -1
    return 0


class Motor:
    """If a calibration was loaded (C.MOTOR_CALIB[side], from scripts/calibrate_motor.py on the real motor), the measured
    u_min / tau / full speed replace the brief's values (see control.motor_calib.load_calibration)."""

    def __init__(self, side: str):
        self.side = side
        cal = C.MOTOR_CALIB.get(side)
        self.u_min = cal["u_min"] if cal else C.U_MIN[side]
        self.gain = cal["gain"] if cal else C.MOTOR_GAIN[side]
        self.tau = cal["tau"] if cal else C.MOTOR_TAU
        self.v_full = cal["v_full"] if cal else C.V_WHEEL_FULL
        self.v_cal = cal["battery_v"] if cal else C.BATTERY_V_FRESH   # battery voltage at which v_full / u_min hold
        self.v = 0.0  # actual wheel surface speed, m/s

    def steady_speed(self, duty: float, direction: int, v_batt: float) -> float:
        vm = max(0.0, v_batt - C.DRIVER_DROP_V)
        vm0 = self.v_cal - C.DRIVER_DROP_V
        drive = float(np.clip(duty, 0, 1)) * vm - self.u_min * vm0
        if direction == 0 or drive <= 0:
            return 0.0
        return direction * self.gain * self.v_full * drive / ((1 - self.u_min) * vm0)

    def step(self, duty, direction, v_batt, dt):
        v_ss = self.steady_speed(duty, direction, v_batt)
        self.v += (v_ss - self.v) * (1.0 - np.exp(-dt / self.tau))
        return self.v


class DriveTrain:
    """Battery + two motors. step() takes PWM duties and pin-derived directions and returns actual speeds."""

    def __init__(self, battery_sag: bool = False):
        self.battery = Battery(sag=battery_sag)
        self.left, self.right = Motor("L"), Motor("R")

    def step(self, t, duty_l, dir_l, duty_r, dir_r, dt):
        vb = self.battery.voltage(t)
        return self.left.step(duty_l, dir_l, vb, dt), self.right.step(duty_r, dir_r, vb, dt), vb
