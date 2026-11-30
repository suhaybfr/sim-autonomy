"""Controller-side actuation maths: inverse kinematics, saturation, slew limiting, speed -> PWM duty.

These are real controller functions (used by the expert now and by the closed loop in Phase 5). The PWM maps
know the calibrated deadzones u_min but NOT the motors' gain mismatch or the battery state.
"""
import numpy as np

import config as C



def inverse_kinematics(v, omega, track_width=C.WHEEL_TRACK):
    """Body (v, omega) -> wheel surface speeds (v_L, v_R)."""
    return v - omega * track_width / 2, v + omega * track_width / 2


def saturate(v_l, v_r, v_wheel_max):
    """Paper Eq. 8. Proportional saturation: if either wheel exceeds v_wheel_max, scale BOTH by the same factor, which
    keeps the commanded curvature. Returns (v_l, v_r, scale), with scale <= 1."""
    m = max(abs(v_l), abs(v_r))
    if m <= v_wheel_max or m == 0:
        return v_l, v_r, 1.0
    k = v_wheel_max / m
    return v_l * k, v_r * k, k


def speed_to_pwm(v_wheel, side, pwm_map="comp"):
    """Wheel surface speed (m/s, signed) -> (duty in [0, 1], direction +1/-1/0).

    comp      : paper Eq. 9, duty = clip(u_min + (1 - u_min) * |v| / v_max, 0, 1)
    pi_linear : duty = |v| / v_max  -- the Pi code's motor_pwm.value = speed / 120 with speed = v / ALPHA_SCALE
    Both return duty 0 / direction 0 (pins LOW, LOW) when |v| < v_th.
    """
    if abs(v_wheel) < C.V_TH:
        return 0.0, 0
    direction = 1 if v_wheel > 0 else -1
    if pwm_map == "comp":
        u = C.U_MIN[side]
        duty = u + (1 - u) * abs(v_wheel) / C.V_MAX
    elif pwm_map == "pi_linear":
        duty = abs(v_wheel) / C.V_MAX
    else:
        raise ValueError(pwm_map)
    return float(min(1.0, duty)), direction


def direction_to_pins(direction):
    """direction -> (IN_a, IN_b) for an L298N channel; 0 = brake (both low), as main.py does on stop."""
    return {1: (1, 0), -1: (0, 1), 0: (0, 0)}[direction]


class SlewLimiter:
    """Rate-limits a (non-negative) speed reference: up at most a_acc, down at most a_dec (the brief's slew limits).

    jerk=None : plain slew limiter (the brief's definition): v moves towards the target by at most a*dt per step.
    jerk=J    : smooth mode. Desired accel = clip(gain*(target - v), -a_dec, a_acc), and the actual accel may change by at
                most J*dt per step (jerk limit), so braking eases in and out. If full braking is demanded (desired accel at
                -a_dec) the jerk limit is raised to JERK_EMERGENCY so safety-critical stops are not delayed.
    """

    def __init__(self, a_acc=C.A_ACC, a_dec=C.A_DEC, dt=C.DT, value=0.0, jerk=None, gain=C.SLEW_GAIN):
        self.a_acc, self.a_dec, self.dt, self.value = a_acc, a_dec, dt, float(value)
        self.jerk, self.gain, self.accel = jerk, gain, 0.0

    def step(self, target):
        if self.jerk is None:
            d = target - self.value
            d = min(d, self.a_acc * self.dt) if d > 0 else max(d, -self.a_dec * self.dt)
            self.value += d
            return self.value
        e = target - self.value
        a_des = min(max(self.gain * e, -self.a_dec), self.a_acc)
        j = C.JERK_EMERGENCY if a_des <= -self.a_dec + 1e-9 else self.jerk
        self.accel += min(max(a_des - self.accel, -j * self.dt), j * self.dt)
        v = self.value + self.accel * self.dt
        if (e >= 0 and v > target) or (e <= 0 and v < target):   # never overshoot the target
            v, self.accel = target, 0.0
        if v <= C.V_TH and target <= C.V_TH:                       # Eq. 9 deadband: at rest
            v, self.accel = (0.0 if target <= 0 else v), 0.0
        self.value = max(0.0, v)
        return self.value


def command_wheels(v, omega, pwm_map="comp"):
    """v, omega -> IK -> saturation -> PWM for both sides. Returns a dict for logging."""
    v_l, v_r = inverse_kinematics(v, omega)
    v_l, v_r, k = saturate(v_l, v_r, C.V_MAX)
    duty_l, dir_l = speed_to_pwm(v_l, "L", pwm_map)
    duty_r, dir_r = speed_to_pwm(v_r, "R", pwm_map)
    return dict(vL_cmd=v_l, vR_cmd=v_r, sat_scale=k, duty_L=duty_l, dir_L=dir_l, duty_R=duty_r, dir_R=dir_r)
