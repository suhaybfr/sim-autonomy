import math
import pytest
import config as C
from control.actuation import (SlewLimiter, command_wheels, direction_to_pins, inverse_kinematics, saturate,
                               speed_to_pwm)
from sim.motor import Motor, pins_to_direction


def test_inverse_kinematics_roundtrip():
    for v, w in [(0.5, 0.0), (0.3, 2.0), (0.0, -1.5), (0.8, -3.0)]:
        vl, vr = inverse_kinematics(v, w)
        assert math.isclose((vl + vr) / 2, v, abs_tol=1e-12)
        assert math.isclose((vr - vl) / C.WHEEL_TRACK, w, abs_tol=1e-12)
    vl, vr = inverse_kinematics(0.0, 1.0)  # turn on the spot: wheels opposite
    assert vl == -vr and vr > 0


def test_saturation_preserves_curvature_and_limits():
    vl, vr = inverse_kinematics(1.0, 3.0)          # right wheel 1.225 > v_max
    sl, sr, k = saturate(vl, vr, C.V_MAX)
    assert max(abs(sl), abs(sr)) == pytest.approx(C.V_MAX)
    assert k < 1
    assert (sr - sl) / (sr + sl) == pytest.approx((vr - vl) / (vr + vl))  # omega/v ratio unchanged
    assert saturate(0.2, 0.4, C.V_MAX) == (0.2, 0.4, 1.0)                 # untouched below the limit


def test_slew_limiter_rates():
    s = SlewLimiter(a_acc=0.5, a_dec=1.5, dt=0.05)
    assert s.step(1.0) == pytest.approx(0.025)
    for _ in range(100):
        s.step(1.0)
    assert s.value == pytest.approx(1.0)
    assert s.step(0.0) == pytest.approx(1.0 - 0.075)
    s2 = SlewLimiter(value=0.3)
    assert s2.step(0.3) == pytest.approx(0.3)


def test_eq9_comp_inverts_fresh_motor_and_respects_deadband():
    for side in ("L", "R"):
        m = Motor(side)
        for v in (0.05, 0.083, 0.25, 0.6, 1.0):
            duty, d = speed_to_pwm(v, side, "comp")
            assert duty == pytest.approx(C.U_MIN[side] + (1 - C.U_MIN[side]) * v / C.V_MAX)
            # exact at a fresh battery up to the (unknown to the controller) gain mismatch
            assert m.steady_speed(duty, d, C.BATTERY_V_FRESH) == pytest.approx(C.MOTOR_GAIN[side] * v)
    assert speed_to_pwm(0.005, "L", "comp") == (0.0, 0)      # |v| < v_th -> duty 0, brake
    assert speed_to_pwm(-0.3, "R", "comp")[1] == -1


def test_pi_linear_low_limits_do_not_move():
    m = Motor("L")
    for value in (10, 20):  # SL10, SL20 are below the deadzone with the Pi's duty = v / v_max
        duty, d = speed_to_pwm(value * C.ALPHA_SCALE, "L", "pi_linear")
        assert duty == pytest.approx(value / C.X_MAX)
        assert m.steady_speed(duty, d, C.BATTERY_V_FRESH) == 0.0
    duty, d = speed_to_pwm(30 * C.ALPHA_SCALE, "L", "pi_linear")
    assert m.steady_speed(duty, d, C.BATTERY_V_FRESH) > 0


def test_battery_sag_reduces_speed():
    m = Motor("L")
    duty, d = speed_to_pwm(0.5, "L", "comp")
    assert m.steady_speed(duty, d, C.BATTERY_V_SAGGED) < 0.5 * 0.7


def test_direction_pins_roundtrip():
    for d in (1, -1, 0):
        assert pins_to_direction(*direction_to_pins(d)) == d
    assert pins_to_direction(1, 1) == 0  # both high = brake


def test_command_wheels_straight_and_turn():
    c = command_wheels(0.5, 0.0)
    assert c["dir_L"] == c["dir_R"] == 1 and c["duty_R"] > c["duty_L"]  # right deadzone is larger
    c = command_wheels(0.0, 0.0)
    assert c["duty_L"] == c["duty_R"] == 0.0 and c["dir_L"] == c["dir_R"] == 0


def test_smooth_slew_is_jerk_limited_and_does_not_overshoot():
    s = SlewLimiter(value=0.9, jerk=C.JERK_MAX)
    prev_a, vals = 0.0, []
    for _ in range(40):                       # gentle target ramp (like a sign-braking profile)
        tgt = max(0.25, 0.9 - 0.4 * C.DT * len(vals))
        vals.append(s.step(tgt))
        assert abs(s.accel - prev_a) <= C.JERK_MAX * C.DT + 1e-9
        prev_a = s.accel
    for _ in range(200):
        v = s.step(0.25)
        assert v >= 0.25 - 1e-9               # never undershoots the target
    assert v == pytest.approx(0.25)


def test_smooth_slew_emergency_braking_is_fast():
    s = SlewLimiter(value=0.9, jerk=C.JERK_MAX)
    accels = []
    for _ in range(20):                       # demand a full stop from 0.9 m/s
        s.step(0.0)
        accels.append(s.accel)
    assert min(accels[:4]) <= -C.A_DEC + 1e-6  # full braking within 0.2 s (emergency jerk)
    assert s.value == 0.0                     # stopped within 1 s
