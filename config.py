"""Fixed parameters for the SIL simulator.

Source tags:
  [PI]    taken from the user's Raspberry Pi code (../traffic-sign-speed-control)
  [BRIEF] from the project brief (BRIEF.md)
  [USER]  user decision, 2026-11-30
  [PAPER] the user's draft paper (../IEEE_Conference_Template__1_.pdf), equation numbers as in the draft
  [SIM]   modelling choice made here (documented in CLAUDE.md)
"""
import math

# ---------------------------------------------------------------- timing
CONTROL_HZ = 20                 # [PI] main loop sleeps 0.05 s, camera FPS 20; [BRIEF] 20 Hz
DT = 1.0 / CONTROL_HZ
PHYSICS_SUBSTEPS = 10           # [SIM] motor lag + kinematics integrated at 200 Hz

# ---------------------------------------------------------------- vehicle
WHEEL_TRACK = 0.15              # [BRIEF] L, m
WHEEL_RADIUS = 0.033            # [BRIEF] r, m
V_MAX = 1.0                     # [BRIEF] m/s
OMEGA_MAX = 3.0                 # [BRIEF] rad/s
AY_MAX = 0.8                    # [BRIEF] m/s^2
A_ACC = 0.5                     # [BRIEF] slew limit, m/s^2
A_DEC = 1.5                     # [BRIEF] slew limit, m/s^2

# ---------------------------------------------------------------- speed units
X_MAX = 120                     # [PI] duty = speed/120, limit starts at 120; [USER] confirmed
ALPHA_SCALE = V_MAX / X_MAX     # m/s per speed-limit unit (SL30 -> 0.25 m/s)
NO_LIMIT = float(X_MAX)         # [PI] yolo_speed_limit = 120.0 before any sign is seen

# ---------------------------------------------------------------- supervisor / perception
EPS_KAPPA = 0.05                # [BRIEF]
DEBOUNCE_N = 3                  # [BRIEF] N_c
YOLO_CONF = 0.5                 # [BRIEF] tau
STOP_SIGN_WAIT_S = 2.0          # [USER] stop, wait 2 s, resume previous limit

# ---------------------------------------------------------------- camera
CAM_W, CAM_H = 640, 480         # [PI] FRAME_WIDTH/HEIGHT; [BRIEF]
CAM_HEIGHT = 0.20               # [USER] 2026-11-30, replaces the brief's placeholder 0.12 m
CAM_PITCH_DEG = -5.0            # [USER] 2026-11-30, replaces the brief's placeholder -15 deg
CAM_HFOV_DEG = 70.0             # [BRIEF]
CAM_X_OFFSET = 0.08             # [SIM] camera is 8 cm ahead of the wheel axle centre

# CNN road ROI: image rows ROI_Y0..CAM_H (ground from ~0.4 m to ~2.4 m ahead), resized to ROI_W x ROI_H
ROI_Y0 = 240                    # [SIM] horizon is at row 200; rows >= 240 are road surface only
ROI_W, ROI_H = 200, 66          # [BRIEF]

# ---------------------------------------------------------------- GPIO (BCM numbering)
PIN_ENA, PIN_IN1, PIN_IN2 = 12, 17, 27   # [PI] left motor (the Pi's only motor)
PIN_ENB, PIN_IN3, PIN_IN4 = 13, 22, 23   # [USER] right motor; ENB=13 is the HW-PWM partner of 12
PWM_FREQ_HZ = 100               # [PI] not set in main.py -> gpiozero PWMOutputDevice default

# ---------------------------------------------------------------- battery + L298N + gearmotor
BATTERY_V_FRESH = 6.4           # [USER] 4xAA fresh
BATTERY_V_SAGGED = 5.0          # [USER] 4xAA near end of a run
BATTERY_SAG_DURATION_S = 240.0  # [SIM] linear sag fresh->sagged over this time, then holds
DRIVER_DROP_V = 2.0             # [BRIEF] L298N bridge drop
U_MIN = {"L": 0.18, "R": 0.21}  # [BRIEF] duty deadzone, defined at a fresh battery
MOTOR_GAIN = {"L": 1.00, "R": 0.96}  # [BRIEF] 4% left/right mismatch (unknown to the controller)
MOTOR_TAU = 0.08                # [BRIEF] first-order lag, s
MOTOR_CALIB = {}                # filled by control.motor_calib.load_calibration(): per-side measured u_min/tau/v_full
V_WHEEL_FULL = V_MAX            # [SIM] wheel speed at duty 1, fresh battery, gain 1: calibrated so paper Eq. 9 maps v_max -> duty 1
V_TH = 0.01                     # [PAPER Eq. 9] stop deadband: |v_wheel| < v_th -> duty 0, pins (LOW, LOW)
PWM_MAPS = ("comp", "pi_linear")  # [USER] comp = paper Eq. 9 deadzone compensation; pi_linear = Pi's duty = v/v_max

# ---------------------------------------------------------------- track / world
ARENA = 10.0                    # [BRIEF] m, square arena side (texture extent)
TRACK_BOX = 9.0                 # [SIM] track bounding box fits in this (0.5 m margin for signs)
TEX_RES = 0.005                 # [BRIEF] m/px  (2000 x 2000 texture)
TRACK_DS = 0.01                 # [SIM] centreline sample spacing, m
# [USER] 2026-11-30: Indian LEFT-hand traffic on a two-lane road; the robot drives the LEFT lane (brief had one 0.4-0.6 m lane)
TWO_LANE = True
TRAFFIC_SIDE = "left"
LANE_W_MIN, LANE_W_MAX = 0.35, 0.45 # [SIM] per lane (robot is 0.15 m wide); the road is 2 lanes = 0.7-0.9 m
TRACK_KAPPA_MAX = 1.6           # [SIM] centreline; keeps the inner (left) lane radius >= 0.4 m on left-hand bends
TRACK_MIN_SEP = 1.7             # [SIM] min distance between non-adjacent road centrelines (2-lane road + verges), m
SIGN_FACE_H = 0.25              # [USER] 2026-11-30 printed sign size (brief placeholder was 0.15 m)
SIGN_POST_H = 0.25              # [USER] 2026-11-30 (brief placeholder was 0.20 m)
SIGN_LATERAL_GAP = 0.18         # [SIM] sign centre this far outside the road edge (a 0.25 m face clears the road by ~5 cm)
LIGHT_RED_S, LIGHT_GREEN_S = 5.0, 10.0   # [SIM] traffic-light cycle

# ---------------------------------------------------------------- expert
PP_LOOKAHEAD = 0.40             # [SIM] pure-pursuit lookahead (driving and the omega* label), m
KAPPA_LABEL_LOOKAHEAD = 0.30    # [BRIEF] kappa* = path curvature 0.3 m ahead
VNOM_LOOKAHEAD = 0.50           # [SIM] v_nom* uses the road condition 0.5 m ahead (centre of the ROI)
V_NOM_SMOOTH, V_NOM_ROUGH = 0.9, 0.5      # [BRIEF] examples
NARROW_W, WIDE_W = 0.37, 0.43   # [SIM] v_nom lane-width ramp: <=0.37 m -> 0.5, >=0.43 m -> 0.9
SIGN_READ_DIST = 0.8            # [SIM] expert "reads" a sign this far before passing it, m
STOP_LOOKAHEAD = 2.5            # [SIM] expert considers stop lines within this distance, m
STOP_OFFSET = 0.12              # [SIM] robot centre stops this far before the stop line, m
A_PLAN = 1.0                    # [SIM] planned decel for curve/stop profiles (< A_DEC for margin)
# Smooth (human-like) regulatory braking; user asked 2026-11-30 ("stops too suddenly"). Tuned offline (see CLAUDE.md):
A_REG = 0.4                     # [SIM] comfortable decel for stop lines / lower speed limits, m/s^2
STOP_TAPER = 1.5                # [SIM] 1/s: near a stop line v <= STOP_TAPER * d, so braking eases out at the line
JERK_MAX = 1.0                  # [SIM] m/s^3, comfort jerk limit on v_ref (smooth onset / release of braking)
JERK_EMERGENCY = 10.0           # [SIM] m/s^3, used when full braking (A_DEC) is demanded
SLEW_GAIN = 4.0                 # [SIM] 1/s, speed-error -> desired accel in the jerk-limited slew limiter

# ---------------------------------------------------------------- YOLO classes
# Exact copy of weights/yolo_signs.pt model.names (verified by tests/test_config.py).
CLASS_NAMES = {
    0: "Green Light", 1: "Red Light", 2: "Speed Limit 10", 3: "Speed Limit 100",
    4: "Speed Limit 110", 5: "Speed Limit 120", 6: "Speed Limit 20", 7: "Speed Limit 30",
    8: "Speed Limit 40", 9: "Speed Limit 50", 10: "Speed Limit 60", 11: "Speed Limit 70",
    12: "Speed Limit 80", 13: "Speed Limit 90", 14: "Stop",
}
NAME_TO_ID = {v: k for k, v in CLASS_NAMES.items()}
SPEED_LIMIT_VALUES = sorted(int(n.split()[-1]) for n in CLASS_NAMES.values() if n.startswith("Speed Limit"))

assert max(SPEED_LIMIT_VALUES) == X_MAX
assert math.isclose(DT, 0.05)
