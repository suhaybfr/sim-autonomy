"""Privileged expert driver (knows the track, signs and light states) + the episode runner.

Labels (what the CNN will learn from the camera):
  v_nom*  nominal speed from the VISIBLE road condition only (surface + lane width, VNOM_LOOKAHEAD ahead)
  kappa*  signed path curvature KAPPA_LABEL_LOOKAHEAD ahead
  omega*  v_nom* * kappa_pp, where kappa_pp is the pure-pursuit curvature from the current pose

Driving: v_target = min(v_nom*, curvature bound, sign limit, stop-sign / red-light stopping profile, v_max)
-> slew limit -> v_ref, and omega = v_ref * kappa_pp. Commands go through the real actuation path (IK ->
saturation -> PWM map) into the motor model and kinematics.
"""
import math

import numpy as np
import pandas as pd

import config as C
from control.actuation import SlewLimiter, command_wheels
from sim.motor import DriveTrain
from sim.robot import DiffDriveRobot
from sim.track import ROUGH, Track
from sim.world import World


OPEN_END_MARGIN = 1.0  # m: on an open road the run ends this far before the end of the centreline


def v_nominal(surface, width):
    v_surf = C.V_NOM_ROUGH if surface == ROUGH else C.V_NOM_SMOOTH
    v_width = float(np.interp(width, [C.NARROW_W, C.WIDE_W], [C.V_NOM_ROUGH, C.V_NOM_SMOOTH]))
    return min(v_surf, v_width)


def pure_pursuit_curvature(track: Track, s, x, y, theta, lookahead=C.PP_LOOKAHEAD):
    gx, gy = track.drive_point(s + lookahead)           # left-lane centre (driving line)
    dx, dy = gx - x, gy - y
    y_r = -math.sin(theta) * dx + math.cos(theta) * dy
    return 2.0 * y_r / max(dx * dx + dy * dy, 1e-6)


def curvature_speed_profile(track: Track, a_plan=C.A_PLAN):
    """v(s) = min(v_max, sqrt(a_y,max / (|kappa| + eps))), then a periodic backward pass so the robot can
    brake (at a_plan) before each curve."""
    v = np.minimum(C.V_MAX, np.sqrt(C.AY_MAX / (np.abs(track.lane_kappa) + C.EPS_KAPPA)))
    two_a_ds = 2 * a_plan * track.ds
    N = track.N
    for _ in range(2 if track.periodic else 1):
        for i in range(N - 1 if track.periodic else N - 2, -1, -1):
            nxt = v[(i + 1) % N]
            v[i] = min(v[i], math.sqrt(nxt * nxt + two_a_ds))
    return v


class Expert:
    def __init__(self, track: Track, world: World):
        self.tr, self.world = track, world
        self.v_curv = curvature_speed_profile(track)
        self.slew = SlewLimiter(jerk=C.JERK_MAX)
        self.speed_signs = world.of_kind("speed")
        self.stops = world.of_kind("stop")
        self.lights = world.of_kind("light")
        self.served = set()        # (oid, k): stop-sign events already completed
        self.wait_start = {}       # (oid, k) -> time the robot came to rest at that stop line
        self.light_commit = {}     # (oid, k) -> "stop" | "go", decided when the light is first seen red
        self.red_stops = set()     # (oid, k): came to rest at a red light
        self.red_runs = set()      # (oid, k): light was red but too close to stop ("go")

    def labels(self, s, x, y, theta):
        tr = self.tr
        sv = s + C.VNOM_LOOKAHEAD
        v_nom = v_nominal(int(tr.surface_at(sv)), float(tr.width_at(sv)))
        k_pp = pure_pursuit_curvature(tr, s, x, y, theta)
        return dict(v_nom_star=v_nom, kappa_star=float(tr.lane_curvature(s + C.KAPPA_LABEL_LOOKAHEAD)),
                    kappa_pp=k_pp, omega_star=v_nom * k_pp)

    def _upcoming(self, s_line, S):
        L = self.tr.length
        k = math.ceil((S - 0.05 - s_line) / L)
        return k, s_line + k * L - S

    def sign_limit(self, S):
        """Value (units) of the most recent speed sign read; NO_LIMIT before the first one (as on the Pi)."""
        L = self.tr.length
        best, value, oid = -math.inf, C.NO_LIMIT, None
        for o in self.speed_signs:
            trig = o.s - C.SIGN_READ_DIST
            k = math.floor((S - trig) / L)
            Sk = trig + k * L
            if Sk >= 0 and Sk > best:
                best, value, oid = Sk, o.value, o.oid
        return value, oid

    def step(self, t, S, s, x, y, theta, v_act):
        lab = self.labels(s, x, y, theta)
        sign_units, sign_oid = self.sign_limit(S)
        cands = {
            "nominal": lab["v_nom_star"],
            "curvature": float(self.v_curv[int(round(s / self.tr.ds)) % self.tr.N]),
            "sign": sign_units * C.ALPHA_SCALE,
            "stop_sign": math.inf,
            "red_light": math.inf,
            "vmax": C.V_MAX,
        }
        stop_state = ""
        for o in self.stops:
            k, d = self._upcoming(o.s_line, S)
            key = (o.oid, k)
            if d > C.STOP_LOOKAHEAD or key in self.served:
                continue
            dd = max(0.0, d - C.STOP_OFFSET)
            cands["stop_sign"] = min(cands["stop_sign"], math.sqrt(2 * C.A_REG * dd), C.STOP_TAPER * dd)
            if d < C.STOP_OFFSET + 0.10 and abs(v_act) < 0.02:
                t0 = self.wait_start.setdefault(key, t)
                stop_state = f"waiting {t - t0:.1f}s"
                if t - t0 >= C.STOP_SIGN_WAIT_S:
                    self.served.add(key)
                    cands["stop_sign"] = math.inf
        for o in self.lights:
            k, d = self._upcoming(o.s_line, S)
            key = (o.oid, k)
            if d > C.STOP_LOOKAHEAD:
                continue
            if o.light_state(t) == "red":
                if key not in self.light_commit:
                    can_stop = v_act * v_act / (2 * C.A_DEC) <= d - 0.02
                    self.light_commit[key] = "stop" if can_stop else "go"
                if self.light_commit[key] == "go":
                    self.red_runs.add(key)
                elif abs(v_act) < 0.02 and d < C.STOP_OFFSET + 0.10:
                    self.red_stops.add(key)
                if self.light_commit[key] == "stop":
                    dd = max(0.0, d - C.STOP_OFFSET)
                    cands["red_light"] = min(cands["red_light"], math.sqrt(2 * C.A_REG * dd), C.STOP_TAPER * dd)
            else:
                self.light_commit.pop(key, None)

        active = min(cands, key=cands.get)
        v_target = cands[active]
        v_ref = self.slew.step(v_target)
        omega = float(np.clip(v_ref * lab["kappa_pp"], -C.OMEGA_MAX, C.OMEGA_MAX))
        return dict(lab, **{f"v_{k}": v for k, v in cands.items()}, v_target=v_target, v_ref=v_ref,
                    omega_cmd=omega, active=active, sign_units=sign_units, sign_oid=sign_oid,
                    stop_state=stop_state)


def run_expert(track: Track, world: World, laps=3, pwm_map="comp", battery_sag=False, start_s=0.0,
               max_time=None, on_step=None):
    """Drive the expert for `laps` laps through the actuation path + motor model + kinematics.

    Returns (DataFrame log with one row per 20 Hz step, summary dict)."""
    L = track.length
    expert = Expert(track, world)
    p = track.drive_point(start_s)
    robot = DiffDriveRobot(p[0], p[1], float(track.heading(start_s)))
    drive = DriveTrain(battery_sag=battery_sag)
    s, idx = track.nearest(robot.x, robot.y)
    S0 = S = float(s)
    max_time = max_time or laps * L / 0.12 + 120
    h = C.DT / C.PHYSICS_SUBSTEPS
    rows, lap_times, t = [], [], 0.0
    end_S = laps * L if track.periodic else L - S0 - OPEN_END_MARGIN   # open roads: drive start -> end once
    while S - S0 < end_S and t < max_time:
        s_new, idx, e_ct, e_psi = track.errors(robot.x, robot.y, robot.theta, hint=idx)
        S += (s_new - s + L / 2) % L - L / 2
        s = s_new
        if S - S0 >= (len(lap_times) + 1) * L:
            lap_times.append(t)
        cmd = expert.step(t, S, s, robot.x, robot.y, robot.theta, robot.v)
        wh = command_wheels(cmd["v_ref"], cmd["omega_cmd"], pwm_map)
        row = dict(t=t, x=robot.x, y=robot.y, theta=robot.theta, s=s, S=S - S0, e_ct=e_ct, e_psi=e_psi,
                   width=float(track.width_at(s)), surface=int(track.surface_at(s)), **cmd, **wh)
        if on_step is not None:
            on_step(t, robot, row)
        for j in range(C.PHYSICS_SUBSTEPS):
            v_l, v_r, vb = drive.step(t + j * h, wh["duty_L"], wh["dir_L"], wh["duty_R"], wh["dir_R"], h)
            robot.step(v_l, v_r, h)
        row.update(vL_act=v_l, vR_act=v_r, v_act=robot.v, omega_act=robot.omega, v_batt=vb)
        rows.append(row)
        t += C.DT
    if S - S0 >= end_S and len(lap_times) < (laps if track.periodic else 1):
        lap_times.append(t)
    df = pd.DataFrame(rows)
    df["a_lat"] = df.v_act * df.omega_act
    off = (df.e_ct.abs() > df.width / 2).to_numpy()
    summary = dict(
        seed=track.seed, length_m=L, laps_done=len(lap_times), laps_target=laps if track.periodic else 1,
        lap_times_s=[round(b - a, 1) for a, b in zip([0.0] + lap_times[:-1], lap_times)],
        sim_time_s=round(t, 1), steps=len(df),
        mean_abs_ect_cm=100 * df.e_ct.abs().mean(), max_abs_ect_cm=100 * df.e_ct.abs().max(),
        lane_departures=int(np.sum(off[1:] & ~off[:-1]) + off[0]),
        max_abs_alat=df.a_lat.abs().max(), pct_alat_over=100 * (df.a_lat.abs() > C.AY_MAX).mean(),
        speed_rmse_cmd_vs_act=float(np.sqrt(((df.v_ref - df.v_act) ** 2).mean())),
        stop_sign_stops=len(expert.served),
        red_light_stops=len(expert.red_stops), red_light_go_through=len(expert.red_runs),
    )
    return df, summary
