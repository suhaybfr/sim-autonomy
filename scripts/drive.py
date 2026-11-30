"""Driver mode: YOU control the throttle (W/S/Space, like the Pi), the robot steers itself, and the system caps
your speed from what YOLO actually detects (the Pi's parsing + debounce + latch), plus the curvature bound.

    python scripts/drive.py                          # track 7, live window, YOLO on the original weights
    python scripts/drive.py --seed 3 --pwm_map pi_linear

Keys (click the window first): W +5 units, S -5 units, Space = 0 (as on the Pi; units are km/h-style, 0-120,
v = units/120 m/s); P pause; G toggle ground-truth boxes; Q / Esc quit.

Headless / scripted (for evidence and tests):
    python scripts/drive.py --no_window --throttle "0:120" --laps 2 --video results/driver/floor_it.mp4 --record floor_it.rrd

Hardware in the loop (pi/hil_server.py running on the Pi):
    python scripts/drive.py --hil left --pi_url http://192.168.1.22:5000 --rerun_live
  each step the LEFT wheel's duty + direction also go to the Pi, which drives a real motor on L298N channel A; the sim's
  motor model keeps running in parallel. With an LM393 sensor the measured left-wheel speed is logged next to the
  simulated one (CSV + Rerun). Kinematics still use the SIMULATED wheels (the real motor is on the bench, not on a robot).
  HIL runs are always paced to the wall clock. --motor_calib loads a calibration from scripts/calibrate_motor.py.

Supervisor: v_cmd = min(v_user, v_sign, v_curv, v_max) -> slew limit -> v_ref (paper Eq. 5/6 with v_user in place of
v_nom, as Section III-D allows). omega forced to 0 while v_sign = 0.

Steering (--steer, default cnn): the multi-task CNN (weights/mtcnn_kwin.pt) on the camera ROI, exactly as in run.py's
default scaled mode: omega = omega_hat * v_ref / v_nom_hat, and the curvature bound uses the CNN's kappa_hat (+ its
sigma with --uncert off, as in run.py). --steer gt = the old stand-in (the expert's pure pursuit on the true driving
line + true curvature 0.3 m ahead), labelled on screen. Everything else (YOLO, the latch, slew, IK, Eq. 8/9 PWM, motor
model, kinematics) is the real code path.
"""
import argparse
import math
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2
import numpy as np
import pandas as pd

import config as C
from control.actuation import SlewLimiter, command_wheels
from control.hil import HilClient, rpm_to_wheel_speed
from control.regulatory import SignLatch
from sim.camera import Camera
from sim.expert import Expert, pure_pursuit_curvature
from sim.motor import DriveTrain
from sim.overlay import MapPanel, draw, pwm_text, speed_text, yolo_detections
from sim.roads import make_road
from sim.robot import DiffDriveRobot
from sim.signs import SignBank
from sim.track import Track
from sim.world import World

PANEL_H = 120
STEP_UNITS = 5  # [PI] keyboard STEP_SIZE = 5


class Quit(Exception):
    pass


def parse_schedule(s):
    """'0:60,20:120,45:0' -> [(0, 60), (20, 120), (45, 0)] (sim seconds : units)."""
    return sorted((float(a), float(b)) for a, b in (p.split(":") for p in s.split(",")))


class DriverSim:
    def __init__(self, seed, split="eval", weights=None, signs="yolo", curv=True, pwm_map="comp", battery_sag=False,
                 latch_mode="immediate", hil=None, rec=None, steer="cnn", cnn_path=None):
        self.tr, self.world = make_road(seed)
        self.cam = Camera(self.tr, self.world, SignBank(split))
        self.expert = Expert(self.tr, self.world)  # only used for the TRUE posted limit (compliance), not for control
        self.signs, self.curv, self.pwm_map = signs, curv, pwm_map
        self.model = None
        if signs == "yolo":
            from ultralytics import YOLO
            default = os.path.join(ROOT, "weights", "yolo_signs_mix.pt")   # step (c): sim + real fine-tune
            if not os.path.exists(default):
                default = os.path.join(ROOT, "weights", "yolo_signs.pt")
            self.weights = weights or default
            self.model = YOLO(self.weights, task="detect")
        # closed tracks: start 2.5 m before the start line so a sign just after it is visible before it is passed
        s0 = self.tr.length - 2.5 if self.tr.periodic else 0.0
        p = self.tr.drive_point(s0)
        self.robot = DiffDriveRobot(p[0], p[1], float(self.tr.heading(s0)))
        self.drive = DriveTrain(battery_sag=battery_sag)
        self.s, self.idx = self.tr.nearest(self.robot.x, self.robot.y)
        self.S0 = self.S = self.s
        self.slew = SlewLimiter(jerk=C.JERK_MAX)
        self.latch = SignLatch(latch_mode=latch_mode)
        self.steer, self.cnn = steer, None
        if steer == "cnn":
            from models.mtcnn import load as load_cnn, predict_roi
            self.cnn, _ = load_cnn(cnn_path or os.path.join(ROOT, "weights", "mtcnn_kwin.pt"))
            predict_roi(self.cnn, np.zeros((C.ROI_H, C.ROI_W, 3), np.uint8))   # CUDA warm-up
        self.t = 0.0
        self.rows = []
        self.hil, self.rec, self.seq = hil, rec, 0

    def step(self, user_units):
        tr, r = self.tr, self.robot
        L = tr.length
        s_new, self.idx, e_ct, e_psi = tr.errors(r.x, r.y, r.theta, hint=self.idx)
        self.S += (s_new - self.s + L / 2) % L - L / 2
        self.s = s_new
        img, labels = self.cam.render(r.x, r.y, r.theta, self.t)
        t0 = time.perf_counter()
        if self.model is not None:
            dets = yolo_detections(self.model, img)
        else:
            dets = [dict(name=l["name"], conf=1.0, box=l["box"]) for l in labels]
        yolo_ms = 1000 * (time.perf_counter() - t0)
        reg = self.latch.update(dets, self.t, r.v, v_cmd=self.slew.value)

        v_user = user_units * C.ALPHA_SCALE
        kappa_true = float(tr.lane_curvature(s_new + C.KAPPA_LABEL_LOOKAHEAD))
        pred, cnn_ms = None, math.nan
        if self.cnn is not None:
            from models.mtcnn import predict_roi, roi_from_frame
            t0 = time.perf_counter()
            pred = predict_roi(self.cnn, roi_from_frame(img))
            cnn_ms = 1000 * (time.perf_counter() - t0)
            kappa_hat = pred["kappa"]
        else:
            kappa_hat = kappa_true  # STAND-IN (--steer gt)
        cands = {"driver": v_user, "sign": reg["v_sign"],
                 "curvature": math.sqrt(C.AY_MAX / (abs(kappa_hat) + C.EPS_KAPPA)) if self.curv else math.inf,
                 "vmax": C.V_MAX}
        active = min(cands, key=cands.get)
        if cands[active] == v_user and v_user <= min(cands.values()) + 1e-9:
            active = "driver"
        v_cmd = cands[active]
        v_ref = self.slew.step(v_cmd)
        if pred is not None:   # run.py's default "scaled" yaw mode
            omega_raw = pred["omega"] * v_ref / max(pred["v_nom"], 0.05)
        else:
            omega_raw = v_ref * pure_pursuit_curvature(tr, s_new, r.x, r.y, r.theta)  # STAND-IN steering (--steer gt)
        omega = 0.0 if reg["v_sign"] <= 1e-9 else float(np.clip(omega_raw, -C.OMEGA_MAX, C.OMEGA_MAX))
        wh = command_wheels(v_ref, omega, self.pwm_map)
        hil = self.hil.send(wh["duty_L"], wh["dir_L"], self.seq) if self.hil is not None else None
        self.seq += 1
        true_units = self.true_limit(self.S)
        h = C.DT / C.PHYSICS_SUBSTEPS
        for j in range(C.PHYSICS_SUBSTEPS):
            v_l, v_r, vb = self.drive.step(self.t + j * h, wh["duty_L"], wh["dir_L"], wh["duty_R"], wh["dir_R"], h)
            r.step(v_l, v_r, h)
        lights = {o.oid: o.light_state(self.t) for o in self.world.of_kind("light")}
        hil_cols = {}
        if hil is not None:
            v_meas = rpm_to_wheel_speed(hil.get("rpm"), wh["dir_L"]) if hil.get("ok") else None
            hil_cols = dict(hil_ok=bool(hil.get("ok")), hil_rtt_ms=hil["rtt_ms"], hil_rpm=hil.get("rpm"),
                            v_meas_L=v_meas, v_sim_L=self.drive.left.v, hil_watchdog_trips=hil.get("watchdog_trips"))
        row = dict(t=self.t, x=r.x, y=r.y, theta=r.theta, s=s_new, S=self.S - self.S0, e_ct=e_ct, e_psi=e_psi, user_units=user_units,
                   v_user=v_user, v_sign=reg["v_sign"], latched_limit=reg["limit"], reg_mode=reg["mode"], d_line_est=reg["d_line"],
                   v_curv=cands["curvature"], kappa_true=kappa_true, v_cmd=v_cmd, steer=self.steer, cnn_ms=cnn_ms,
                   kappa_true_win=float(np.mean([tr.lane_curvature(s_new + d) for d in np.linspace(0.3, 1.3, 11)])),
                   a_lat=r.v * r.omega, width=float(tr.width_at(s_new)),
                   **(dict(v_nom_hat=pred["v_nom"], omega_hat=pred["omega"], kappa_hat=pred["kappa"],
                           sigma_kappa=pred["sigma_kappa"], consistency_resid=abs(pred["omega"] - pred["v_nom"] * pred["kappa"]))
                      if pred is not None else dict(kappa_hat_gt=kappa_hat)), v_ref=v_ref, active=active,
                   capped=active != "driver" and v_user > v_cmd + 1e-9, omega_cmd=omega, v_act=r.v, omega_act=r.omega,
                   true_limit_units=true_units, pending=str(reg["pending"]), vL_cmd=wh["vL_cmd"], v_ref_=v_ref, true_limit=true_units * C.ALPHA_SCALE, yolo_ms=yolo_ms,
                   n_dets=len(dets), v_batt=vb, **{k: wh[k] for k in ("duty_L", "duty_R", "dir_L", "dir_R")},
                   lights=" ".join(f"TL{k}:{v[0].upper()}" for k, v in lights.items()), reg_text=reg["text"], **hil_cols)
        self.rows.append(row)
        self.t += C.DT
        return img, labels, dets, row

    def true_limit(self, S):
        """Posted limit in force at progress S: the most recent speed sign the CAMERA has passed (limits apply at the sign)."""
        L = self.tr.length
        best, value = -math.inf, C.NO_LIMIT
        for o in self.expert.speed_signs:
            k = math.floor((S + C.CAM_X_OFFSET - o.s) / L)
            Sk = o.s + k * L
            if Sk >= self.S0 - 1e-9 and Sk > best:
                best, value = Sk, o.value
        return value

    def laps_done(self):
        if not self.tr.periodic:  # open road: 1.0 when the end is reached
            return (self.S - self.S0) / (self.tr.length - self.S0 - 1.0)
        return (self.S - self.S0) / self.tr.length


def bottom_panel(row, events, w=C.CAM_W):
    p = np.full((PANEL_H, w, 3), 24, np.uint8)
    capped = row["capped"]
    src = {"sign": f"SIGN ({row['reg_text']})", "curvature": "CURVATURE", "vmax": "V_MAX"}.get(row["active"], "")
    col = (60, 60, 255) if capped else (90, 220, 90)
    msg = (f"YOU {row['user_units']:.0f} km/h-eq ({row['v_user']:.2f} m/s) -> CAPPED by {src}" if capped
           else f"YOU {row['user_units']:.0f} km/h-eq ({row['v_user']:.2f} m/s) -> OK, within limits")
    cv2.putText(p, msg, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
    # speed bars on a common 0..1 m/s scale
    x0, x1 = 120, w - 20
    def bar(y, v, colour, label):
        cv2.putText(p, label, (8, y + 9), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)
        cv2.rectangle(p, (x0, y), (x1, y + 10), (60, 60, 60), -1)
        cv2.rectangle(p, (x0, y), (x0 + int((x1 - x0) * min(max(v, 0), 1)), y + 10), colour, -1)
    bar(36, row["v_user"], (230, 140, 40), "you")
    bar(52, row["v_ref"], (90, 220, 90), "commanded")
    bar(68, row["v_act"], (235, 235, 235), "actual")
    for v, c in ((row["v_sign"], (60, 60, 255)), (min(row["v_curv"], 1.0), (40, 200, 230))):
        xv = x0 + int((x1 - x0) * min(v, 1))
        cv2.line(p, (xv, 32), (xv, 82), c, 2)
    cv2.putText(p, "red = sign limit, yellow = curvature limit", (x1 - 300, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.34,
                (170, 170, 170), 1, cv2.LINE_AA)
    cv2.putText(p, f"actual {speed_text(row['v_act'])}   " + pwm_text(row), (8, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                (200, 220, 255), 1, cv2.LINE_AA)
    for i, (t, e) in enumerate(events[-1:]):
        cv2.putText(p, f"last event t={t:.1f}s: {e}", (8, 114), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 120), 1,
                    cv2.LINE_AA)
    return p


def compose(sim, img, labels, dets, row, show_gt, mp):
    hud = [f"t={row['t']:5.1f}s  v={row['v_act']:.2f} m/s  {row['lights']}  YOLO {row['yolo_ms']:.0f} ms",
           (f"CNN steering: w^ {row['omega_hat']:+.2f} rad/s  k^ {row['kappa_hat']:+.2f}/m  v_nom^ {row['v_nom_hat']:.2f}  ({row['cnn_ms']:.1f} ms)"
            if row["steer"] == "cnn" else "steering + curvature bound: GROUND-TRUTH STAND-INS (--steer gt)")]
    from sim.cnn_viz import draw_cnn   # CNN's steering path + road curvature on the road (true lane centre with G)
    cam = draw(draw_cnn(img, row, sim.tr, truth=show_gt), labels if show_gt else [], hud, dets if sim.model is not None else None)
    left = np.vstack([cam, bottom_panel(row, sim.latch.events)])
    right = mp.render(row["x"], row["y"], row["theta"], row["t"], row["v_act"])
    return np.hstack([left, right])


def summarise(df, sim):
    over = df.v_act > df.true_limit * 1.05 + 1e-9
    moving = df.v_act.abs() > 0.02
    return dict(
        sim_time_s=round(df.t.iloc[-1] + C.DT, 1), laps=round(sim.laps_done(), 2),
        pct_time_capped=round(100 * df.capped.mean(), 1),
        capped_by={k: round(100 * v, 1) for k, v in df[df.capped].active.value_counts(normalize=True).items()},
        sign_compliance_pct=round(100 * (1 - over.mean()), 1),
        over_limit_time_s=round(over.sum() * C.DT, 2),
        mean_speed_moving=round(df.v_act[moving].mean(), 3),
        latch_events=len(sim.latch.events),
        max_abs_ect_cm=round(100 * df.e_ct.abs().max(), 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--road", default=None, help="osm:<key> to drive a real OpenStreetMap road (e.g. osm:b500_black_forest)")
    ap.add_argument("--split", default="eval", choices=["train", "eval"])
    ap.add_argument("--signs", default="yolo", choices=["yolo", "gt"], help="regulatory input: YOLO or ground truth")
    ap.add_argument("--weights", default=None, help="YOLO weights (default weights/yolo_signs_mix.pt, the sim+real fine-tune)")
    ap.add_argument("--no_curv", action="store_true")
    ap.add_argument("--pwm_map", default="comp", choices=list(C.PWM_MAPS))
    ap.add_argument("--battery_sag", action="store_true")
    ap.add_argument("--latch", default="range", choices=["immediate", "range"],
                    help="immediate = brief/Eq. 1 literally; range = act at the sign / stop at the line using range from "
                         "the known sign size (default for driver mode)")
    ap.add_argument("--throttle", default=None, help="scripted throttle 't:units,...' (otherwise keyboard)")
    ap.add_argument("--laps", type=float, default=3)
    ap.add_argument("--max_time", type=float, default=600)
    ap.add_argument("--steer", default="cnn", choices=["cnn", "gt"],
                    help="cnn = the multi-task CNN steers (scaled mode, as run.py); gt = the old ideal-path stand-in")
    ap.add_argument("--cnn", default=None, help="CNN weights (default weights/mtcnn_kwin.pt)")
    ap.add_argument("--no_window", action="store_true")
    ap.add_argument("--video", default=None, help="write an mp4 of the panels")
    ap.add_argument("--record", default=None, help="write a Rerun .rrd of the full dashboard (replay: rerun file.rrd)")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--hil", choices=["left"], default=None, help="send the left wheel's PWM to a real motor on the Pi")
    ap.add_argument("--pi_url", default="http://192.168.1.22:5000", help="pi/hil_server.py address ([PI] config IP:port)")
    ap.add_argument("--rerun_live", action="store_true", help="stream the dashboard to a live Rerun viewer")
    ap.add_argument("--web", nargs="?", const=8050, type=int, default=None,
                    help="live web dashboard at http://127.0.0.1:PORT (default 8050); W/S/Space also work in the browser")
    ap.add_argument("--motor_calib", default=None, help="calibration JSON from scripts/calibrate_motor.py")
    a = ap.parse_args()
    if a.no_window and a.throttle is None:
        ap.error("--no_window needs --throttle")

    if a.motor_calib:
        from control.motor_calib import load_calibration
        cal = load_calibration(a.motor_calib)["left"]
        print(f"motor calibration loaded: left u_min {cal['u_min']:.3f}, tau {cal['tau'] * 1000:.0f} ms, v_full {cal['v_full']:.2f} m/s")
    hil = None
    if a.hil:
        hil = HilClient(a.pi_url)
        print("Pi:", hil.status())
    rec = None
    if a.record or a.rerun_live:
        import dashboard
        rec = dashboard.Recorder(a.record, {"mode": "DRIVER (W/S throttle)", **{k: v for k, v in vars(a).items() if v not in (None, False)}},
                                 live=a.rerun_live)
    sim = DriverSim(a.road or a.seed, a.split, a.weights, a.signs, not a.no_curv, a.pwm_map, a.battery_sag, a.latch, hil,
                    steer=a.steer, cnn_path=a.cnn)
    web = None
    if a.web:
        import webdash
        web = webdash.WebDash({"mode": "DRIVER (W/S throttle)", **{k: v for k, v in vars(a).items() if v not in (None, False)}}, port=a.web)
    mp = MapPanel(sim.tr, sim.world, sim.cam.pyr[0], size=C.CAM_H + PANEL_H)
    sched = parse_schedule(a.throttle) if a.throttle else None
    user = 0.0
    paused, show_gt = False, False
    win = "Driver mode: W/S throttle, Space = 0, P pause, G GT boxes, Q quit"
    vw = None
    if a.video:
        os.makedirs(os.path.dirname(os.path.abspath(a.video)), exist_ok=True)
        vw = cv2.VideoWriter(a.video, cv2.VideoWriter_fourcc(*"mp4v"), C.CONTROL_HZ,
                             (C.CAM_W + C.CAM_H + PANEL_H, C.CAM_H + PANEL_H))
    if not a.no_window:
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    t_wall0, n_ev = time.perf_counter(), 0
    try:
        target_laps = a.laps if sim.tr.periodic else 1.0
        while sim.laps_done() < target_laps and sim.t < a.max_time:
            if sched:
                user = [u for (ts, u) in sched if ts <= sim.t + 1e-9][-1]
            img, labels, dets, row = sim.step(user)
            if rec is not None:
                rec.log_step(img, dets, row, sim.tr, sim.world)
            if web is not None:
                web.push(img, dets, row, sim.tr, events=sim.latch.events,
                         map_img=mp.render(row["x"], row["y"], row["theta"], row["t"], row["v_act"]) if sim.rows and len(sim.rows) % 2 == 0 else None)
                if sched is None:
                    for k in web.take_keys():
                        user = {"w": min(C.X_MAX, user + STEP_UNITS), "s": max(0.0, user - STEP_UNITS), " ": 0.0}[k]
            for t, e in sim.latch.events[n_ev:]:
                print(f"  t={t:6.1f}s  {e}")
            n_ev = len(sim.latch.events)
            if not a.no_window or vw is not None:
                frame = compose(sim, img, labels, dets, row, show_gt, mp)
            if vw is not None:
                vw.write(frame)
            if a.no_window:
                if hil is not None or web is not None:  # real motor / live web view: pace to the wall clock
                    time.sleep(max(0.0, t_wall0 + sim.t - time.perf_counter()))
                continue
            while True:
                cv2.imshow(win, frame)
                wait = max(1, int(1000 * (t_wall0 + sim.t - time.perf_counter())))
                key = cv2.waitKey(30 if paused else min(wait, 50)) & 0xFF
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1 or key in (ord("q"), 27):
                    raise Quit
                if sched is None:
                    if key == ord("w"):
                        user = min(C.X_MAX, user + STEP_UNITS)
                    elif key == ord("s"):
                        user = max(0.0, user - STEP_UNITS)
                    elif key == ord(" "):
                        user = 0.0
                if key == ord("p"):
                    paused = not paused
                    t_wall0 = time.perf_counter() - sim.t
                elif key == ord("g"):
                    show_gt = not show_gt
                if not paused and time.perf_counter() >= t_wall0 + sim.t:
                    break
    except Quit:
        pass
    finally:
        if hil is not None:
            hil.stop()
            print(f"HIL: {hil.ok}/{hil.sent} commands answered, {hil.miss} misses")
        if vw is not None:
            vw.release()
            from sim.video import to_h264
            to_h264(a.video)
        if rec is not None:
            rec.close()
        if not a.no_window:
            cv2.destroyAllWindows()
    df = pd.DataFrame(sim.rows)
    if a.csv:
        df.to_csv(a.csv, index=False)
    print(summarise(df, sim))
    if web is not None:
        web.finish(hold=True)
    return df, sim


if __name__ == "__main__":
    main()
