"""Phase 5 closed loop: camera -> YOLO + multi-task CNN -> supervisor -> IK / Eq. 8 / Eq. 9 -> gpiozero MOCK pins ->
read back -> motor model -> kinematics. Every value comes from the simulator, real model inference or controller code.

    python run.py --track_seed 7 --yaw curv                 # live window
    python run.py --track_seed 7 --yaw raw --headless --laps 1 --csv out.csv
    python run.py --road osm:b500_black_forest --yaw curv
Flags: --yaw {raw,scaled,curv}  --no_curv  --no_yolo  --uncert  --battery_sag  --lighting_shift  --latency_ms  --jitter_ms
       --record out.rrd  --headless  --laps N  --pwm_map {comp,pi_linear}  --latch {range,immediate}  --cnn  --yolo
Perception messages are delayed by --latency_ms +- --jitter_ms (Pi <-> laptop split); the watchdog zeroes the PWM when
the newest message is older than 300 ms.
"""
import argparse
import json
import math
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import cv2
import numpy as np
import pandas as pd

import config as C
from control.actuation import command_wheels
from control.gpio_actuator import MockGpioActuator
from control.messaging import DelayLine, Watchdog
from control.regulatory import SignLatch
from control.supervisor import YAW_MODES, Supervisor
from models.mtcnn import load as load_cnn, roi_from_frame
from sim.cnn_viz import draw_cnn
from sim.camera import Camera, Photometric
from sim.expert import pure_pursuit_curvature  # noqa: F401  (kept for parity with the expert; not used for control)
from sim.metrics import posted_limit, summarise
from sim.motor import DriveTrain
from sim.overlay import MapPanel, draw, pwm_text, speed_text, yolo_detections
from sim.roads import make_road
from sim.robot import DiffDriveRobot
from sim.signs import SignBank

LIGHTING_SHIFT = Photometric(brightness=-0.15, contrast=0.8, blur_sigma=0.6, noise_sigma=4.0, seed=11)  # [SIM] dusk-ish
LOST_MARGIN = 0.25   # m beyond the road edge -> the run is declared lost


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--track_seed", type=int, default=7)
    ap.add_argument("--road", default=None, help="osm:<key> to drive a real OpenStreetMap road")
    ap.add_argument("--yaw", default="scaled", choices=YAW_MODES, help="default scaled: best in Phase 5 (brief demo used curv)")
    ap.add_argument("--gt_signs", action="store_true", help="ground-truth sign/light labels instead of YOLO (isolates perception)")
    ap.add_argument("--no_curv", action="store_true")
    ap.add_argument("--no_yolo", action="store_true")
    ap.add_argument("--uncert", action="store_true")
    ap.add_argument("--battery_sag", action="store_true")
    ap.add_argument("--lighting_shift", action="store_true")
    ap.add_argument("--latency_ms", type=float, default=0.0)
    ap.add_argument("--jitter_ms", type=float, default=0.0)
    ap.add_argument("--record", default=None, help="write a Rerun .rrd (replay: rerun file.rrd)")
    ap.add_argument("--rerun_live", action="store_true", help="stream to a live Rerun viewer")
    ap.add_argument("--web", nargs="?", const=8050, type=int, default=None, help="live web dashboard at http://127.0.0.1:PORT (default 8050)")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--laps", type=float, default=1)
    ap.add_argument("--max_time", type=float, default=300)
    ap.add_argument("--pwm_map", default="comp", choices=list(C.PWM_MAPS))
    ap.add_argument("--latch", default="range", choices=["range", "immediate"])
    ap.add_argument("--cnn", default=os.path.join(ROOT, "weights", "mtcnn_kwin.pt"))
    ap.add_argument("--yolo", default=os.path.join(ROOT, "weights", "yolo_signs_mix.pt"))
    ap.add_argument("--seed", type=int, default=0, help="run seed: light phases, small start offset, latency jitter")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--video", default=None, help="write an mp4 of camera + map")
    ap.add_argument("--summary", default=None, help="write the summary JSON here")
    return ap.parse_args(argv)


def run(a, on_frame=None):
    tr, world = make_road(a.road or a.track_seed)
    cam = Camera(tr, world, SignBank("eval"))
    yolo = None
    if not a.no_yolo and not a.gt_signs:
        from ultralytics import YOLO
        yolo = YOLO(a.yolo, task="detect")
    cnn, ck = load_cnn(a.cnn)
    latch = SignLatch(latch_mode=a.latch)
    sup = Supervisor(yaw=a.yaw, use_curv=not a.no_curv, uncert=a.uncert)
    act = MockGpioActuator()
    drive = DriveTrain(battery_sag=a.battery_sag)
    s0 = tr.length - 2.5 if tr.periodic else 0.0
    p = tr.drive_point(s0)
    robot = DiffDriveRobot(p[0], p[1], float(tr.heading(s0)))
    if a.seed:   # run-to-run variety: traffic-light phases + a small start offset (lateral +-5 cm, heading +-5 deg)
        srng = np.random.default_rng([a.seed, 77])
        for o in world.of_kind("light"):
            o.light_phase = float((o.light_phase + srng.uniform(0, o.light_period)) % o.light_period)
        psi0 = float(tr.heading(s0))
        lat = srng.uniform(-0.05, 0.05)
        robot.x, robot.y = p[0] - math.sin(psi0) * lat, p[1] + math.cos(psi0) * lat
        robot.theta = psi0 + math.radians(srng.uniform(-5, 5))
    s, idx = tr.nearest(robot.x, robot.y)
    S_abs = S0 = float(s) if not tr.periodic else float(s - tr.length)   # start 2.5 m before the start line
    delay, wd = DelayLine(a.latency_ms, a.jitter_ms, a.seed), Watchdog()
    speed_signs = world.of_kind("speed")
    L = tr.length
    target = a.laps if tr.periodic else 1.0
    end_S = (S0 + target * L) if tr.periodic else (L - 1.0)
    h = C.DT / C.PHYSICS_SUBSTEPS
    rows, t, step, lost, out, wh = [], 0.0, 0, False, None, None
    # warm-up (first CUDA calls are slow; not part of the loop-rate measurement)
    if yolo is not None:
        yolo_detections(yolo, np.zeros((C.CAM_H, C.CAM_W, 3), np.uint8))
    from models.mtcnn import predict_roi
    predict_roi(cnn, np.zeros((C.ROI_H, C.ROI_W, 3), np.uint8))
    try:
        while S_abs < end_S and t < a.max_time and not lost:
            t_loop = time.perf_counter()
            s_new, idx, e_ct, e_psi = tr.errors(robot.x, robot.y, robot.theta, hint=idx)
            S_abs += (s_new - s + L / 2) % L - L / 2 if tr.periodic else (s_new - s)
            s = s_new
            # ---- perception (captured now, delivered after the emulated link delay)
            frame, gt_labels = cam.render(robot.x, robot.y, robot.theta, t)
            if a.lighting_shift:
                frame = LIGHTING_SHIFT.apply(frame, step)
            t0 = time.perf_counter()
            if a.gt_signs:
                dets = [dict(name=l["name"], conf=1.0, box=l["box"], cls=l["cls"]) for l in gt_labels]
            else:
                dets = yolo_detections(yolo, frame) if yolo is not None else []
            yolo_ms = 1000 * (time.perf_counter() - t0)
            t0 = time.perf_counter()
            pred = predict_roi(cnn, roi_from_frame(frame))
            cnn_ms = 1000 * (time.perf_counter() - t0)
            delay.push(t, dict(dets=dets, cnn=pred))
            # ---- controller
            msg = delay.poll(t)
            stale = wd.check(t, msg[0] if msg else None)
            latch_event = ""
            if stale:
                act.stop()
                sup.reset_speed(0.0)
                reg = latch.state()
                out = None
            else:
                tc, payload, new = msg
                n_ev = len(latch.events)
                if new:
                    latch.update(payload["dets"], t, robot.v, v_cmd=sup.slew.value)
                latch_event = " | ".join(e for _, e in latch.events[n_ev:])
                reg = latch.state()
                out = sup.step(payload["cnn"], reg["v_sign"])
                wh = command_wheels(out["v_ref"], out["omega_cmd"], a.pwm_map)
                act.apply(wh["duty_L"], wh["dir_L"], wh["duty_R"], wh["dir_R"])
            d_l, dir_l, d_r, dir_r = act.read()           # what the pins actually carry
            for j in range(C.PHYSICS_SUBSTEPS):
                v_l, v_r, vb = drive.step(t + j * h, d_l, dir_l, d_r, dir_r, h)
                robot.step(v_l, v_r, h)
            loop_ms = 1000 * (time.perf_counter() - t_loop)
            true_units = posted_limit(tr, speed_signs, S_abs, S0)
            w_here = float(tr.width_at(s))
            lost = abs(e_ct) > w_here / 2 + LOST_MARGIN
            row = dict(t=t, x=robot.x, y=robot.y, theta=robot.theta, s=s, S_abs=S_abs, laps=(S_abs - S0) / L if tr.periodic
                       else min(1.0, (S_abs - S0) / (end_S - S0)), e_ct=e_ct, e_psi=e_psi, width=w_here,
                       kappa_true=float(tr.lane_curvature(s + C.KAPPA_LABEL_LOOKAHEAD)),
                       kappa_true_win=float(np.mean([tr.lane_curvature(s + d) for d in np.linspace(0.3, 1.3, 11)])),
                       v_nom_hat=pred["v_nom"], omega_hat=pred["omega"], kappa_hat=pred["kappa"], sigma_kappa=pred["sigma_kappa"],
                       v_sign=reg["v_sign"], latched_limit=reg["limit"], reg_mode=reg["mode"], reg_text=reg["text"],
                       v_curv=out["v_curv"] if out else math.nan, v_cmd=out["v_cmd"] if out else 0.0,
                       v_ref=out["v_ref"] if out else 0.0, active=out["active"] if out else "watchdog",
                       omega_cmd=out["omega_cmd"] if out else 0.0, consistency_resid=out["consistency_resid"] if out else math.nan,
                       vL_cmd=wh["vL_cmd"] if out else 0.0, vR_cmd=wh["vR_cmd"] if out else 0.0,
                       duty_L=d_l, dir_L=dir_l, duty_R=d_r, dir_R=dir_r, vL_act=v_l, vR_act=v_r, v_act=robot.v,
                       omega_act=robot.omega, a_lat=robot.v * robot.omega, v_batt=vb,
                       true_limit_units=true_units, true_limit=true_units * C.ALPHA_SCALE, watchdog=stale,
                       msg_age_ms=1000 * (t - msg[0]) if msg else math.nan, yolo_ms=yolo_ms, cnn_ms=cnn_ms, loop_ms=loop_ms,
                       n_dets=len(dets), lost=lost, pending=str(reg.get("pending")), latch_event=latch_event,
                       lights=" ".join(f"TL{o.oid}:{o.light_state(t)[0].upper()}" for o in world.of_kind("light")))
            rows.append(row)
            if on_frame is not None:
                on_frame(frame, dets, row, tr, world)
            t += C.DT
            step += 1
    finally:
        act.close()
        from gpiozero import Device
        Device.pin_factory.reset()
    df = pd.DataFrame(rows)
    if a.csv:
        df.to_csv(a.csv, index=False)          # save the log BEFORE the analysis, so an analysis bug never loses a run
    summ = summarise(df, tr, world, target)
    summ.update(track=a.road or a.track_seed, yaw=a.yaw, cnn=os.path.basename(a.cnn),
                yolo="GT" if a.gt_signs else (None if a.no_yolo else os.path.basename(a.yolo)),
                latch_events=len(latch.events), watchdog_trips=wd.trips)
    return df, summ, latch.events


def main():
    a = parse()
    recorder = None
    if a.record or a.rerun_live:
        import dashboard  # Phase 6
        recorder = dashboard.Recorder(a.record, {k: v for k, v in vars(a).items() if v not in (None, False)}, live=a.rerun_live)
    win, mp = "sim-autonomy closed loop (q quit)", None
    state = dict(t_wall0=None)
    web = None
    if a.web:
        import webdash
        web = webdash.WebDash({"mode": "AUTONOMOUS", **{k: v for k, v in vars(a).items() if v not in (None, False)}}, port=a.web)

    def on_frame(frame, dets, row, tr, world):
        nonlocal mp
        if recorder is not None:
            recorder.log_step(frame, dets, row, tr, world)
        if web is not None:
            if mp is None:
                mp = MapPanel(tr, world, _tex(tr, world))
            if state["t_wall0"] is None:
                state["t_wall0"] = time.perf_counter()
            web.push(frame, dets, row, tr, map_img=mp.render(row["x"], row["y"], row["theta"], row["t"], row["v_act"])
                     if int(round(row["t"] / C.DT)) % 2 == 0 else None)
            if a.headless:   # headless + web: pace to the wall clock so the page is watchable
                time.sleep(max(0.0, state["t_wall0"] + row["t"] - time.perf_counter()))
        if a.headless and not a.video:
            return
        if mp is None or "vw_done" not in state:
            mp = mp or MapPanel(tr, world, _tex(tr, world))
            state["vw_done"] = True
            state["t_wall0"] = state["t_wall0"] or time.perf_counter()
            if a.video:
                os.makedirs(os.path.dirname(os.path.abspath(a.video)), exist_ok=True)
                state["vw"] = cv2.VideoWriter(a.video, cv2.VideoWriter_fourcc(*"mp4v"), C.CONTROL_HZ,
                                              (C.CAM_W + C.CAM_H, C.CAM_H))
        hud = [f"t={row['t']:5.1f}s yaw={a.yaw}  v={speed_text(row['v_act'])}  limit {row['reg_text']}  active={row['active']}",
               f"CNN: v_nom {speed_text(row['v_nom_hat'])}  k {row['kappa_hat']:+.2f}/m  w {row['omega_hat']:+.2f} rad/s  "
               f"e_ct {100 * row['e_ct']:+.1f} cm  {row['lights']}",
               pwm_text(row)]
        img = np.hstack([draw(draw_cnn(frame, row), [], hud, dets), mp.render(row["x"], row["y"], row["theta"], row["t"], row["v_act"])])
        if a.video:
            state["vw"].write(img)
        if a.headless:
            return
        cv2.imshow(win, img)
        wait = max(1, int(1000 * (state["t_wall0"] + row["t"] - time.perf_counter())))
        if cv2.waitKey(min(wait, 50)) & 0xFF in (ord("q"), 27):
            raise KeyboardInterrupt

    try:
        df, summ, events = run(a, on_frame)
    except KeyboardInterrupt:
        print("quit")
        return
    finally:
        if not a.headless:
            cv2.destroyAllWindows()
        if recorder is not None:
            recorder.close()
        if state.get("vw") is not None:
            state["vw"].release()
            from sim.video import to_h264
            to_h264(a.video)
    for t, e in events:
        print(f"  t={t:6.1f}s  {e}")
    if a.csv:
        df.to_csv(a.csv, index=False)
    if a.summary:
        json.dump(summ, open(a.summary, "w"), indent=1, default=float)
    print(json.dumps(summ, default=lambda v: round(float(v), 3)))
    if web is not None:
        web.finish(hold=True)


_TEX_CACHE = {}


def _tex(tr, world):
    key = (tr.seed, tr.name)
    if key not in _TEX_CACHE:
        _TEX_CACHE[key] = world.paint_stop_lines(tr.render_texture())
    return _TEX_CACHE[key]


if __name__ == "__main__":
    main()
