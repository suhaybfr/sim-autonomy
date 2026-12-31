"""The self-driving loop. Twenty times a second:

    camera image -> YOLO (signs) + CNN (road) -> sign rules -> supervisor (speed, turn rate) -> wheel PWM on GPIO pins
                 -> motor + battery model -> the car moves -> next image

    python demo.py                                   # the demo page, with buttons for every scenario (start here)
    python run.py --track_seed 4 --web               # one autonomous lap, shown at http://127.0.0.1:8050
    python run.py --road osm:b500_black_forest       # a real road from OpenStreetMap, in a desktop window
    python run.py --track_seed 4 --headless --csv out.csv --summary out.json

Everything the controller uses comes from the two networks. The simulator's ground truth only draws the image and
grades the run (and replaces YOLO if you ask for --gt_signs).
"""
import argparse
import json
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd

import config as C
from control.actuation import command_wheels
from control.gpio_actuator import MockGpioActuator
from control.hil import turn_signal
from control.messaging import DelayLine, Watchdog
from control.regulatory import SignLatch
from control.supervisor import YAW_MODES, Supervisor
from models.mtcnn import load as load_cnn, predict_roi, roi_from_frame
from sim.camera import Camera, Photometric
from sim.car import Car
from sim.metrics import summarise
from sim.overlay import yolo_detections
from sim.roads import make_road
from sim.signs import SignBank

DUSK = Photometric(brightness=-0.15, contrast=0.8, blur_sigma=0.6, noise_sigma=4.0, seed=11)


class Switches:
    """Things that can be changed while driving (from the demo page)."""
    def __init__(self, dusk=False):
        self.link = True          # False = the vision computer has gone silent
        self.dusk = dusk


def ms_since(t0):
    return 1000 * (time.perf_counter() - t0)


def run(a, on_frame=None, throttle=None, switches=None, hil=None):
    """Drive until the laps are done, time is up or the car is lost. Returns (log, summary, sign events).

    on_frame(frame, labels, dets, row, car, events) is called after every step.
    throttle() -> units 0-120: driver mode. A human sets the speed; steering and rules stay with the car.
    hil: a HilClient; the left wheel's PWM is then also sent to the real motor on the Pi.
    """
    switches = switches or Switches(dusk=a.lighting_shift)
    road, world = make_road(a.road or a.track_seed)
    camera = Camera(road, world, SignBank("eval"))
    car = Car(road, world, battery_sag=a.battery_sag, seed=a.seed)

    cnn, _ = load_cnn(a.cnn)
    predict_roi(cnn, np.zeros((C.ROI_H, C.ROI_W, 3), np.uint8))              # the first GPU call is slow: do it now
    yolo = None
    if not (a.no_yolo or a.gt_signs):
        from ultralytics import YOLO
        yolo = YOLO(a.yolo, task="detect")
        yolo_detections(yolo, np.zeros((C.CAM_H, C.CAM_W, 3), np.uint8))

    rules = SignLatch(latch_mode=a.latch)
    supervisor = Supervisor(yaw=a.yaw, use_curv=not a.no_curv, uncert=a.uncert)
    link, watchdog = DelayLine(a.latency_ms, a.jitter_ms, a.seed), Watchdog()
    pins = MockGpioActuator()
    rows, t, step = [], 0.0, 0
    try:
        while car.laps < a.laps_target(road) and t < a.max_time and not car.lost:
            t_loop = time.perf_counter()
            car.locate()

            # ---- 1. see
            frame, labels = camera.render(car.body.x, car.body.y, car.body.theta, t)
            if switches.dusk:
                frame = DUSK.apply(frame, step)
            t0 = time.perf_counter()
            if a.gt_signs:
                dets = [dict(name=l["name"], conf=1.0, box=l["box"], cls=l["cls"]) for l in labels]
            else:
                dets = yolo_detections(yolo, frame) if yolo else []
            yolo_ms, t0 = ms_since(t0), time.perf_counter()
            pred = predict_roi(cnn, roi_from_frame(frame))
            cnn_ms = ms_since(t0)
            if switches.link:
                link.push(t, dict(dets=dets, cnn=pred))

            # ---- 2. decide
            message = link.poll(t)
            silent = watchdog.check(t, message[0] if message else None)
            n_events = len(rules.events)
            v_user = None if throttle is None else throttle() * C.ALPHA_SCALE
            if silent:                                                      # no fresh vision for 300 ms: cut the motors
                pins.stop()
                supervisor.reset_speed(0.0)
                decision, wheels = None, None
            else:
                _, seen, is_new = message
                if is_new:
                    rules.update(seen["dets"], t, car.body.v, v_cmd=supervisor.slew.value)
                decision = supervisor.step(seen["cnn"], rules.v_sign, v_user)
                wheels = command_wheels(decision["v_ref"], decision["omega_cmd"], a.pwm_map)
                pins.apply(wheels["duty_L"], wheels["dir_L"], wheels["duty_R"], wheels["dir_R"])

            # ---- 3. move (the motors get what the pins actually carry)
            duty_l, dir_l, duty_r, dir_r = pins.read()
            turn = turn_signal(decision["v_ref"], decision["omega_cmd"]) if decision else 0.0
            reply = hil.send(duty_l, dir_l, step, turn) if hil else None
            v_l, v_r, volts = car.drive(t, duty_l, dir_l, duty_r, dir_r)

            # ---- 4. log
            rule = rules.state()
            row = dict(
                t=t, **car.truth(t),
                v_nom_hat=pred["v_nom"], omega_hat=pred["omega"], kappa_hat=pred["kappa"], sigma_kappa=pred["sigma_kappa"],
                latched_limit=rule["limit"], reg_mode=rule["mode"], reg_text=rule["text"], pending=str(rule["pending"]),
                d_line_est=rule["d_line"], latch_event=" | ".join(e for _, e in rules.events[n_events:]),
                **(decision or dict(v_sign=rule["v_sign"], v_curv=math.nan, v_cmd=0.0, v_ref=0.0, active="watchdog",
                                    omega_cmd=0.0, consistency_resid=math.nan)),
                vL_cmd=wheels["vL_cmd"] if wheels else 0.0, vR_cmd=wheels["vR_cmd"] if wheels else 0.0,
                duty_L=duty_l, dir_L=dir_l, duty_R=duty_r, dir_R=dir_r, vL_act=v_l, vR_act=v_r, v_batt=volts,
                watchdog=silent, msg_age_ms=1000 * (t - message[0]) if message else math.nan,
                yolo_ms=yolo_ms, cnn_ms=cnn_ms, loop_ms=ms_since(t_loop), n_dets=len(dets))
            if v_user is not None:
                row.update(v_user=v_user, user_units=v_user / C.ALPHA_SCALE, capped=v_user > row["v_cmd"] + 1e-9)
            if reply is not None:
                row.update(hil.columns(reply, dir_l), v_sim_L=v_l)
            rows.append(row)
            if on_frame:
                on_frame(frame, labels, dets, row, car, rules.events)
            t += C.DT
            step += 1
    finally:
        pins.close()

    log = pd.DataFrame(rows)
    if a.csv:
        log.to_csv(a.csv, index=False)                                      # before the analysis, so no bug there can lose a run
    summary = summarise(log, road, world, a.laps_target(road))
    summary.update(track=a.road or a.track_seed, yaw=a.yaw, cnn=os.path.basename(a.cnn),
                   yolo="GT" if a.gt_signs else None if a.no_yolo else os.path.basename(a.yolo),
                   latch_events=len(rules.events), watchdog_trips=watchdog.trips)
    if throttle is not None:
        summary["pct_time_capped"] = 100 * float(log.capped.mean())
    return log, summary, rules.events


class Options(argparse.Namespace):
    def laps_target(self, road):
        return self.laps if road.periodic else 1.0                          # an open road is driven once


def common_options(description):
    """Options shared by run.py and scripts/drive.py."""
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    road = ap.add_argument_group("road and conditions")
    road.add_argument("--road", help="osm:<key> to drive a real OpenStreetMap road")
    road.add_argument("--laps", type=float, default=1)
    road.add_argument("--max_time", type=float, default=300, help="seconds")
    road.add_argument("--battery_sag", action="store_true", help="the battery runs down while driving")
    road.add_argument("--lighting_shift", action="store_true", help="darker, blurrier, noisier camera")
    road.add_argument("--latency_ms", type=float, default=0.0, help="delay between vision and control (Wi-Fi)")
    road.add_argument("--jitter_ms", type=float, default=0.0)
    control = ap.add_argument_group("controller")
    control.add_argument("--yaw", default="scaled", choices=YAW_MODES, help="how the CNN's turn rate is used")
    control.add_argument("--latch", default="range", choices=["range", "immediate"], help="act at the sign, or at first sight")
    control.add_argument("--pwm_map", default="comp", choices=list(C.PWM_MAPS), help="pi_linear = the Pi's original speed/120")
    control.add_argument("--no_curv", action="store_true", help="no speed limit for bends")
    control.add_argument("--uncert", action="store_true", help="slow down more when the CNN is unsure")
    control.add_argument("--no_yolo", action="store_true", help="blind to signs and lights")
    control.add_argument("--gt_signs", action="store_true", help="perfect sign labels instead of YOLO")
    control.add_argument("--cnn", default=os.path.join(ROOT, "weights", "mtcnn_kwin.pt"))
    control.add_argument("--yolo", "--weights", default=os.path.join(ROOT, "weights", "yolo_signs_mix.pt"))
    out = ap.add_argument_group("watching and saving")
    out.add_argument("--web", nargs="?", const=8050, type=int, metavar="PORT", help="show it at http://127.0.0.1:8050")
    out.add_argument("--headless", "--no_window", action="store_true", help="no desktop window")
    out.add_argument("--rerun_live", action="store_true", help="stream to the Rerun viewer")
    out.add_argument("--record", help="save a Rerun recording (.rrd)")
    out.add_argument("--video", help="save an mp4")
    out.add_argument("--csv", help="save the step-by-step log")
    out.add_argument("--summary", help="save the summary as JSON")
    return ap


def parse(argv=None):
    ap = common_options(__doc__)
    ap.add_argument("--track_seed", type=int, default=7)
    ap.add_argument("--seed", type=int, default=0, help="varies light timing, start position and jitter")
    return ap.parse_args(argv, namespace=Options())


def run_and_show(a, mode, throttle=None, hil=None):
    """Run with whatever views were asked for, then print and save the results."""
    from sim.viewer import Quit, Viewer
    viewer = Viewer(a, mode, throttle, realtime=hil is not None)
    try:
        log, summary, events = run(a, viewer.show, throttle, hil=hil)
    except (Quit, KeyboardInterrupt):
        print("quit")
        return None
    finally:
        viewer.close()
    for t, text in events:
        print(f"  t={t:6.1f}s  {text}")
    if a.summary:
        with open(a.summary, "w") as f:
            json.dump(summary, f, indent=1, default=float)
    print(json.dumps(summary, default=lambda v: round(float(v), 3)))
    viewer.hold()
    return log


if __name__ == "__main__":
    run_and_show(parse(), "AUTONOMOUS")
