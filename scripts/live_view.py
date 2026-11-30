"""Live viewer: watch the expert drive in real time. Camera view (GT boxes, optional live YOLO) + top-down map.

    python scripts/live_view.py                       # track 7, eval crops, real time
    python scripts/live_view.py --seed 3 --yolo       # another track, with live YOLO detections
    python scripts/live_view.py --speed 2             # 2x real time

Keys (click the window first):
    space  pause / resume          + / -  faster / slower (0.25x .. 8x)
    y      toggle live YOLO        g      toggle ground-truth boxes
    p      toggle photometric randomisation
    s      save a screenshot to results/live/        q / Esc  quit

Every pixel is rendered by the simulator and every orange box is a real YOLO inference on that frame.
This is the same loop as scripts/phase2_evidence.py, shown in a window and paced to the wall clock instead of written to a file.
"""
import argparse
import math
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "xcb")  # OpenCV's Qt build: use XWayland on Wayland desktops
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

import config as C
from sim.camera import Camera, Photometric
from sim.expert import run_expert
from sim.overlay import MapPanel, draw, yolo_detections
from sim.signs import SignBank
from sim.track import Track
from sim.world import World

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Quit(Exception):
    pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--road", default=None, help="osm:<key> for a real OpenStreetMap road")
    ap.add_argument("--laps", type=int, default=3)
    ap.add_argument("--split", default="eval", choices=["train", "eval"])
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed, 1 = real time")
    ap.add_argument("--yolo", action="store_true", help="start with live YOLO on")
    ap.add_argument("--battery_sag", action="store_true")
    ap.add_argument("--pwm_map", default="comp", choices=list(C.PWM_MAPS))
    ap.add_argument("--no_window", action="store_true", help="run without a window (testing)")
    ap.add_argument("--max_frames", type=int, default=0, help="stop after N frames (testing)")
    a = ap.parse_args()

    from sim.roads import make_road
    tr, world = make_road(a.road or a.seed)
    cam = Camera(tr, world, SignBank(a.split))
    mp = MapPanel(tr, world, cam.pyr[0])
    state = dict(speed=a.speed, paused=False, yolo=a.yolo, gt=True, photo=False, model=None,
                 ref_wall=time.perf_counter(), ref_sim=0.0, n=0, fps=0.0, last=time.perf_counter())
    photo = Photometric.random(np.random.default_rng(a.seed), strength=1.0)
    os.makedirs(os.path.join(ROOT, "results", "live"), exist_ok=True)
    win = "sim-autonomy live (space pause, +/- speed, y YOLO, g GT, p photometric, s screenshot, q quit)"
    if not a.no_window:
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)

    def on_step(t, robot, row):
        state["n"] += 1
        if a.max_frames and state["n"] > a.max_frames:
            raise Quit
        img, labels = cam.render(robot.x, robot.y, robot.theta, t)
        if state["photo"]:
            img = photo.apply(img, state["n"])
        dets, yolo_ms = None, None
        if state["yolo"]:
            if state["model"] is None:
                from ultralytics import YOLO
                state["model"] = YOLO(os.path.join(ROOT, "weights", "yolo_signs.pt"), task="detect")
            t0 = time.perf_counter()
            dets = yolo_detections(state["model"], img)
            yolo_ms = 1000 * (time.perf_counter() - t0)
        lights = " ".join(f"TL{o.oid}:{o.light_state(t)[0].upper()}" for o in world.of_kind("light"))
        hud = [f"t={t:5.1f}s  v={robot.v:.2f} m/s  v_ref={row['v_ref']:.2f}  active={row['active']}  {row['stop_state']}",
               f"limit {row['sign_units']:.0f} ({row['sign_units'] * C.ALPHA_SCALE:.2f} m/s)  {lights}  "
               f"x{state['speed']:g}  {state['fps']:.0f} fps" + (f"  YOLO {yolo_ms:.0f} ms" if yolo_ms else "")
               + ("  [PAUSED]" if state["paused"] else "")]
        frame = np.hstack([draw(img, labels if state["gt"] else [], hud, dets),
                           mp.render(robot.x, robot.y, robot.theta, t, robot.v)])
        now = time.perf_counter()
        state["fps"] = 0.9 * state["fps"] + 0.1 / max(now - state["last"], 1e-3)
        state["last"] = now
        if a.no_window:
            return
        while True:
            cv2.imshow(win, frame)
            # pace to the wall clock: this sim step should be shown at ref_wall + (t - ref_sim) / speed
            wait_ms = 1 if state["paused"] else max(1, int(1000 * (state["ref_wall"] + (t - state["ref_sim"]) / state["speed"]
                                                                    - time.perf_counter())))
            key = cv2.waitKey(min(wait_ms, 50) if not state["paused"] else 30) & 0xFF
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1 or key in (ord("q"), 27):
                raise Quit
            if key == ord(" "):
                state["paused"] = not state["paused"]
            elif key in (ord("+"), ord("=")):
                state["speed"] = min(8.0, state["speed"] * 2)
            elif key in (ord("-"), ord("_")):
                state["speed"] = max(0.25, state["speed"] / 2)
            elif key == ord("y"):
                state["yolo"] = not state["yolo"]
            elif key == ord("g"):
                state["gt"] = not state["gt"]
            elif key == ord("p"):
                state["photo"] = not state["photo"]
            elif key == ord("s"):
                fn = os.path.join(ROOT, "results", "live", f"seed{a.seed}_t{t:06.1f}.png")
                cv2.imwrite(fn, frame)
                print("saved", fn)
            if key in (ord(" "), ord("+"), ord("="), ord("-"), ord("_")):
                state["ref_wall"], state["ref_sim"] = time.perf_counter(), t  # re-anchor pacing
            if state["paused"]:
                continue
            if time.perf_counter() >= state["ref_wall"] + (t - state["ref_sim"]) / state["speed"]:
                return

    try:
        _, summ = run_expert(tr, world, laps=a.laps, pwm_map=a.pwm_map, battery_sag=a.battery_sag, on_step=on_step)
        print(f"done: {summ['laps_done']} laps, lap times {summ['lap_times_s']} s")
    except Quit:
        print("quit")
    finally:
        if not a.no_window:
            cv2.destroyAllWindows()
    print(f"frames shown: {state['n']}, display rate {state['fps']:.0f} fps")


if __name__ == "__main__":
    main()
