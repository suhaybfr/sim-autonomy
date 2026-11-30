"""Live localhost telemetry dashboard (Flask + Server-Sent Events + MJPEG), for run.py and scripts/drive.py --web.

    python scripts/drive.py --seed 4 --web          # then open http://127.0.0.1:8050
    python run.py --track_seed 4 --web

Every number on the page is the row the simulation step just logged (real CNN/YOLO inference, controller, motor model);
the page only plots it. The camera stream carries YOLO's boxes and the CNN's predicted path / road curvature
(sim/cnn_viz.py). The top-down "direction" panel compares, in the robot's frame:
  CNN steering path (arc of curvature omega_hat / v_nom_hat), the path the robot is ACTUALLY turning on
  (omega_act / v_act) and the TRUE lane ahead (ground truth, shown for comparison only; never used for control).
Driver mode: W / S / Space also work in the browser tab (sent to the same throttle as the window keys).
"""
import json
import logging
import math
import os
import threading
import time
from collections import deque

import cv2
import numpy as np

import config as C

ROOT = os.path.dirname(os.path.abspath(__file__))
KEYS = ("t", "x", "y", "theta", "e_ct", "e_psi", "width", "v_act", "v_ref", "v_cmd", "v_user", "v_sign", "v_curv", "v_nom_hat",
        "omega_hat", "omega_cmd", "omega_act", "kappa_hat", "sigma_kappa", "kappa_true", "kappa_true_win", "true_limit",
        "true_limit_units", "latched_limit", "reg_mode", "reg_text", "active", "duty_L", "duty_R", "vL_cmd", "vR_cmd",
        "yolo_ms", "cnn_ms", "loop_ms", "a_lat", "n_dets", "lights", "user_units", "v_batt", "watchdog", "steer", "laps")


def _clean(v):
    if isinstance(v, (np.floating, float)):
        v = float(v)
        return None if (math.isnan(v) or math.isinf(v)) else round(v, 5)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


class WebDash:
    def __init__(self, meta, port=8050, host="127.0.0.1"):
        from flask import Flask, Response, request, send_file
        from werkzeug.serving import make_server
        logging.getLogger("werkzeug").setLevel(logging.ERROR)
        self.meta = {k: (str(v) if not isinstance(v, (int, float, str, bool)) else v) for k, v in meta.items()}
        self.meta.update(v_max=C.V_MAX, x_max=C.X_MAX, omega_max=C.OMEGA_MAX, ay_max=C.AY_MAX, alpha_scale=C.ALPHA_SCALE)
        self.cond = threading.Condition()
        self.rows = deque(maxlen=400)
        self.seq = 0
        self.jpg = {"cam": None, "roi": None, "map": None}
        self.events, self.lane = [], None
        self.status = "running"
        self.keys = deque()
        app = Flask(__name__, static_folder=None)

        @app.route("/")
        def index():
            return send_file(os.path.join(ROOT, "web", "index.html"))

        @app.route("/meta")
        def meta_():
            return self.meta

        @app.route("/key", methods=["POST"])
        def key():
            k = (request.get_json(silent=True) or {}).get("key", "")
            if k in ("w", "s", " "):
                self.keys.append(k)
            return {"ok": True}

        @app.route("/stream")
        def stream():
            def gen():
                last = 0
                while True:
                    with self.cond:
                        self.cond.wait(timeout=1.0)
                        rows = [r for (q, r) in self.rows if q > last]
                        last = self.seq
                        payload = dict(rows=rows, events=self.events[-14:], lane=self.lane, status=self.status)
                    yield f"data: {json.dumps(payload)}\n\n"
                    if self.status != "running" and not rows:
                        time.sleep(1.0)
            return Response(gen(), mimetype="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

        def mjpeg(name):
            def gen():
                last = None
                while True:
                    with self.cond:
                        self.cond.wait(timeout=1.0)
                        jpg = self.jpg[name]
                    if jpg is not None and jpg is not last:
                        last = jpg
                        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

        app.add_url_rule("/cam.mjpg", "cam", lambda: mjpeg("cam"))
        app.add_url_rule("/roi.mjpg", "roi", lambda: mjpeg("roi"))
        app.add_url_rule("/map.mjpg", "map", lambda: mjpeg("map"))
        self.server = make_server(host, port, app, threaded=True)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://{host}:{port}"
        print(f"web dashboard: {self.url}  (open it in a browser)")

    # ------------------------------------------------------------------ called by the simulation loop
    def push(self, frame, dets, row, tr, events=None, map_img=None):
        from models.mtcnn import roi_from_frame
        from sim.cnn_viz import draw_cnn, world_to_robot
        from sim.overlay import draw
        cam = draw(draw_cnn(frame, row), [], [], dets)
        roi = roi_from_frame(frame)
        roi = cv2.resize(roi, (roi.shape[1] * 3, roi.shape[0] * 3), interpolation=cv2.INTER_NEAREST)
        enc = lambda im, q=80: cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()
        # true lane ahead in the robot frame (comparison only)
        s = float(row["s"])
        ss = s + np.linspace(-0.3, 2.0, 24)
        if not tr.periodic:
            ss = np.clip(ss, 0, tr.length)
        cen = np.asarray(tr.drive_point(ss))
        psi = np.asarray(tr.heading(ss))
        hw = np.asarray(tr.width_at(ss)) / 2
        nrm = np.stack([-np.sin(psi), np.cos(psi)], 1)
        to_r = lambda P: np.round(world_to_robot(P, row["x"], row["y"], row["theta"]), 4).tolist()
        lane = dict(centre=to_r(cen), left=to_r(cen + nrm * hw[:, None]), right=to_r(cen - nrm * hw[:, None]))
        clean = {k: _clean(row[k]) for k in KEYS if k in row}
        with self.cond:
            self.seq += 1
            self.rows.append((self.seq, clean))
            self.jpg["cam"], self.jpg["roi"] = enc(cam), enc(roi, 90)
            if map_img is not None:
                self.jpg["map"] = enc(map_img, 75)
            self.lane = lane
            if events is not None:
                self.events = [[round(float(t), 2), e] for t, e in events[-30:]]
            elif row.get("latch_event"):
                self.events = (self.events + [[round(float(row["t"]), 2), e] for e in str(row["latch_event"]).split(" | ")])[-30:]
            self.cond.notify_all()

    def take_keys(self):
        out = []
        while self.keys:
            out.append(self.keys.popleft())
        return out

    def finish(self, hold=True):
        with self.cond:
            self.status = "finished"
            self.cond.notify_all()
        if hold:
            print(f"run finished: the dashboard stays up at {self.url}  (Ctrl+C to exit)")
            try:
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                pass
