"""The demo web page's server (localhost only). It shows what the loop just did; it never changes how the car drives,
except through the controls on the page: throttle (driver mode), dusk, and cutting the vision link.

    run.py --web / scripts/drive.py --web    show one run
    demo.py                                  adds the scenario buttons

Server -> page: /stream (JSON, every step) and three image streams. Page -> server: POST /control.
"""
import json
import logging
import math
import os
import threading
from collections import deque

import cv2
import numpy as np
from flask import Flask, Response, request, send_from_directory
from werkzeug.serving import make_server

import config as C
from models.mtcnn import roi_from_frame
from sim.cnn_viz import draw_cnn, world_to_robot
from sim.overlay import draw

WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
FIELDS = ("t e_ct e_psi width laps v_act v_ref v_cmd v_user v_sign v_curv v_nom_hat omega_hat omega_cmd omega_act kappa_hat "
          "sigma_kappa kappa_true_win true_limit true_limit_units latched_limit reg_mode reg_text active capped duty_L duty_R "
          "yolo_ms cnn_ms a_lat n_dets lights user_units v_batt watchdog lost crossed_red").split()


def plain(value):
    """numpy value -> something JSON can hold (no NaN or infinity)."""
    value = value.item() if isinstance(value, np.generic) else value
    if isinstance(value, float):
        return round(value, 5) if math.isfinite(value) else None
    return value


def jpeg(image, quality=80):
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


def lane_ahead(road, row):
    """The true lane for the next 2 m, seen from the car. Drawn for comparison only."""
    s = row["s"] + np.linspace(-0.3, 2.0, 24)
    if not road.periodic:
        s = np.clip(s, 0, road.length)
    centre, heading = np.asarray(road.drive_point(s)), np.asarray(road.heading(s))
    side = np.stack([-np.sin(heading), np.cos(heading)], 1) * np.asarray(road.width_at(s))[:, None] / 2
    from_car = lambda points: np.round(world_to_robot(points, row["x"], row["y"], row["theta"]), 4).tolist()
    return dict(centre=from_car(centre), left=from_car(centre + side), right=from_car(centre - side))


class Impact:
    """Counts what the system did for the driver. Every number is an event that happened in this run."""
    QUIET_S = 1.5          # the same reason again within this time is still the same event

    def __init__(self):
        self.counts = dict(ran_red=0, red=0, stop=0, limit=0, bend=0, link=0, lane=0)
        self.held_back_s = 0.0
        self.last_seen = {}

    def update(self, row):
        reasons = {"ran_red": row["crossed_red"] and row["reg_mode"] != "red", "link": row["watchdog"], "red": row["reg_mode"] == "red", "stop": row["reg_mode"] == "stop",
                   "limit": row["active"] == "sign" and row["reg_mode"] == "normal" and row["v_sign"] < C.V_MAX,
                   "bend": row["active"] == "curvature", "lane": abs(row["e_ct"]) > row["width"] / 2}
        for name, happening in reasons.items():
            if happening:
                if row["t"] - self.last_seen.get(name, -math.inf) > self.QUIET_S:
                    self.counts[name] += 1
                self.last_seen[name] = row["t"]
        self.held_back_s += C.DT * bool(row.get("capped"))


class WebDash:
    def __init__(self, port=8050, host="127.0.0.1", scenarios=()):
        self.scenarios = list(scenarios)           # [{id, title, text}] shown as buttons
        self.changed = threading.Condition()
        self.images = dict(cam=None, roi=None, map=None)
        self.run_id, self.status, self.chosen = 0, "ready", None
        self.throttle = self.switches = None
        self.begin({})
        self.status = "ready"
        logging.getLogger("werkzeug").setLevel(logging.ERROR)
        server = make_server(host, port, self._routes(), threaded=True)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.url = f"http://{host}:{port}"
        print(f"open {self.url} in a browser")

    # ---------------------------------------------------------------- called by the driving loop
    def begin(self, info, throttle=None, switches=None):
        """A new run starts: forget the old one."""
        with self.changed:
            self.run_id += 1
            self.info = {k: str(v) if isinstance(v, (list, tuple, dict)) else v for k, v in info.items()}
            self.throttle, self.switches = throttle, switches
            self.rows, self.count = deque(maxlen=400), 0
            self.events, self.lane, self.impact, self.status = [], None, Impact(), "running"
            self.changed.notify_all()

    def push(self, frame, dets, row, road, events, map_img=None):
        cam = jpeg(draw(draw_cnn(frame, row, labels=False), [], [], dets))
        roi = jpeg(roi_from_frame(frame), 90)
        map_jpeg = jpeg(map_img, 75) if map_img is not None else None
        lane = lane_ahead(road, row)
        with self.changed:
            self.count += 1
            self.impact.update(row)
            self.rows.append((self.count, {k: plain(row[k]) for k in FIELDS if k in row}))
            self.images.update(cam=cam, roi=roi, **(dict(map=map_jpeg) if map_jpeg else {}))
            self.lane, self.events = lane, [[round(t, 1), text] for t, text in events[-14:]]
            self.changed.notify_all()

    def finish(self, status="finished"):
        with self.changed:
            self.status = status
            self.changed.notify_all()

    def wait_for_choice(self):
        """demo.py: block until a scenario button is pressed."""
        with self.changed:
            while self.chosen is None:
                self.changed.wait(1.0)
            chosen, self.chosen = self.chosen, None
        return chosen

    # ---------------------------------------------------------------- the web side
    def _snapshot(self, run_id, last):
        """Everything the page has not seen yet."""
        new_run = run_id != self.run_id
        rows = [row for n, row in self.rows if new_run or n > last]
        data = dict(run=self.run_id, status=self.status, rows=rows, events=self.events, lane=self.lane,
                    impact=dict(self.impact.counts, held_back_s=round(self.impact.held_back_s, 1)),
                    throttle=self.throttle.units if self.throttle else None,
                    switches=vars(self.switches) if self.switches else None)
        if new_run:
            data.update(info=self.info, scenarios=self.scenarios, driver=self.throttle is not None,
                        scale=dict(kmh=C.X_MAX / C.V_MAX, ay_max=C.AY_MAX))
        return data

    def _stream(self):
        run_id, last = None, 0
        while True:
            with self.changed:
                self.changed.wait(1.0)
                data = self._snapshot(run_id, last)
                run_id, last = self.run_id, self.count
            yield f"data: {json.dumps(data)}\n\n"

    def _images(self, name):
        shown = None
        while True:
            with self.changed:
                self.changed.wait(1.0)
                image = self.images[name]
            if image is not None and image is not shown:
                shown = image
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + image + b"\r\n"

    def _control(self, order):
        """One button or key press from the page."""
        if order.get("scenario") in [s["id"] for s in self.scenarios]:
            with self.changed:
                self.chosen = order["scenario"]
                self.changed.notify_all()
        if self.throttle and "throttle" in order:
            self.throttle.set(order["throttle"])
        if self.throttle and "key" in order:
            self.throttle.key(order["key"])
        for name in ("link", "dusk"):
            if self.switches and name in order:
                setattr(self.switches, name, bool(order[name]))

    def _routes(self):
        app = Flask(__name__, static_folder=None)

        @app.get("/")
        def page():
            return send_from_directory(WEB, "index.html")

        @app.get("/<path:name>")
        def asset(name):
            return send_from_directory(WEB, name)

        @app.get("/stream")
        def stream():
            return Response(self._stream(), mimetype="text/event-stream", headers={"Cache-Control": "no-cache"})

        @app.get("/<any(cam, roi, map):name>.mjpg")
        def images(name):
            return Response(self._images(name), mimetype="multipart/x-mixed-replace; boundary=frame")

        @app.post("/control")
        def control():
            try:
                self._control(request.get_json())           # JSON only, so other web pages cannot post here
            except (TypeError, ValueError, AttributeError):
                return {"ok": False}, 400
            return {"ok": True}
        return app
