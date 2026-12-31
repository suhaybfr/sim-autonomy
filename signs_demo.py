"""Live speed-sign demo: the laptop's camera reads a sign, and the real motor on the Pi obeys it.

    on the Pi:      cd speed_control && python3 main.py --no_camera
    on the laptop:  python signs_demo.py            then open http://127.0.0.1:8051

The page works without the Pi too (it then only shows what the camera reads). If this program or the cable goes away, the Pi
stops the motor by itself after one second.
"""
import argparse
import json
import os
import sys
import threading
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "pi", "speed_control"))

import cv2  # noqa: E402
import requests  # noqa: E402
from flask import Flask, Response, request, send_from_directory  # noqa: E402

import config  # noqa: E402  (pi/speed_control/config.py)
from server import MIN_CONFIDENCE, LimitSender, NewestFrame, nearest_limit  # noqa: E402

NO_LIMIT = int(config.MAX_SPEED)


class Demo:
    """What the page shows and what the Pi is told. The Pi's reply, not our wish, is shown as the motor speed."""

    def __init__(self, pi_url):
        self.pi_url = pi_url
        self.asked, self.limit = 0, None                       # limit None = no sign read yet
        self.motor, self.pi_ok, self.fps, self.camera_ok = None, False, 0.0, False
        self.wrong_program = False                             # the Pi answers, but runs the simulation's program
        self.seen, self.jpeg = [], None                        # [time, limit] of each new limit; newest picture
        self.new_picture = threading.Condition()

    # ---- the driver
    def ask(self, units):
        self.asked = max(0, min(NO_LIMIT, int(units)))

    # ---- the signs
    def set_limit(self, limit):
        self.limit = limit
        self.seen = ([[time.strftime("%H:%M:%S"), limit]] + self.seen)[:6]
        return True

    def clear_limit(self):
        self.limit = None

    def watch(self, camera, model_path):
        from ultralytics import YOLO
        model, video, signs = YOLO(model_path, task="detect"), NewestFrame(camera), LimitSender(self.set_limit)
        last = time.monotonic()
        while True:
            frame = video.take()
            if frame is None:
                self.camera_ok = time.monotonic() - last < 2
                time.sleep(0.005)
                continue
            result = model(frame, conf=MIN_CONFIDENCE, verbose=False)[0]
            if self.limit is None:
                signs.acknowledged = signs.wanted = None       # cleared: the same sign must be able to count again
            signs.update(nearest_limit([(result.names[int(b.cls)], float(b.conf), float(b.xywh[0][3])) for b in result.boxes]))
            jpeg = cv2.imencode(".jpg", result.plot(line_width=3))[1].tobytes()
            now = time.monotonic()
            self.fps, last, self.camera_ok = 0.9 * self.fps + 0.1 / max(1e-3, now - last), now, True
            with self.new_picture:
                self.jpeg = jpeg
                self.new_picture.notify_all()

    # ---- the Pi
    def talk_to_pi(self):
        session, failures = requests.Session(), 0
        while True:
            asked = self.asked if self.pi_ok else 0            # connecting: never start the motor by surprise
            wish = dict(asked=asked, limit=NO_LIMIT if self.limit is None else self.limit)
            try:
                reply = session.get(f"{self.pi_url}/sync", params=wish, timeout=0.4)
                self.wrong_program = reply.status_code == 404
                reply.raise_for_status()
                if not self.pi_ok:
                    self.asked = 0
                self.motor, self.pi_ok, failures = reply.json(), True, 0
            except (requests.RequestException, ValueError):
                failures += 1
                if failures >= 3:
                    self.motor, self.pi_ok = None, False
            time.sleep(0.1)

    def state(self):
        return dict(asked=self.asked, limit=self.limit, motor=self.motor, pi_ok=self.pi_ok, wrong_program=self.wrong_program, camera_ok=self.camera_ok,
                    fps=round(self.fps), seen=self.seen)


def make_app(demo):
    app, web = Flask(__name__, static_folder=None), os.path.join(ROOT, "web")

    @app.route("/")
    def page():
        return send_from_directory(web, "signs.html")

    @app.route("/style.css")
    def style():
        return send_from_directory(web, "style.css")

    @app.route("/camera")
    def camera():
        def pictures():
            while True:
                with demo.new_picture:
                    demo.new_picture.wait(timeout=5)
                    jpeg = demo.jpeg
                if jpeg:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
        return Response(pictures(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.route("/state")
    def state():
        return Response(json.dumps(demo.state()), mimetype="application/json")

    @app.route("/ask", methods=["POST"])
    def ask():
        try:
            demo.ask(float(request.args["units"]))
        except (KeyError, ValueError, OverflowError):
            return "units must be a number", 400
        return state()

    @app.route("/clear", methods=["POST"])
    def clear():
        demo.clear_limit()
        return state()

    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pi", default=config.RASPBERRY_PI_IP, help="address of the Pi")
    ap.add_argument("--camera", type=int, default=0, help="0 = the laptop's built-in camera")
    ap.add_argument("--model", default=os.path.join(ROOT, "weights", "yolo_signs_mix.pt"))
    ap.add_argument("--port", type=int, default=8051)
    a = ap.parse_args()
    import logging
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    demo = Demo(f"http://{a.pi}:{config.PORT}")
    threading.Thread(target=demo.watch, args=(a.camera, a.model), daemon=True).start()
    threading.Thread(target=demo.talk_to_pi, daemon=True).start()
    print(f"open http://127.0.0.1:{a.port} in a browser   (Ctrl+C to finish)", flush=True)
    make_app(demo).run(host="127.0.0.1", port=a.port, threaded=True)


if __name__ == "__main__":
    main()
