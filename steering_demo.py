"""Live steering demo on REAL road video: the network predicts the steering angle, picture by picture, in the browser.

    python steering_demo.py            then open http://127.0.0.1:8052

It runs weights/steer_real.pt (trained by real_steering.py) live on a 70 second dashcam clip that was never used in training, and
shows the real driver's recorded steering angle next to it. The clip starts when the page is opened, and repeats.
"""
import argparse
import json
import logging
import os
import threading
import time

import cv2
from flask import Flask, Response, send_from_directory

import real_steering as R

WEB = os.path.join(R.ROOT, "web")
FPS = 30
BEND = 8                                                       # degrees at the steering wheel, as in real_steering.scores()


class Player:
    def __init__(self):
        self.changed, self.watched = threading.Condition(), threading.Event()
        self.playing, self.restart = True, False
        self.angle, self.rows, self.images = R.angles(), [], {}
        with open(os.path.join(R.OUT, "metrics.json")) as f:
            self.test = json.load(f)["demo_clip"]
        self.network, _ = R.load(R.WEIGHTS)

    def run(self):
        self.watched.wait()
        while True:
            self.play_once()

    def play_once(self):
        with self.changed:
            self.rows, self.restart = [], False
        due, bends, right = time.perf_counter(), 0, 0
        for n, k in enumerate(R.CLIP):
            while not self.playing and not self.restart:
                time.sleep(0.05)
                due = time.perf_counter()
            if self.restart:
                return
            picture = cv2.imread(os.path.join(R.DATA, "frames", f"{k}.jpg"))
            start = time.perf_counter()
            strip = R.roi(picture)
            predicted, real = float(R.predict(self.network, [strip])[0]), float(self.angle[k])
            ms = 1000 * (time.perf_counter() - start)
            if abs(real) >= BEND:
                bends, right = bends + 1, right + (predicted * real > 0)
            images = dict(road=self.jpeg(R.draw_paths(picture, predicted, real)), strip=self.jpeg(strip))
            due = max(due + 1 / FPS, time.perf_counter())
            time.sleep(max(0, due - time.perf_counter()))
            with self.changed:
                self.images = images
                self.rows.append(dict(t=n / FPS, predicted=round(predicted, 2), real=round(real, 2), ms=round(ms, 1), bends=bends, right=right))
                self.changed.notify_all()
        time.sleep(2)

    @staticmethod
    def jpeg(image):
        return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()

    # ---- the web side
    def stream(self):
        self.watched.set()
        shown = 0
        while True:
            with self.changed:
                self.changed.wait(1.0)
                if len(self.rows) < shown:
                    shown = 0                                  # the clip started again
                data = dict(first=shown == 0, rows=self.rows[shown:], playing=self.playing, seconds=len(R.CLIP) / FPS, test=self.test)
                shown = len(self.rows)
            yield f"data: {json.dumps(data)}\n\n"

    def pictures(self, name):
        while True:
            with self.changed:
                self.changed.wait(1.0)
                image = self.images.get(name)
            if image:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + image + b"\r\n"


def make_app(player):
    app = Flask(__name__, static_folder=None)

    @app.get("/")
    def page():
        return send_from_directory(WEB, "steering.html")

    @app.get("/<any('style.css', 'charts.js'):name>")
    def asset(name):
        return send_from_directory(WEB, name)

    @app.get("/stream")
    def stream():
        return Response(player.stream(), mimetype="text/event-stream", headers={"Cache-Control": "no-cache"})

    @app.get("/<any(road, strip):name>.mjpg")
    def pictures(name):
        return Response(player.pictures(name), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.post("/pause")
    def pause():
        player.playing = not player.playing
        return {"playing": player.playing}

    @app.post("/restart")
    def restart():
        player.playing = player.restart = True
        return {"playing": True}

    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8052)
    port = ap.parse_args().port
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    player = Player()
    threading.Thread(target=player.run, daemon=True).start()
    print(f"open http://127.0.0.1:{port} in a browser   (Ctrl+C to finish)", flush=True)
    make_app(player).run(host="127.0.0.1", port=port, threaded=True)


if __name__ == "__main__":
    main()
