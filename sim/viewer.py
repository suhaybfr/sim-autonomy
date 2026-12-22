"""Everything that watches a run: desktop window, web page, Rerun recording, video. None of it affects the driving."""
import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import cv2
import numpy as np

import config as C
from sim.cnn_viz import draw_cnn
from sim.overlay import PANEL_H, MapPanel, draw, driver_panel, pwm_text, speed_text


class Quit(Exception):
    pass


def settings(a):
    """The options that were actually set, for display."""
    return {k: v for k, v in vars(a).items() if v not in (None, False)}


class Viewer:
    def __init__(self, a, mode, throttle=None, realtime=False, web=None):
        self.a, self.throttle, self.web = a, throttle, web
        self.driver = throttle is not None
        self.window = None if a.headless else f"{mode} - {'W/S throttle, Space stop, ' if self.driver else ''}P pause, G truth, Q quit"
        self.recorder = self.video = self.map = self.t_start = None
        self.paused = self.show_truth = False
        self.steps = 0
        if a.record or a.rerun_live:
            from dashboard import Recorder
            self.recorder = Recorder(a.record, dict(mode=mode, **settings(a)), live=a.rerun_live)
        if a.web and web is None:
            from webdash import WebDash
            self.web = WebDash(port=a.web)
            self.web.begin(settings(a), throttle)
        self.realtime = realtime or self.web is not None or self.window is not None

    def show(self, frame, labels, dets, row, car, events):
        if self.t_start is None:
            self.t_start = time.perf_counter()
            self.map = MapPanel(car.road, car.world, size=C.CAM_H + (PANEL_H if self.driver else 0))
        self.steps += 1
        drawing = self.window or self.a.video
        map_img = None
        if drawing or (self.web and self.steps % 2 == 0):
            map_img = self.map.render(row["x"], row["y"], row["theta"], row["t"], row["v_act"])
        if self.recorder:
            self.recorder.log_step(frame, dets, row, car.road, car.world)
        if self.web:
            self.web.push(frame, dets, row, car.road, events, map_img)
        if drawing:
            picture = self.compose(frame, labels, dets, row, car, events, map_img)
            if self.a.video:
                self.write(picture)
        if self.window:
            self.show_window(picture, row["t"])
        elif self.realtime:
            time.sleep(max(0.0, self.t_start + row["t"] - time.perf_counter()))

    def compose(self, frame, labels, dets, row, car, events, map_img):
        hud = [f"t={row['t']:5.1f}s  {speed_text(row['v_act'])}  {row['reg_text']}  active: {row['active']}  {row['lights']}",
               f"CNN: v {row['v_nom_hat']:.2f} m/s  k {row['kappa_hat']:+.2f}/m  w {row['omega_hat']:+.2f} rad/s  "
               f"lane offset {100 * row['e_ct']:+.1f} cm", pwm_text(row)]
        picture = draw_cnn(frame, row, car.road, truth=self.show_truth)
        picture = draw(picture, labels if self.show_truth else [], hud, dets)
        if self.driver:
            picture = np.vstack([picture, driver_panel(row, events)])
        return np.hstack([picture, map_img])

    def write(self, picture):
        if self.video is None:
            os.makedirs(os.path.dirname(os.path.abspath(self.a.video)), exist_ok=True)
            size = picture.shape[1], picture.shape[0]
            self.video = cv2.VideoWriter(self.a.video, cv2.VideoWriter_fourcc(*"mp4v"), C.CONTROL_HZ, size)
        self.video.write(picture)

    def show_window(self, picture, t):
        """Show the frame until its time is up, handling keys meanwhile."""
        while True:
            cv2.imshow(self.window, picture)
            left = self.t_start + t - time.perf_counter()
            key = chr(cv2.waitKey(30 if self.paused else min(50, max(1, int(1000 * left)))) & 0xFF).lower()
            if key in ("q", "\x1b") or cv2.getWindowProperty(self.window, cv2.WND_PROP_VISIBLE) < 1:
                raise Quit
            if key == "p":
                self.paused = not self.paused
                self.t_start = time.perf_counter() - t
            elif key == "g":
                self.show_truth = not self.show_truth
            elif self.throttle:
                self.throttle.key(key)
            if not self.paused and time.perf_counter() >= self.t_start + t:
                return

    def close(self):
        if self.window:
            cv2.destroyAllWindows()
        if self.recorder:
            self.recorder.close()
        if self.video:
            self.video.release()
            from sim.video import to_h264
            to_h264(self.a.video)

    def hold(self):
        """Keep the web page up after the run, so the charts can be discussed."""
        if self.web:
            self.web.finish()
            print(f"run finished: the page stays up at {self.web.url} (Ctrl+C to exit)")
            try:
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                pass
