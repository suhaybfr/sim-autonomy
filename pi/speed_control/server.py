"""Runs on the laptop. Watches a camera for speed-limit signs and sends each new limit to the Pi.

    python server.py --model ../../weights/yolo_signs_mix.pt               # the webcam on the Pi
    python server.py --model ../../weights/yolo_signs_mix.pt --camera 0    # the laptop's own camera
"""
import argparse
import re
import threading
import time

import cv2
import requests

import config

MIN_CONFIDENCE = 0.5
CONFIRM_FRAMES = 3                             # a sign must be seen this many frames in a row


class NewestFrame:
    """Reads the stream in the background and keeps only the latest frame, so we never react to old video."""

    def __init__(self, url):
        self.url, self.frame = url, None
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        while True:
            cap = cv2.VideoCapture(self.url)
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                self.frame = frame
            cap.release()
            print("Stream lost, reconnecting")
            time.sleep(1)

    def take(self):
        frame, self.frame = self.frame, None
        return frame


def nearest_limit(detections):
    """[(class name, confidence, height)] -> the speed on the largest (nearest) confident speed sign, or None."""
    signs = [(height, int(re.search(r"\d+", name).group())) for name, confidence, height in detections
             if confidence >= MIN_CONFIDENCE and re.match(r"Speed Limit \d+", name)]
    return max(signs)[1] if signs else None


class LimitSender:
    """Confirms a limit over several frames, then sends it until the Pi has acknowledged it."""

    def __init__(self, send):
        self.send = send
        self.candidate, self.count, self.wanted, self.acknowledged = None, 0, None, None
        self.failed = False

    def update(self, limit):
        self.count = self.count + 1 if limit == self.candidate else 1
        self.candidate = limit
        if limit is not None and self.count >= CONFIRM_FRAMES:
            self.wanted = limit
        if self.wanted != self.acknowledged:
            if self.send(self.wanted):
                self.acknowledged, self.failed = self.wanted, False
            elif not self.failed:
                self.failed = True                             # say it once, but keep trying
                print(f"The Pi did not take limit {self.wanted}. Is main.py running there? Still trying...")


def send_to_pi(pi_url, limit):
    try:
        ok = requests.get(f"{pi_url}/set_speed", params={"value": limit}, timeout=0.5).ok
    except requests.RequestException:
        return False
    if ok:
        print(f"Limit {limit} is now on the Pi")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="model/traffic_sign_detector.pt")
    ap.add_argument("--pi", default=config.RASPBERRY_PI_IP, help="address of the Pi")
    ap.add_argument("--camera", type=int, help="use this camera of the laptop (0 = built in) instead of the Pi's")
    a = ap.parse_args()
    pi_url = f"http://{a.pi}:{config.PORT}"
    from ultralytics import YOLO
    model = YOLO(a.model, task="detect")
    video = NewestFrame(pi_url if a.camera is None else a.camera)
    sender = LimitSender(lambda limit: send_to_pi(pi_url, limit))
    while cv2.waitKey(1) & 0xFF != ord("q"):
        frame = video.take()
        if frame is None:
            time.sleep(0.005)
            continue
        result = model(frame, conf=MIN_CONFIDENCE, verbose=False)[0]
        sender.update(nearest_limit([(result.names[int(b.cls)], float(b.conf), float(b.xywh[0][3])) for b in result.boxes]))
        picture = result.plot()
        text = "No limit yet" if sender.acknowledged is None else f"Limit on the Pi: {sender.acknowledged}"
        cv2.putText(picture, text, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(picture, text, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow("Traffic signs (Q to quit)", picture)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
