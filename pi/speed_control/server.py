"""Runs on the laptop. Watches the Pi's video for speed-limit signs and sends each new limit to the Pi."""
import argparse
import re
import threading
import time

import cv2
import requests

import config

PI_URL = f"http://{config.RASPBERRY_PI_IP}:{config.PORT}"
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

    def update(self, limit):
        self.count = self.count + 1 if limit == self.candidate else 1
        self.candidate = limit
        if limit is not None and self.count >= CONFIRM_FRAMES:
            self.wanted = limit
        if self.wanted != self.acknowledged and self.send(self.wanted):
            self.acknowledged = self.wanted


def send_to_pi(limit):
    try:
        ok = requests.get(f"{PI_URL}/set_speed", params={"value": limit}, timeout=0.5).ok
    except requests.RequestException as error:
        print(f"Could not reach the Pi, will retry: {error}")
        return False
    print(f"Limit {limit}: {'accepted' if ok else 'rejected'}")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="model/traffic_sign_detector.pt")
    model_path = ap.parse_args().model
    from ultralytics import YOLO
    model, video, sender = YOLO(model_path, task="detect"), NewestFrame(PI_URL), LimitSender(send_to_pi)
    while cv2.waitKey(1) & 0xFF != ord("q"):
        frame = video.take()
        if frame is None:
            time.sleep(0.005)
            continue
        result = model(frame, conf=MIN_CONFIDENCE, verbose=False)[0]
        sender.update(nearest_limit([(result.names[int(b.cls)], float(b.conf), float(b.xywh[0][3])) for b in result.boxes]))
        cv2.imshow("Traffic signs (Q to quit)", result.plot())
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
