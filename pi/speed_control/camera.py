"""Camera stream and the /set_speed endpoint. One thread reads the camera; every viewer gets the same newest frame."""
import threading
import time

import cv2
from flask import Flask, Response, request

import config

app = Flask(__name__)
on_speed_received = None
new_frame = threading.Condition()
newest = None                                  # latest JPEG


def capture():
    """Read the camera forever, reopening it if it drops out."""
    global newest
    cap = None
    while True:
        if cap is None:
            cap = cv2.VideoCapture(0)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
            cap.set(cv2.CAP_PROP_FPS, config.FPS)
        ok, frame = cap.read()
        if not ok:
            print("\rCamera not responding, retrying")
            cap.release()
            cap = None
            time.sleep(1)
            continue
        ok, jpeg = cv2.imencode(".jpg", frame)
        if ok:
            with new_frame:
                newest = jpeg.tobytes()
                new_frame.notify_all()


def frames():
    while True:
        with new_frame:
            if not new_frame.wait(timeout=5):
                continue
            jpeg = newest
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"


@app.route("/")
def video_feed():
    return Response(frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/set_speed")
def set_speed():
    value = request.args.get("value")
    if value is None or on_speed_received is None:
        return "No speed received.", 400
    try:
        on_speed_received(value)
    except ValueError as error:
        return f"Rejected: {error}", 400
    return f"Speed received: {value}.", 200


def stream(callback):
    """Start the camera and the web server in the background. callback(value) handles each new speed limit."""
    global on_speed_received
    on_speed_received = callback
    threading.Thread(target=capture, daemon=True).start()
    threading.Thread(target=lambda: app.run(host="0.0.0.0", port=config.PORT, threaded=True), daemon=True).start()
    print(f"\rStream started at http://{config.RASPBERRY_PI_IP}:{config.PORT}")
