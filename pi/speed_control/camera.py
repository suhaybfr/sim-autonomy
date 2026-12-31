"""Camera stream and the /set_speed endpoint. One thread reads the camera; every viewer gets the same newest frame."""
import logging
import threading
import time

import cv2
from flask import Flask, Response, jsonify, request

import config

app = Flask(__name__)
on_speed_received = None
on_sync = None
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


@app.route("/sync")
def sync():
    """The laptop's page calls this 10 times a second with what it wants; the reply is what the motor really does."""
    try:
        return jsonify(on_sync(request.args.get("asked"), request.args.get("limit")))
    except (TypeError, ValueError) as error:
        return f"Rejected: {error}", 400


def stream(callback, use_camera=True, sync_callback=None):
    """Start the web server (and the camera) in the background. callback(value) handles each new speed limit."""
    global on_speed_received, on_sync
    on_speed_received, on_sync = callback, sync_callback
    logging.getLogger("werkzeug").setLevel(logging.ERROR)      # no line per request between the speed messages
    if use_camera:
        threading.Thread(target=capture, daemon=True).start()
    threading.Thread(target=lambda: app.run(host="0.0.0.0", port=config.PORT, threaded=True), daemon=True).start()
    print(f"\rListening for speed limits on port {config.PORT}, {'streaming the webcam' if use_camera else 'no webcam'}")
