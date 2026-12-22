"""Laptop-side hardware-in-the-loop client: sends the left wheel's PWM duty + direction to pi/hil_server.py each control
step and returns the Pi's reply (measured rpm if an LM393 speed sensor is fitted).

The simulator keeps its own motor model running in parallel, so every step has both a simulated and (if a sensor is
fitted) a measured left-wheel speed. If the Pi does not answer within `timeout` the step is logged as a miss; the Pi's
own watchdog stops the motor after 300 ms without commands.
"""
import math
import time

import config as C

DEFAULT_URL = "http://192.168.1.22:5000"   # [PI] raspberry-pi/config.py RASPBERRY_PI_IP + PORT


class HilClient:
    def __init__(self, url=DEFAULT_URL, timeout=0.045):
        import requests
        self.url, self.timeout = url.rstrip("/"), timeout
        self.s = requests.Session()
        self.sent = self.ok = self.miss = 0

    def status(self):
        return self.s.get(self.url + "/status", timeout=2.0).json()

    def send(self, duty, direction, seq=None):
        self.sent += 1
        t0 = time.perf_counter()
        try:
            r = self.s.get(self.url + "/wheel", params=dict(duty=f"{duty:.4f}", dir=int(direction), seq=seq),
                           timeout=self.timeout).json()
            r["rtt_ms"] = 1000 * (time.perf_counter() - t0)
            self.ok += 1
            return r
        except Exception as e:  # timeout / connection error: the Pi watchdog takes over
            self.miss += 1
            return dict(ok=False, error=type(e).__name__, rtt_ms=1000 * (time.perf_counter() - t0), rpm=None)

    def columns(self, reply, direction):
        """The Pi's reply as log columns."""
        return dict(hil_ok=bool(reply.get("ok")), hil_rtt_ms=reply["rtt_ms"], hil_rpm=reply.get("rpm"),
                    v_meas_L=rpm_to_wheel_speed(reply.get("rpm"), direction), hil_watchdog_trips=reply.get("watchdog_trips"))

    def stop(self):
        try:
            self.s.get(self.url + "/stop", timeout=1.0)
        except Exception:
            pass


def rpm_to_wheel_speed(rpm, direction, radius=C.WHEEL_RADIUS):
    """Unsigned encoder rpm + commanded direction -> signed wheel surface speed (m/s)."""
    if rpm is None:
        return None
    return (1 if direction >= 0 else -1) * rpm * 2 * math.pi * radius / 60.0
