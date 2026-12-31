"""Laptop-side hardware-in-the-loop client: sends the left wheel's PWM duty + direction to pi/hil_server.py each control
step and returns the Pi's reply (measured rpm if an LM393 speed sensor is fitted).

The simulator keeps its own motor model running in parallel, so every step has both a simulated and (if a sensor is
fitted) a measured left-wheel speed. If the Pi does not answer within `timeout` the step is logged as a miss; the Pi's
own watchdog stops the motor after 300 ms without commands.
"""
import math
import threading
import time

import config as C

DEFAULT_URL = "http://192.168.1.22:5000"   # [PI] raspberry-pi/config.py RASPBERRY_PI_IP + PORT


FULL_TURN = 1.5                            # 1/m: a bend this sharp (or sharper) points the arrow fully to one side


class HilClient:
    def __init__(self, url=DEFAULT_URL, timeout=0.045):
        import requests
        self.url, self.timeout = url.rstrip("/"), timeout
        self.s = requests.Session()
        self.sent = self.ok = self.miss = 0

    def status(self):
        return self.s.get(self.url + "/status", timeout=2.0).json()

    def send(self, duty, direction, seq=None, turn=None):
        """turn: -1 (right) to +1 (left) for the steering arrow; None leaves it out of the request."""
        self.sent += 1
        t0 = time.perf_counter()
        try:
            r = self.s.get(self.url + "/wheel", params=dict(duty=f"{duty:.4f}", dir=int(direction), seq=seq,
                                                               turn=None if turn is None else f"{turn:.3f}"),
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


class HilStream(HilClient):
    """Same commands, sent from a background thread so a slow Wi-Fi reply never holds up the simulator.

    Only the NEWEST command is ever sent. If the simulator stops giving commands, nothing is sent and the Pi's own
    watchdog stops the motor."""
    FRESH_S = 0.3                                  # a reply older than this counts as lost (same as the Pi's watchdog)

    def __init__(self, url=DEFAULT_URL):
        super().__init__(url, timeout=0.25)
        self.command, self.reply = None, dict(ok=False, rtt_ms=math.nan)
        self.replied_at, self.running = -math.inf, True
        self.new = threading.Condition()
        self.thread = threading.Thread(target=self._work, daemon=True)
        self.thread.start()

    def send(self, duty, direction, seq=None, turn=None):
        """Hand over the newest command and return the latest reply, without waiting."""
        with self.new:
            self.command = duty, direction, seq, turn
            self.new.notify()
            return self.reply | dict(ok=time.monotonic() - self.replied_at < self.FRESH_S)

    def _work(self):
        while True:
            with self.new:
                self.new.wait_for(lambda: self.command or not self.running)
                if not self.running:
                    return
                command, self.command = self.command, None
            reply = HilClient.send(self, *command)
            with self.new:
                if reply["ok"]:
                    self.reply, self.replied_at = reply, time.monotonic()

    def stop(self):
        with self.new:
            self.running = False
            self.new.notify()
        self.thread.join(1.0)                      # no command may follow the stop
        super().stop()


def turn_signal(v_ref, omega_cmd):
    """The robot's commanded path curvature (1/m, + = left) as -1..1 for the steering arrow; 0 when it is not moving."""
    return max(-1.0, min(1.0, omega_cmd / v_ref / FULL_TURN)) if v_ref > 0.05 else 0.0


def rpm_to_wheel_speed(rpm, direction, radius=C.WHEEL_RADIUS):
    """Unsigned encoder rpm + commanded direction -> signed wheel surface speed (m/s)."""
    if rpm is None:
        return None
    return (1 if direction >= 0 else -1) * rpm * 2 * math.pi * radius / 60.0
