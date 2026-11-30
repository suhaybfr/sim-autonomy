"""Perception -> controller message delay (emulating the Pi <-> laptop Wi-Fi split) and the command watchdog.

Each perception message captured at time t arrives at t + latency + jitter * U(-1, 1) (never negative). The controller
uses the newest message that has arrived (by capture time). If the newest message is older than WATCHDOG_S the watchdog
zeroes the PWM (the Pi side's 300 ms rule, as in pi/hil_server.py).
"""
import collections

import numpy as np

WATCHDOG_S = 0.3


class DelayLine:
    def __init__(self, latency_ms=0.0, jitter_ms=0.0, seed=0):
        self.lat, self.jit = latency_ms / 1000.0, jitter_ms / 1000.0
        self.rng = np.random.default_rng([seed, 55])
        self.q = []
        self.current = None          # (t_capture, payload)
        self.delivered = 0

    def push(self, t_capture, payload):
        d = max(0.0, self.lat + self.jit * self.rng.uniform(-1, 1))
        self.q.append((t_capture + d, t_capture, payload))

    def poll(self, t):
        """Deliver everything that has arrived by t. Returns (t_capture, payload, is_new) of the newest message or None."""
        arrived = [m for m in self.q if m[0] <= t + 1e-9]
        self.q = [m for m in self.q if m[0] > t + 1e-9]
        new = False
        for _, tc, payload in sorted(arrived, key=lambda m: m[1]):
            if self.current is None or tc > self.current[0]:
                self.current, new = (tc, payload), True
                self.delivered += 1
        if self.current is None:
            return None
        return self.current[0], self.current[1], new


class Watchdog:
    def __init__(self, timeout_s=WATCHDOG_S):
        self.timeout, self.trips, self.active = timeout_s, 0, False

    def check(self, t, t_capture):
        stale = t_capture is None or (t - t_capture) > self.timeout + 1e-9
        if stale and not self.active:
            self.trips += 1
        self.active = stale
        return stale
