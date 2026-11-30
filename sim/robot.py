"""Differential-drive kinematics, integrated from the ACTUAL wheel surface speeds (m/s)."""
import numpy as np

import config as C


class DiffDriveRobot:
    def __init__(self, x=0.0, y=0.0, theta=0.0, track_width=C.WHEEL_TRACK):
        self.x, self.y, self.theta = float(x), float(y), float(theta)
        self.L = track_width
        self.v = 0.0      # body speed of the last step, m/s
        self.omega = 0.0  # yaw rate of the last step, rad/s

    def step(self, v_left, v_right, dt):
        """Exact integration assuming constant wheel speeds over dt (a circular arc)."""
        v = 0.5 * (v_right + v_left)
        w = (v_right - v_left) / self.L
        th = self.theta
        if abs(w) < 1e-9:
            self.x += v * np.cos(th) * dt
            self.y += v * np.sin(th) * dt
        else:
            self.x += v / w * (np.sin(th + w * dt) - np.sin(th))
            self.y -= v / w * (np.cos(th + w * dt) - np.cos(th))
        self.theta = float((th + w * dt + np.pi) % (2 * np.pi) - np.pi)
        self.v, self.omega = v, w
        return self.x, self.y, self.theta
