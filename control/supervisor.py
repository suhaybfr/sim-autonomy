"""The supervisor: picks the speed and the turn rate. Plain arithmetic, no learning, so it can be checked by hand.

Speed      the SMALLEST of: what the CNN (or the human driver) wants, what the signs allow, what the bend allows, 1 m/s;
           then smoothed so the car never jerks.
Turn rate  the CNN learned turn rates at its own normal speed. Three ways to use that at another speed:
             scaled (default)  same path, slower: omega_hat * v / v_nom_hat
             raw               omega_hat unchanged (turns too tightly when a sign has slowed the car)
             curv              follow the road curvature ahead, plus a small correction (turns in too early)
           Always 0 while the rules say stop.
"""
import math

import numpy as np

import config as C
from control.actuation import SlewLimiter

K_HEAD = 0.5           # curv mode: weight of the correction
K_SIGMA = 1.0          # --uncert: how much the CNN's own uncertainty tightens the bend limit
V_NOM_MIN = 0.05       # m/s: avoids dividing by zero
YAW_MODES = ("raw", "scaled", "curv")


class Supervisor:
    def __init__(self, yaw="curv", use_curv=True, uncert=False, k_head=K_HEAD):
        assert yaw in YAW_MODES
        self.yaw, self.use_curv, self.k_sigma, self.k_head = yaw, use_curv, (K_SIGMA if uncert else 0.0), k_head
        self.slew = SlewLimiter(jerk=C.JERK_MAX)

    def reset_speed(self, v=0.0):
        self.slew.value, self.slew.accel = float(v), 0.0

    def bend_limit(self, kappa, sigma):
        """Fastest speed that keeps sideways acceleration v^2 * curvature below AY_MAX."""
        if not self.use_curv:
            return math.inf
        return math.sqrt(C.AY_MAX / (abs(kappa) + C.EPS_KAPPA + self.k_sigma * sigma))

    def turn_rate(self, omega_hat, v_nom, kappa, v):
        path = omega_hat / max(v_nom, V_NOM_MIN)          # curvature of the path the CNN is steering
        if self.yaw == "raw":
            omega = omega_hat
        elif self.yaw == "scaled":
            omega = omega_hat * v / max(v_nom, V_NOM_MIN)
        else:
            omega = v * (kappa + self.k_head * (path - kappa))
        return float(np.clip(omega, -C.OMEGA_MAX, C.OMEGA_MAX))

    def step(self, cnn, v_sign, v_user=None):
        """cnn: the network's outputs; v_user: the human's request in driver mode (replaces the CNN's speed)."""
        v_nom, omega_hat, kappa, sigma = cnn["v_nom"], cnn["omega"], cnn["kappa"], cnn["sigma_kappa"]
        wanted = {"cnn_nominal": v_nom} if v_user is None else {"driver": v_user}
        limits = {**wanted, "sign": v_sign, "curvature": self.bend_limit(kappa, sigma), "vmax": C.V_MAX}
        active = min(limits, key=limits.get)
        v_ref = self.slew.step(limits[active])
        omega = 0.0 if v_sign <= 1e-9 else self.turn_rate(omega_hat, v_nom, kappa, v_ref)
        return dict(v_sign=v_sign, v_curv=limits["curvature"], v_cmd=limits[active], v_ref=v_ref, active=active,
                    omega_cmd=omega, consistency_resid=abs(omega_hat - v_nom * kappa))
