"""Supervisory speed controller + yaw modes (brief Phase 5, paper Eqs. 4-6).

  v_curv = sqrt(a_y,max / (|kappa_hat| + eps_kappa + k_sigma * sigma_kappa))      (k_sigma = 0 unless --uncert)
  v_cmd  = min(v_nom_hat, v_sign, v_curv, v_max)  -> jerk-limited slew -> v_ref
Yaw modes:
  raw    : omega = clip(omega_hat)                       (the CNN's yaw rate, learned at NOMINAL speed)
  scaled : omega = omega_hat * v_ref / max(v_nom_hat, 0.05)
  curv   : omega = v_ref * (kappa_hat + K_HEAD * (kappa_pp_hat - kappa_hat)),  kappa_pp_hat = omega_hat / max(v_nom_hat, 0.05)
           i.e. curvature feed-forward + a small correction taken from the CNN's own recovery steering (the CNN outputs no
           heading/offset, so the correction is the part of its pure-pursuit curvature that is not road curvature).
omega is forced to 0 while v_sign = 0 (paper).
"""
import math

import numpy as np

import config as C
from control.actuation import SlewLimiter

K_HEAD = 0.5
K_SIGMA = 1.0          # used when uncertainty is on (--uncert)
YAW_MODES = ("raw", "scaled", "curv")


class Supervisor:
    def __init__(self, yaw="curv", use_curv=True, uncert=False, k_head=K_HEAD):
        assert yaw in YAW_MODES
        self.yaw, self.use_curv, self.k_sigma, self.k_head = yaw, use_curv, (K_SIGMA if uncert else 0.0), k_head
        self.slew = SlewLimiter(jerk=C.JERK_MAX)

    def reset_speed(self, v=0.0):
        self.slew.value, self.slew.accel = float(v), 0.0

    def step(self, cnn, v_sign):
        v_nom, w_hat, k_hat, sig = cnn["v_nom"], cnn["omega"], cnn["kappa"], cnn["sigma_kappa"]
        v_curv = (math.sqrt(C.AY_MAX / (abs(k_hat) + C.EPS_KAPPA + self.k_sigma * sig)) if self.use_curv else math.inf)
        cands = {"cnn_nominal": v_nom, "sign": v_sign, "curvature": v_curv, "vmax": C.V_MAX}
        active = min(cands, key=cands.get)
        v_cmd = cands[active]
        v_ref = self.slew.step(v_cmd)
        k_pp = w_hat / max(v_nom, 0.05)
        if self.yaw == "raw":
            omega = w_hat
        elif self.yaw == "scaled":
            omega = w_hat * v_ref / max(v_nom, 0.05)
        else:
            omega = v_ref * (k_hat + self.k_head * (k_pp - k_hat))
        omega = float(np.clip(omega, -C.OMEGA_MAX, C.OMEGA_MAX))
        if v_sign <= 1e-9:
            omega = 0.0
        return dict(v_nom_hat=v_nom, omega_hat=w_hat, kappa_hat=k_hat, sigma_kappa=sig, v_sign=v_sign, v_curv=v_curv,
                    v_cmd=v_cmd, v_ref=v_ref, active=active, omega_cmd=omega, kappa_pp_hat=k_pp,
                    consistency_resid=abs(w_hat - v_nom * k_hat))
