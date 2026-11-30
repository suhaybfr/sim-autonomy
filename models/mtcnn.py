"""Multi-task road CNN (brief Phase 4): road ROI -> omega_hat, v_nom_hat, kappa_hat, sigma_kappa.

Input: BGR uint8 ROI (66 x 200, as cut by data.generate.roi_of / sim camera rows ROI_Y0..CAM_H), normalised inside the
model with the training set's per-channel mean/std (stored in the checkpoint).
Backbone (PilotNet-style): conv 24/36/48 @5x5 stride 2, conv 64/64 @3x3, each BatchNorm + ELU; FC 100 -> 50 shared.
Heads: omega = tanh * OMEGA_MAX, v_nom = sigmoid * V_MAX, kappa = tanh * KAPPA_MAX, log-variance of kappa (in units of
the kappa target std) -> sigma_kappa.
"""
import cv2
import numpy as np
import torch
import torch.nn as nn

import config as C

KAPPA_MAX = 4.0   # [BRIEF] kappa head range, 1/m


def roi_from_frame(frame_bgr):
    """Full 640x480 camera frame -> 66x200 ROI (same as data/generate.py)."""
    return cv2.resize(frame_bgr[C.ROI_Y0:], (C.ROI_W, C.ROI_H), interpolation=cv2.INTER_AREA)


class MTCNN(nn.Module):
    def __init__(self, mean=(0.5, 0.5, 0.5), std=(0.25, 0.25, 0.25)):
        super().__init__()

        def block(cin, cout, k, s):
            return nn.Sequential(nn.Conv2d(cin, cout, k, s), nn.BatchNorm2d(cout), nn.ELU())

        self.features = nn.Sequential(block(3, 24, 5, 2), block(24, 36, 5, 2), block(36, 48, 5, 2),
                                      block(48, 64, 3, 1), block(64, 64, 3, 1))
        with torch.no_grad():
            n = self.features(torch.zeros(1, 3, C.ROI_H, C.ROI_W)).numel()
        self.shared = nn.Sequential(nn.Flatten(), nn.Linear(n, 100), nn.ELU(), nn.Linear(100, 50), nn.ELU())
        self.head_omega = nn.Linear(50, 1)
        self.head_v = nn.Linear(50, 1)
        self.head_kappa = nn.Linear(50, 2)          # (kappa, log-variance)
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("kappa_std", torch.tensor(1.0))   # target std used for the NLL units (set by train.py)

    def forward(self, x_uint8_nchw):
        """x: uint8 or float tensor (N, 3, 66, 200), BGR 0..255. Returns dict of physical-unit outputs."""
        x = (x_uint8_nchw.float() / 255.0 - self.mean) / self.std
        h = self.shared(self.features(x))
        k = self.head_kappa(h)
        logvar = k[:, 1].clamp(-10.0, 6.0)
        return dict(omega=torch.tanh(self.head_omega(h)[:, 0]) * C.OMEGA_MAX,
                    v_nom=torch.sigmoid(self.head_v(h)[:, 0]) * C.V_MAX,
                    kappa=torch.tanh(k[:, 0]) * KAPPA_MAX,
                    logvar=logvar,
                    sigma_kappa=self.kappa_std * torch.exp(0.5 * logvar))


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"   # runtime falls back to CPU without an NVIDIA GPU


def load(path, device=DEVICE):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = MTCNN().to(device)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, ck


@torch.no_grad()
def predict_roi(model, roi_bgr, device=DEVICE):
    """Single ROI (66, 200, 3) uint8 -> dict of floats."""
    x = torch.from_numpy(np.ascontiguousarray(roi_bgr.transpose(2, 0, 1)))[None].to(device)
    out = model(x)
    return {k: float(v[0]) for k, v in out.items()}
