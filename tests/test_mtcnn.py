import os

import numpy as np
import pytest
import torch

import config as C
from models.mtcnn import KAPPA_MAX, MTCNN, load, predict_roi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_heads_respect_their_ranges():
    m = MTCNN().eval()
    with torch.no_grad():
        o = m(torch.randint(0, 255, (16, 3, C.ROI_H, C.ROI_W), dtype=torch.uint8) * 0 + 255)
    assert (o["omega"].abs() <= C.OMEGA_MAX).all() and (o["kappa"].abs() <= KAPPA_MAX).all()
    assert ((o["v_nom"] >= 0) & (o["v_nom"] <= C.V_MAX)).all() and (o["sigma_kappa"] > 0).all()


def test_flip_augmentation_negates_omega_and_kappa():
    from train import augment
    g = torch.Generator().manual_seed(0)
    x = torch.arange(C.ROI_W, dtype=torch.float32).repeat(4, 3, C.ROI_H, 1).to(torch.uint8)
    w, k = torch.tensor([1.0, 1.0, 1.0, 1.0]), torch.tensor([0.5, 0.5, 0.5, 0.5])
    for _ in range(10):
        xa, wa, ka = augment(x, w, k, g)
        flipped = wa < 0
        assert torch.equal(flipped, ka < 0)                       # omega and kappa flip together
        if flipped.any():                                         # flipped images are mirrored (decreasing ramp)
            row = xa[flipped][0, 0, C.ROI_H // 2]
            assert row[10] > row[-10]


@pytest.mark.skipif(not (os.path.exists(os.path.join(ROOT, "weights", "mtcnn_kwin.pt"))
                         and os.path.exists(os.path.join(ROOT, "data", "cnn", "test", "track_1034.npz"))),
                    reason="needs the trained weights and the generated data (python data/generate.py)")
def test_trained_checkpoint_roundtrip():
    m, ck = load(os.path.join(ROOT, "weights", "mtcnn_kwin.pt"), device="cpu")
    assert ck["kappa_label"] == "window" and ck["sigma_temperature"] > 0
    z = np.load(os.path.join(ROOT, "data", "cnn", "test", "track_1034.npz"))
    out = predict_roi(m, z["roi"][0], device="cpu")
    assert set(out) >= {"omega", "v_nom", "kappa", "sigma_kappa"}
