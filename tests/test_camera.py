import glob
import json
import os

import numpy as np
import pytest

import config as C
from sim.camera import Camera, Photometric
from sim.signs import ASSET_ROOT, SignBank
from sim.track import Track
from sim.world import World

needs_assets = pytest.mark.skipif(not os.path.isdir(os.path.join(ASSET_ROOT, "eval")), reason="assets not extracted")


def test_asset_split_policy():
    """train/ holds only dataset-train crops; eval/ holds only valid+test crops (user decision 2026-11-30)."""
    for split, allowed in (("train", {"train"}), ("eval", {"valid", "test"})):
        srcs = glob.glob(os.path.join(ASSET_ROOT, split, "*", "sources.json"))
        if not srcs:
            pytest.skip("assets not extracted")
        seen = {m["split"] for f in srcs for m in json.load(open(f))}
        assert seen <= allowed, (split, seen)


@needs_assets
def test_ground_projection_consistent():
    tr = Track(7)
    w = World(tr)
    cam = Camera(tr, w, SignBank("eval"))
    x, y, th = 5.0, 5.0, 0.7
    nr = cam.gx.shape[0]
    for (r, u) in [(nr // 3, 320), (nr - 30, 50), (nr - 1, 600)]:
        gx, gy = cam.gx[r, u], cam.gy[r, u]
        P = np.array([[x + np.cos(th) * gx - np.sin(th) * gy, y + np.sin(th) * gx + np.cos(th) * gy, 0.0]])
        uv, z = cam.project(P, x, y, th)
        assert z[0] > 0
        assert uv[0] == pytest.approx([u, r + cam.v_h], abs=1e-3)


@needs_assets
def test_sign_label_in_front():
    """From 2 m before each speed sign (on the driving line), a visible sign gets the right class and a box around its
    projected centre; at least one sign must be visible (others may be hidden by trees/bends)."""
    tr = Track(7)
    w = World(tr)
    cam = Camera(tr, w, SignBank("eval"))
    seen = 0
    for o in w.of_kind("speed"):
        p = tr.drive_point(o.s - 2.0)
        th = float(tr.heading(o.s - 2.0))
        img, labels = cam.render(p[0], p[1], th, 0.0)
        assert img.shape == (C.CAM_H, C.CAM_W, 3)
        lb = [l for l in labels if l["oid"] == o.oid]
        if not lb:
            continue
        seen += 1
        assert lb[0]["cls"] == C.NAME_TO_ID[f"Speed Limit {o.value}"]
        x0, y0, x1, y1 = lb[0]["box"]
        (u, v), = cam.project(np.array([[o.pos[0], o.pos[1], o.post_h + o.face_h / 2]]), p[0], p[1], th)[0]
        assert x0 - 1 <= u <= x1 + 1 and y0 - 1 <= v <= y1 + 1
    assert seen >= 1


def test_photometric_identity():
    img = (np.arange(48, dtype=np.uint8).reshape(4, 4, 3) * 5)
    assert np.array_equal(Photometric().apply(img), img)
