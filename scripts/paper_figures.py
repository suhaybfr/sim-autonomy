"""Figures for the IEEE paper (../paper/), all from saved runs / real model inference.

    python scripts/paper_figures.py
  fig_camera.png   a real frame from the track-4 demo-safety run, re-rendered at the logged pose and time, with the
                   YOLO (sim+real) detections and the multi-task CNN's predicted path / road curvature drawn on it
  fig_yaw.png      lane error in sign-induced slowdowns on curves, raw vs scaled vs curv, per held-out track
  fig_speed.png    copy of results/figures/speed_profile_lap.png (one full lap, C4)
  fig_osm.png      the B 500 slide (OpenStreetMap map + driven path + sim view), cropped
"""
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(os.path.dirname(ROOT), "paper")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"


def fig_camera():
    from models.mtcnn import load, predict_roi, roi_from_frame
    from sim.camera import Camera
    from sim.cnn_viz import draw_cnn
    from sim.overlay import draw, yolo_detections
    from sim.roads import make_road
    from sim.signs import SignBank
    from ultralytics import YOLO
    d = pd.read_csv(os.path.join(ROOT, "results", "demo_safety", "4.csv.gz"))
    tr, w = make_road(4)
    cam = Camera(tr, w, SignBank("eval"))
    cnn, _ = load(os.path.join(ROOT, "weights", "mtcnn_kwin.pt"))
    yolo = YOLO(os.path.join(ROOT, "weights", "yolo_signs_mix.pt"), task="detect")
    best = None
    for t in np.arange(4.5, 9.0, 0.25):   # approaching the first red light: pick the frame with the most detections
        r = d.iloc[(d.t - t).abs().idxmin()]
        img, _ = cam.render(r.x, r.y, r.theta, r.t)
        dets = yolo_detections(yolo, img)
        if best is None or len(dets) > len(best[2]):
            best = (r, img, dets)
    r, img, dets = best
    p = predict_roi(cnn, roi_from_frame(img))
    row = dict(omega_hat=p["omega"], v_nom_hat=p["v_nom"], kappa_hat=p["kappa"], sigma_kappa=p["sigma_kappa"])
    out = draw_cnn(img, row)
    dets = sorted(dets, key=lambda x: x["box"][0])
    for i, x in enumerate(dets):                       # YOLO boxes; labels alternate above / below so they never overlap
        x0, y0, x1, y1 = map(int, x["box"])
        cv2.rectangle(out, (x0, y0), (x1, y1), (48, 114, 244), 2)
        txt = f"YOLO {x['name']} {x['conf']:.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty = y0 - 8 if i % 2 == 0 else y1 + th + 8
        tx = max(2, min(x0, out.shape[1] - tw - 6))
        cv2.rectangle(out, (tx - 2, ty - th - 4), (tx + tw + 3, ty + 4), (0, 0, 0), -1)
        cv2.putText(out, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (48, 114, 244), 1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(OUT, "fig_camera.png"), out)
    print(f"fig_camera: track 4, t={r.t:.2f} s, {len(dets)} detections: {[x['name'] for x in dets]}")


def fig_yaw():
    m = pd.read_csv(os.path.join(ROOT, "results", "metrics.csv"))
    b = m[m.condition == "base"]
    modes = [("raw", "C3 full (raw)", ORANGE), ("scaled (default)", "C4 full (scaled)", BLUE), ("curv", "C5 full (curv)", AQUA)]
    tracks = sorted(b.track.astype(str).unique())
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), dpi=200)
    for ax, col, title in ((axes[0], "slow_curve_mean_abs_ect_cm", "mean |lateral error| (cm)"),
                           (axes[1], "slow_curve_max_abs_ect_cm", "worst |lateral error| (cm)")):
        agg = "mean" if "mean" in col else "max"
        for j, (lab, cfg, c) in enumerate(modes):
            vals = [getattr(b[(b.config == cfg) & (b.track.astype(str) == t)][col], agg)() for t in tracks]
            x = np.arange(len(tracks)) + (j - 1) * 0.26
            ax.bar(x, vals, 0.24, color=c, label=lab, edgecolor="white", linewidth=0.6)
        ax.set_xticks(range(len(tracks)), tracks, fontsize=7)
        ax.set_title(title, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.set_xlabel("held-out track", fontsize=7)
    axes[0].legend(fontsize=6.5, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_yaw.png"))
    print("fig_yaw written")


def main():
    os.makedirs(OUT, exist_ok=True)
    fig_camera()
    fig_yaw()
    shutil.copy(os.path.join(ROOT, "results", "figures", "speed_profile_lap.png"), os.path.join(OUT, "fig_speed.png"))
    sl = cv2.imread(os.path.join(ROOT, "results", "slides", "osm_b500_black_forest.png"))
    cv2.imwrite(os.path.join(OUT, "fig_osm.png"), sl[150:1010, 60:1720])
    print("figures in", OUT)


if __name__ == "__main__":
    main()
