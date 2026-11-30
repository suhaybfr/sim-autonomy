"""Phase 2 evidence: the expert drives while the camera renders every 20 Hz frame; GT boxes drawn into an mp4.

Outputs (results/phase2/):
  expert_seed<S>_<split>.mp4   the drive, with GT boxes, class names and a HUD
  montage_<split>.png          selected frames (for quick viewing)
  split_compare.png            the same poses rendered with train vs eval crops
  labels.csv                   every GT label (frame, class, box, distance, visibility)
Also prints render FPS, label counts per class, and a PRELIMINARY YOLO sanity check (Phase 3 does the real one).
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import pandas as pd

import config as C
from sim.camera import Camera
from sim.expert import run_expert
from sim.signs import SignBank
from sim.track import Track
from sim.video import to_h264
from sim.overlay import draw, iou
from sim.world import World

SIZE_BINS = [0, 16, 24, 32, 48, 64, 96, 128, 10_000]
SIZE_LABELS = ["<16", "16-24", "24-32", "32-48", "48-64", "64-96", "96-128", ">=128"]
DIST_BINS = [0, 1, 1.5, 2, 3, 4, 6, 100]
DIST_LABELS = ["<1 m", "1-1.5", "1.5-2", "2-3", "3-4", "4-6", ">=6 m"]


def size_figure(lab, gt, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, blue = "#191919", "#666666", "#257de0"
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": ink2, "xtick.color": ink2, "ytick.color": ink2, "axes.labelcolor": ink2})
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    h = (lab.y1 - lab.y0).to_numpy()
    axes[0].hist(h, bins=np.arange(0, h.max() + 8, 8), color=blue, edgecolor="white", linewidth=1)
    axes[0].axvline(np.median(h), color=ink, lw=1, ls="--")
    axes[0].text(np.median(h), axes[0].get_ylim()[1] * 0.95, f" median {np.median(h):.0f} px", color=ink, va="top")
    axes[0].set_xlabel("GT box height (px)"), axes[0].set_ylabel("boxes")
    axes[0].set_title(f"GT sign/light box heights ({len(h)} boxes, all frames)", loc="left", color=ink)
    for ax, col, labels, xl in ((axes[1], "size", SIZE_LABELS, "box height (px)"),
                                (axes[2], "distance", DIST_LABELS, "distance to sign (m)")):
        r = gt.groupby(col, observed=False).hit.agg(["sum", "count"]).reindex(labels)
        rec = (r["sum"] / r["count"]).to_numpy(dtype=float)
        x = np.arange(len(labels))
        ax.bar(x, np.nan_to_num(rec), color=blue, width=0.7)
        for xi, (rv, n) in enumerate(zip(rec, r["count"])):
            ax.text(xi, (0 if np.isnan(rv) else rv) + 0.02, "n=0" if n == 0 else f"{rv:.2f}\nn={int(n)}",
                    ha="center", va="bottom", fontsize=7.5, color=ink)
        ax.set_xticks(x, labels), ax.set_ylim(0, 1.15), ax.set_xlabel(xl), ax.set_ylabel("recall (IoU>=0.5, conf>=0.5)")
        ax.set_title(f"PRELIMINARY YOLO recall by {col}", loc="left", color=ink)
    fig.savefig(out, bbox_inches="tight", dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--laps", type=int, default=2)
    ap.add_argument("--split", default="eval", choices=["train", "eval"])
    ap.add_argument("--out", default="results/phase2")
    ap.add_argument("--no_yolo", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    tr = Track(a.seed)
    world = World(tr)
    cam = Camera(tr, world, SignBank(a.split))
    vid_path = os.path.join(a.out, f"expert_seed{a.seed}_{a.split}.mp4")
    vw = cv2.VideoWriter(vid_path, cv2.VideoWriter_fourcc(*"mp4v"), C.CONTROL_HZ, (C.CAM_W, C.CAM_H))
    frames, rows, render_ms = {}, [], []
    poses = []

    def on_step(t, robot, row):
        t0 = time.perf_counter()
        img, labels = cam.render(robot.x, robot.y, robot.theta, t)
        render_ms.append(1000 * (time.perf_counter() - t0))
        k = len(poses)
        poses.append((robot.x, robot.y, robot.theta, t))
        lights = " ".join(f"TL{o.oid}:{o.light_state(t)[0].upper()}" for o in world.of_kind("light"))
        hud = [f"t={t:5.1f}s  v={robot.v:.2f} m/s  v_ref={row['v_ref']:.2f}  active={row['active']}",
               f"sign limit {row['sign_units']:.0f} ({row['sign_units'] * C.ALPHA_SCALE:.2f} m/s)  {lights}  "
               f"{row['stop_state']}  [{a.split} crops, GT only]"]
        vw.write(draw(img, labels, hud))
        for lb in labels:
            rows.append(dict(frame=k, t=t, cls=lb["cls"], name=lb["name"], oid=lb["oid"], x0=lb["box"][0],
                             y0=lb["box"][1], x1=lb["box"][2], y1=lb["box"][3], dist=lb["dist"], vis=lb["vis"]))
        frames[k] = (img, labels, hud)

    df, summ = run_expert(tr, world, laps=a.laps, on_step=on_step)
    vw.release()
    to_h264(vid_path)
    lab = pd.DataFrame(rows)
    lab.to_csv(os.path.join(a.out, "labels.csv"), index=False)
    n_frames = len(poses)

    print(f"track seed {a.seed}: {tr.length:.1f} m, {len(world.objects)} objects, {summ['laps_done']} laps, "
          f"{n_frames} frames ({n_frames / C.CONTROL_HZ:.0f} s of video)")
    print(f"render time per frame: mean {np.mean(render_ms):.1f} ms, p95 {np.percentile(render_ms, 95):.1f} ms, "
          f"max {np.max(render_ms):.1f} ms  ->  {1000 / np.mean(render_ms):.0f} FPS")
    print(f"frames with >=1 GT label: {lab.frame.nunique()} / {n_frames}")
    if len(lab):
        g = lab.groupby("name").agg(boxes=("frame", "size"), objects=("oid", "nunique"),
                                    h_med=("y1", lambda s: float(np.median(s - lab.loc[s.index, 'y0']))),
                                    dist_min=("dist", "min"), dist_max=("dist", "max"))
        print(g.round(2).to_string())
        h = (lab.y1 - lab.y0).to_numpy()
        q = np.percentile(h, [5, 10, 25, 50, 75, 90, 95])
        print(f"GT box height (px), all {len(h)} boxes: min {h.min()}  p5 {q[0]:.0f}  p10 {q[1]:.0f}  p25 {q[2]:.0f}  "
              f"median {q[3]:.0f}  p75 {q[4]:.0f}  p90 {q[5]:.0f}  p95 {q[6]:.0f}  max {h.max()}")
        cnt = pd.cut(pd.Series(h), SIZE_BINS, right=False, labels=SIZE_LABELS).value_counts().reindex(SIZE_LABELS)
        print("   by size bucket: " + ",  ".join(f"{k}: {v} ({100 * v / len(h):.0f}%)" for k, v in cnt.items()))

    # ---- montage of interesting frames
    picks = []
    for name in ("Red Light", "Green Light", "Stop"):
        sub = lab[lab.name == name]
        if len(sub):
            sub = sub.assign(h=sub.y1 - sub.y0)
            picks.append(int(sub.loc[sub.h.idxmax() if name != "Green Light" else sub.h.idxmin(), "frame"]))
    sp = lab[lab.name.str.startswith("Speed")]
    if len(sp):
        picks += [int(f) for f in sp.frame.drop_duplicates().iloc[np.linspace(0, sp.frame.nunique() - 1, 4).astype(int)]]
    picks += [int(n_frames * q) for q in (0.15, 0.6)]
    picks = list(dict.fromkeys(picks))[:8]
    tiles = [cv2.resize(draw(*frames[k]), (480, 360)) for k in picks]
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(os.path.join(a.out, f"montage_{a.split}.png"),
                np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))

    # ---- same poses, train vs eval crops
    other = "train" if a.split == "eval" else "eval"
    cam2 = Camera(tr, world, SignBank(other))
    cmp_rows = []
    for k in picks[:3]:
        x, y, th, t = poses[k]
        i1, l1 = cam.render(x, y, th, t)
        i2, l2 = cam2.render(x, y, th, t)
        cmp_rows.append(np.hstack([cv2.resize(draw(i1, l1, [f"{a.split} crops"]), (480, 360)),
                                   cv2.resize(draw(i2, l2, [f"{other} crops"]), (480, 360))]))
    cv2.imwrite(os.path.join(a.out, "split_compare.png"), np.vstack(cmp_rows))

    # ---- PRELIMINARY YOLO sanity check (unmodified weights, tau = 0.5); Phase 3 does the real evaluation
    if not a.no_yolo and len(lab):
        from ultralytics import YOLO
        model = YOLO(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "weights",
                                  "yolo_signs.pt"), task="detect")
        tp = fn = fp = 0
        per = {}
        gt_rows = []
        yolo_tiles = []
        for k in sorted(lab.frame.unique())[::3]:
            img, labels, hud = frames[k]
            r = model.predict(img, conf=C.YOLO_CONF, verbose=False, device=0)[0]
            dets = [dict(box=b.tolist(), cls=int(c), name=r.names[int(c)], conf=float(s))
                    for b, c, s in zip(r.boxes.xyxy.cpu(), r.boxes.cls.cpu(), r.boxes.conf.cpu())]
            used = set()
            for lb in labels:
                m = next((i for i, d in enumerate(dets) if i not in used and d["cls"] == lb["cls"]
                          and iou(d["box"], lb["box"]) >= 0.5), None)
                hit = m is not None
                tp += hit
                fn += not hit
                per.setdefault(lb["name"], [0, 0])[0 if hit else 1] += 1
                gt_rows.append(dict(h=lb["box"][3] - lb["box"][1], dist=lb["dist"], hit=hit, name=lb["name"]))
                if hit:
                    used.add(m)
            fp += len(dets) - len(used)
            if len(yolo_tiles) < 8 and k in picks:
                yolo_tiles.append(cv2.resize(draw(img, labels, ["GT (coloured) vs YOLO tau=0.5 (orange)"], dets),
                                             (480, 360)))
        print(f"PRELIMINARY YOLO check on every 3rd labelled frame (IoU>=0.5, same class, conf>={C.YOLO_CONF}): "
              f"TP {tp}, FN {fn}, FP {fp}  ->  recall {tp / max(tp + fn, 1):.2f}, precision {tp / max(tp + fp, 1):.2f}")
        for name, (h, m) in sorted(per.items()):
            print(f"   {name:16s} hit {h:4d}  miss {m:4d}")
        gt = pd.DataFrame(gt_rows)
        gt["size"] = pd.cut(gt.h, SIZE_BINS, right=False, labels=SIZE_LABELS)
        gt["distance"] = pd.cut(gt.dist, DIST_BINS, right=False, labels=DIST_LABELS)
        for col in ("size", "distance"):
            r = gt.groupby(col, observed=False).hit.agg(["sum", "count"])
            print(f"   recall by {col}: " + ",  ".join(
                f"{k}: {int(v['sum'])}/{int(v['count'])}" + (f" = {v['sum'] / v['count']:.2f}" if v['count'] else "")
                for k, v in r.iterrows()))
        gt.to_csv(os.path.join(a.out, f"yolo_prelim_{a.split}.csv"), index=False)
        size_figure(lab, gt, os.path.join(a.out, f"box_sizes_{a.split}.png"))
        if yolo_tiles:
            while len(yolo_tiles) % 4:
                yolo_tiles.append(np.zeros_like(yolo_tiles[0]))
            cv2.imwrite(os.path.join(a.out, f"yolo_preview_{a.split}.png"),
                        np.vstack([np.hstack(yolo_tiles[i:i + 4]) for i in range(0, len(yolo_tiles), 4)]))
    print("video:", os.path.abspath(vid_path))


if __name__ == "__main__":
    main()
