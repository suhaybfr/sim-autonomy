"""Phase 3 data generation: drive the expert on 40 random tracks, render the camera, save CNN ROIs + YOLO frames.

Per track, driving is split into segments of 4-12 s. Each segment:
  * may start with a random RESET: teleport to a random point with lateral offset U(-0.15, 0.15) m and heading
    error U(-20, 20) deg (recovery data),
  * is either CLEAN (the expert drives) or NOISY (expert command + Ornstein-Uhlenbeck noise on omega and v drives,
    but the recorded labels are still the expert's labels at the actual pose),
  * re-picks the sign crop for every object, and draws a random photometric setting (70 % of segments).
The robot is also reset if it leaves the road (|e_ct| > w/2 + 0.10 m or |heading error| > 45 deg). Frames are recorded
only with |e_ct| <= w/2 + 0.05 m and |heading error| <= 30 deg (beyond that the road can leave the ROI and the labels
are not inferable from the image). omega* is stored clipped to +-OMEGA_MAX in the npz (the head's range); the CSV keeps it raw.

Outputs
  data/cnn/<split>/track_<seed>.npz   roi uint8 (N, 66, 200, 3) BGR + label arrays
  data/cnn/<split>/track_<seed>.csv   per-sample metadata (pose, errors, mode, photometric, labels)
  data/yolo/images|labels/<split>/    full 640x480 JPEG frames with >= 1 sign/light, YOLO-format labels
  data/yolo/meta_<split>.csv          per-box metadata (class, box, distance, visibility, height)
  data/yolo/data.yaml                 ultralytics dataset file (the model's exact class names)
  data/summary.json

Split by TRACK (never mixed). Sign crops follow the user's rule: train/val tracks render dataset-TRAIN crops;
test tracks render VALID+TEST ("eval") crops.
"""
import argparse
import json
import math
import os
import shutil
import sys
import time
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2
import numpy as np
import pandas as pd

import config as C
from control.actuation import command_wheels
from sim.camera import Camera, Photometric, to_yolo_lines
from sim.expert import Expert
from sim.motor import DriveTrain
from sim.robot import DiffDriveRobot
from sim.signs import SignBank
from sim.track import Track, wrap_angle
from sim.world import World

SPLITS = {"train": list(range(1000, 1030)), "val": list(range(1030, 1034)), "test": list(range(1034, 1040))}
CROPS = {"train": "train", "val": "train", "test": "eval", "osm": "eval"}
OSM_SPLIT = ["osm:thamarassery_ghat", "osm:b500_black_forest"]   # real roads: held-out TEST only, never trained on
ROI_PER_TRACK = 750
FULL_PER_TRACK = {"train": 75, "val": 75, "test": 150, "osm": 150}
RECORD_EVERY = 2            # record at 10 Hz
STILL_RECORD_EVERY = 20     # while standing still (stop sign / red light) record only every 1 s
MAX_STEPS = 8000


class OU:
    """Ornstein-Uhlenbeck noise with stationary std `sigma` and correlation time `tau`."""

    def __init__(self, rng, sigma, tau, dt=C.DT):
        self.rng, self.sigma, self.tau, self.dt, self.x = rng, sigma, tau, dt, 0.0

    def step(self):
        self.x += -self.x * self.dt / self.tau + self.sigma * math.sqrt(2 * self.dt / self.tau) * self.rng.standard_normal()
        return self.x


def roi_of(img):
    return cv2.resize(img[C.ROI_Y0:], (C.ROI_W, C.ROI_H), interpolation=cv2.INTER_AREA)


def gen_track(job):
    cv2.setNumThreads(1)
    seed, split, values, out = job
    t_start = time.time()
    rng = np.random.default_rng([sum(map(ord, str(seed))), 99])
    if str(seed).startswith("osm:"):
        from sim.roads import make_road
        tr, world = make_road(seed)          # real OSM limits and signals are kept as mapped
    else:
        tr = Track(seed)
        world = World(tr)
        world.assign_speed_values(values)
    name = str(seed).replace("osm:", "osm_")
    cam = Camera(tr, world, SignBank(CROPS[split]))
    L = tr.length
    expert = Expert(tr, world)
    p0 = tr.drive_point(0.0)
    robot = DiffDriveRobot(p0[0], p0[1], float(tr.heading(0.0)))
    drive = DriveTrain(battery_sag=False)
    st = dict(s=None, idx=None, S=0.0)
    st["s"], st["idx"] = tr.nearest(robot.x, robot.y)
    st["S"] = st["s"]

    lo_s, hi_s = (0.0, L) if tr.periodic else (0.3, L - 2.5)   # open roads: keep away from the ends

    def teleport(lateral, dheading, s_new=None):
        s_new = rng.uniform(lo_s, hi_s) if s_new is None else min(max(s_new, lo_s), hi_s)
        psi = float(tr.heading(s_new))
        n = np.array([-math.sin(psi), math.cos(psi)])
        q = tr.drive_point(s_new) + n * lateral
        robot.x, robot.y, robot.theta = float(q[0]), float(q[1]), float(wrap_angle(psi + dheading))
        s2, idx = tr.nearest(robot.x, robot.y)
        st["S"] += (s2 - st["s"]) % L
        st["s"], st["idx"] = s2, idx

    noise_w, noise_v = OU(rng, 0.8, 0.5), OU(rng, 0.15, 1.0)
    h = C.DT / C.PHYSICS_SUBSTEPS
    full_target = FULL_PER_TRACK[split]
    full_gap = max(1, ROI_PER_TRACK * RECORD_EVERY // full_target)
    rois, rows, box_rows = [], [], []
    t, step, seg, seg_end, mode, photo = 0.0, 0, -1, 0.0, "clean", Photometric()
    last_full, n_full, n_resets, n_offroad = -10 ** 9, 0, 0, 0
    img_dir = os.path.join(out, "yolo", "images", split)
    lab_dir = os.path.join(out, "yolo", "labels", split)

    while len(rois) < ROI_PER_TRACK and step < MAX_STEPS:
        if t >= seg_end:
            seg += 1
            seg_end = t + rng.uniform(4.0, 12.0)
            mode = "noisy" if rng.random() < 0.4 else "clean"
            cam.repick_crops(seg)
            photo = Photometric.random(rng) if rng.random() < 0.7 else Photometric(seed=int(rng.integers(1 << 31)))
            if rng.random() < 0.6:
                teleport(rng.uniform(-0.15, 0.15), math.radians(rng.uniform(-20, 20)))
                n_resets += 1
        s_new, idx, e_ct, e_psi = tr.errors(robot.x, robot.y, robot.theta, hint=st["idx"])
        if not tr.periodic and s_new > L - 1.5:            # end of an open road: start again somewhere else
            teleport(rng.uniform(-0.15, 0.15), math.radians(rng.uniform(-20, 20)))
            n_resets += 1
            continue
        st["S"] += (s_new - st["s"] + L / 2) % L - L / 2
        st["s"], st["idx"] = s_new, idx
        w_here = float(tr.width_at(s_new))
        if abs(e_ct) > w_here / 2 + 0.10 or abs(e_psi) > math.radians(45):
            teleport(rng.uniform(-0.15, 0.15), math.radians(rng.uniform(-20, 20)), s_new)
            n_offroad += 1
            continue
        cmd = expert.step(t, st["S"], s_new, robot.x, robot.y, robot.theta, robot.v)
        nw, nv = noise_w.step(), noise_v.step()
        if mode == "noisy":
            v_drive = max(0.0, cmd["v_ref"] * (1.0 + nv))
            w_drive = float(np.clip(cmd["omega_cmd"] + nw, -C.OMEGA_MAX, C.OMEGA_MAX))
        else:
            v_drive, w_drive = cmd["v_ref"], cmd["omega_cmd"]

        still = abs(robot.v) < 0.02
        if (step % (STILL_RECORD_EVERY if still else RECORD_EVERY) == 0 and abs(e_ct) <= w_here / 2 + 0.05
                and abs(e_psi) <= math.radians(30)):
            img, labels = cam.render(robot.x, robot.y, robot.theta, t)
            img = photo.apply(img, step)
            rois.append(roi_of(img))
            rows.append(dict(track=seed, split=split, step=step, t=round(t, 3), seg=seg, mode=mode,
                             x=robot.x, y=robot.y, theta=robot.theta, s=s_new, e_ct=e_ct, e_psi=e_psi,
                             v_act=robot.v, omega_act=robot.omega, width=w_here, surface=int(tr.surface_at(s_new)),
                             v_nom_star=cmd["v_nom_star"], omega_star=cmd["omega_star"], kappa_star=cmd["kappa_star"],
                             kappa_pp=cmd["kappa_pp"], v_ref=cmd["v_ref"], active=cmd["active"],
                             ph_b=photo.brightness, ph_c=photo.contrast, ph_blur=photo.blur_sigma, ph_noise=photo.noise_sigma,
                             n_labels=len(labels)))
            if labels and step - last_full >= full_gap and n_full < full_target:
                fname = f"t{name}_{step:05d}"
                cv2.imwrite(os.path.join(img_dir, fname + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                with open(os.path.join(lab_dir, fname + ".txt"), "w") as f:
                    f.write("\n".join(to_yolo_lines(labels)) + "\n")
                for lb in labels:
                    x0, y0, x1, y1 = lb["box"]
                    box_rows.append(dict(image=fname, track=seed, cls=lb["cls"], name=lb["name"], x0=x0, y0=y0, x1=x1,
                                         y1=y1, h=y1 - y0, w=x1 - x0, dist=lb["dist"], vis=lb["vis"], mode=mode))
                last_full, n_full = step, n_full + 1

        wh = command_wheels(v_drive, w_drive)
        for j in range(C.PHYSICS_SUBSTEPS):
            v_l, v_r, _ = drive.step(t + j * h, wh["duty_L"], wh["dir_L"], wh["duty_R"], wh["dir_R"], h)
            robot.step(v_l, v_r, h)
        t += C.DT
        step += 1

    meta = pd.DataFrame(rows)
    d = os.path.join(out, "cnn", split)
    np.savez(os.path.join(d, f"track_{name}.npz"), roi=np.stack(rois),
             v_nom=meta.v_nom_star.to_numpy(np.float32),
             omega=np.clip(meta.omega_star.to_numpy(np.float32), -C.OMEGA_MAX, C.OMEGA_MAX),
             kappa=meta.kappa_star.to_numpy(np.float32))
    meta.to_csv(os.path.join(d, f"track_{name}.csv"), index=False)
    return dict(seed=seed, split=split, length=round(L, 1), objects=len(world.objects),
                speed_values=[o.value for o in world.of_kind("speed")], rois=len(rois), full_frames=n_full,
                boxes=len(box_rows), steps=step, sim_time=round(t, 1), segments=seg + 1, resets=n_resets,
                offroad_resets=n_offroad, noisy_frac=round(float((meta["mode"] == "noisy").mean()), 3),
                wall_s=round(time.time() - t_start, 1)), box_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "data"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max_tracks", type=int, default=0, help="per split, for quick tests")
    ap.add_argument("--osm_only", action="store_true", help="only (re)generate the held-out OSM-road test split")
    a = ap.parse_args()
    if a.osm_only:
        return gen_osm(a)
    for sub in ("cnn", "yolo"):
        shutil.rmtree(os.path.join(a.out, sub), ignore_errors=True)
    for split in SPLITS:
        os.makedirs(os.path.join(a.out, "cnn", split), exist_ok=True)
        for k in ("images", "labels"):
            os.makedirs(os.path.join(a.out, "yolo", k, split), exist_ok=True)

    # class-balanced speed-limit values: each split walks through shuffled copies of all 12 values, track by track
    jobs = []
    for i, (split, seeds) in enumerate(SPLITS.items()):
        seeds = seeds[:a.max_tracks] if a.max_tracks else seeds
        vrng = np.random.default_rng([4242, i])
        pool = []
        for seed in seeds:
            n = len(World(Track(seed)).of_kind("speed"))
            while len(pool) < n:
                pool += list(vrng.permutation(C.SPEED_LIMIT_VALUES))
            jobs.append((seed, split, [int(v) for v in pool[:n]], a.out))
            pool = pool[n:]

    t0 = time.time()
    with Pool(a.workers) as pool:
        results = pool.map(gen_track, jobs, chunksize=1)
    summaries = [r[0] for r in results]
    for split in SPLITS:
        boxes = [b for (sm, bx) in results if sm["split"] == split for b in bx]
        pd.DataFrame(boxes).to_csv(os.path.join(a.out, "yolo", f"meta_{split}.csv"), index=False)
    with open(os.path.join(a.out, "yolo", "data.yaml"), "w") as f:
        f.write(f"path: {os.path.join(a.out, 'yolo')}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                f"nc: {len(C.CLASS_NAMES)}\nnames:\n" + "".join(f"  {k}: {v}\n" for k, v in C.CLASS_NAMES.items()))
    json.dump(dict(splits={k: v for k, v in SPLITS.items()}, crops=CROPS, tracks=summaries,
                   wall_s=round(time.time() - t0, 1)), open(os.path.join(a.out, "summary.json"), "w"), indent=1)

    df = pd.DataFrame(summaries)
    print(df.groupby("split").agg(tracks=("seed", "size"), rois=("rois", "sum"), full_frames=("full_frames", "sum"),
                                  boxes=("boxes", "sum"), sim_time=("sim_time", "sum"), resets=("resets", "sum"),
                                  offroad_resets=("offroad_resets", "sum"), noisy_frac=("noisy_frac", "mean"))
          .reindex(list(SPLITS)).to_string())
    print(f"wall time {time.time() - t0:.0f} s with {a.workers} workers")


def gen_osm(a):
    for k in ("images", "labels"):
        shutil.rmtree(os.path.join(a.out, "yolo", k, "osm"), ignore_errors=True)
        os.makedirs(os.path.join(a.out, "yolo", k, "osm"))
    shutil.rmtree(os.path.join(a.out, "cnn", "osm"), ignore_errors=True)
    os.makedirs(os.path.join(a.out, "cnn", "osm"))
    with Pool(min(a.workers, len(OSM_SPLIT))) as pool:
        results = pool.map(gen_track, [(k, "osm", None, a.out) for k in OSM_SPLIT])
    pd.DataFrame([b for _, bx in results for b in bx]).to_csv(os.path.join(a.out, "yolo", "meta_osm.csv"), index=False)
    json.dump([r[0] for r in results], open(os.path.join(a.out, "summary_osm.json"), "w"), indent=1)
    for sm, bx in results:
        print({k: sm[k] for k in ("seed", "length", "objects", "rois", "full_frames", "boxes", "resets", "offroad_resets", "noisy_frac")})


if __name__ == "__main__":
    main()
