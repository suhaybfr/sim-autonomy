"""Sign / traffic-light images cut from the user's YOLO dataset, and a bank that serves them to the renderer.

Split policy (user decision 2026-11-30):
  assets/signs/train/<class>/  <- crops from the dataset's TRAIN images: CNN training data + YOLO fine-tuning only
  assets/signs/eval/<class>/   <- crops from VALID + TEST images: held-out YOLO evaluation frames + experiment/demo runs
The deployed YOLO model was trained on the train split, so train crops must never appear in evaluation frames.

Crops are saved as RGBA PNGs (BGRA in OpenCV). Speed-limit and Stop crops are resized to a square (Roboflow's
640x640 "stretch" made the round signs oval) and get a circular / octagonal alpha mask. Lights keep their
aspect ratio and a rectangular mask.

    python -m sim.signs --dataset "../Self-Driving Cars.v4-version-4-prescan-640x640.yolov11"
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np

import config as C

ASSET_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "signs")
SPLITS = {"train": ["train"], "eval": ["valid", "test"]}
SIGN_PX = 96             # saved size (square) for speed/stop crops
LIGHT_H_PX = 96          # saved height for light crops
MIN_H = {"sign": 32, "light": 24}
FALLBACK_MIN_H = 16      # if a class keeps < 5 crops, relax to this
LIGHT_MAX_ASPECT = 0.8  # w/h; horizontal housings are kept on disk but not rendered
MAX_PER_CLASS = {"train": 250, "eval": 10_000}


def class_dir(name: str) -> str:
    return name.replace(" ", "_")


def kind_of(name: str) -> str:
    return "light" if name.endswith("Light") else ("stop" if name == "Stop" else "speed")


def _mask(kind: str, w: int, h: int) -> np.ndarray:
    """Anti-aliased alpha mask (drawn at 4x, area-downsampled)."""
    s = 4
    m = np.zeros((h * s, w * s), np.uint8)
    if kind == "speed":
        cv2.ellipse(m, (w * s // 2, h * s // 2), (w * s // 2 - 1, h * s // 2 - 1), 0, 0, 360, 255, -1)
    elif kind == "stop":
        r = min(w, h) * s / 2 - 1
        ang = np.deg2rad(22.5 + 45 * np.arange(8))
        pts = np.c_[w * s / 2 + r / np.cos(np.pi / 8) * np.cos(ang), h * s / 2 + r / np.cos(np.pi / 8) * np.sin(ang)]
        pts = np.clip(pts, 0, [w * s - 1, h * s - 1])
        cv2.fillConvexPoly(m, np.round(pts).astype(np.int32), 255)
    else:
        m[:] = 255
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA)


def _quality_ok(crop: np.ndarray, kind: str) -> bool:
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if kind == "light":
        return g.max() >= 150  # a lamp must actually be lit
    c = g[g.shape[0] // 6: -g.shape[0] // 6 or None, g.shape[1] // 6: -g.shape[1] // 6 or None]
    return c.mean() >= 50 and c.std() >= 25  # drop very dark / washed-out crops


def extract_assets(dataset_dir: str, out_root: str = ASSET_ROOT, seed: int = 0):
    rng = np.random.default_rng(seed)
    report = {}
    for split, ds_splits in SPLITS.items():
        cands = {k: [] for k in C.CLASS_NAMES}
        for ds in ds_splits:
            for lf in sorted(glob.glob(os.path.join(dataset_dir, ds, "labels", "*.txt"))):
                for li, line in enumerate(open(lf)):
                    k, cx, cy, w, h = map(float, line.split())
                    cands[int(k)].append((ds, lf, li, cx, cy, w, h))
        report[split] = {}
        for k, name in C.CLASS_NAMES.items():
            kind = kind_of(name)
            grp = "light" if kind == "light" else "sign"
            rows = []
            for min_h in (MIN_H[grp], FALLBACK_MIN_H):
                rows, stats = _collect(cands[k], kind, min_h)
                if len(rows) >= 5:
                    break
            if len(rows) > MAX_PER_CLASS[split]:
                rows = [rows[i] for i in sorted(rng.choice(len(rows), MAX_PER_CLASS[split], replace=False))]
            d = os.path.join(out_root, split, class_dir(name))
            os.makedirs(d, exist_ok=True)
            for f in glob.glob(os.path.join(d, "*.png")):
                os.remove(f)
            meta = []
            for i, (img, src) in enumerate(rows):
                fn = f"{i:04d}.png"
                cv2.imwrite(os.path.join(d, fn), img)
                meta.append(dict(file=fn, **src))
            json.dump(meta, open(os.path.join(d, "sources.json"), "w"), indent=0)
            report[split][name] = dict(candidates=len(cands[k]), saved=len(rows), min_h=min_h, **stats)
    json.dump(report, open(os.path.join(out_root, "report.json"), "w"), indent=1)
    return report


def _collect(cands, kind, min_h):
    out, n_small, n_edge, n_quality = [], 0, 0, 0
    cache = {}
    for ds, lf, li, cx, cy, w, h in cands:
        if h * 640 < min_h:
            n_small += 1
            continue
        x0, y0, x1, y1 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        if min(x0, y0) < 0.004 or max(x1, y1) > 0.996:
            n_edge += 1
            continue
        ip = lf.replace(os.sep + "labels" + os.sep, os.sep + "images" + os.sep)[:-4] + ".jpg"
        if ip not in cache:
            cache.clear()
            cache[ip] = cv2.imread(ip)
        img = cache[ip]
        H, W = img.shape[:2]
        crop = img[int(round(y0 * H)):int(round(y1 * H)), int(round(x0 * W)):int(round(x1 * W))]
        if crop.size == 0 or not _quality_ok(crop, kind):
            n_quality += 1
            continue
        if kind == "light":
            tw = max(8, int(round(LIGHT_H_PX * crop.shape[1] / crop.shape[0])))
            tw = min(tw, 4 * LIGHT_H_PX)
            th = LIGHT_H_PX
        else:
            tw = th = SIGN_PX
        interp = cv2.INTER_AREA if crop.shape[0] > th else cv2.INTER_CUBIC
        rgb = cv2.resize(crop, (tw, th), interpolation=interp)
        bgra = np.dstack([rgb, _mask(kind, tw, th)])
        out.append((bgra, dict(split=ds, label=os.path.basename(lf), line=li, box_h_px=round(h * 640, 1))))
    return out, dict(too_small=n_small, at_image_edge=n_edge, failed_quality=n_quality)


class SignBank:
    """In-memory crops for one split. pick(name, key) is deterministic in `key`."""

    def __init__(self, split: str, root: str = ASSET_ROOT):
        assert split in SPLITS, split
        self.split = split
        self.crops = {}
        for name in C.CLASS_NAMES.values():
            files = sorted(glob.glob(os.path.join(root, split, class_dir(name), "*.png")))
            if not files:
                raise FileNotFoundError(f"no {split} crops for {name!r}; run python -m sim.signs --dataset ...")
            imgs = [cv2.imread(f, cv2.IMREAD_UNCHANGED) for f in files]
            if kind_of(name) == "light":  # only vertical housings: they stand on a pole, 0.15 m tall
                imgs = [im for im in imgs if im.shape[1] / im.shape[0] <= LIGHT_MAX_ASPECT]
            self.crops[name] = imgs
        self._pyr = {}

    def count(self, name):
        return len(self.crops[name])

    def pick(self, name: str, key) -> int:
        return int(np.random.default_rng(key).integers(self.count(name)))

    def get(self, name: str, idx: int, target_h: float) -> np.ndarray:
        """BGRA crop pre-shrunk (by powers of 2) to at most ~2x the on-screen height, to avoid aliasing."""
        base = self.crops[name][idx]
        level = 0
        while base.shape[0] / 2 ** (level + 1) >= 2 * max(target_h, 1) and base.shape[0] / 2 ** (level + 1) >= 8:
            level += 1
        key = (name, idx, level)
        if key not in self._pyr:
            img = base
            for _ in range(level):
                img = cv2.pyrDown(img)
            self._pyr[key] = img
        return self._pyr[key]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    a = ap.parse_args()
    rep = extract_assets(a.dataset)
    print(f"{'class':16s} {'train cand/saved':>17s} {'eval cand/saved':>16s}   (eval drops: small/edge/quality)")
    for name in C.CLASS_NAMES.values():
        t, e = rep["train"][name], rep["eval"][name]
        print(f"{name:16s} {t['candidates']:>8d}/{t['saved']:<8d} {e['candidates']:>7d}/{e['saved']:<8d}"
              f"   {e['too_small']}/{e['at_image_edge']}/{e['failed_quality']}" + (f"  (min_h relaxed to {e['min_h']})" if e['min_h'] != MIN_H['light' if name.endswith('Light') else 'sign'] else ""))
