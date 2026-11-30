"""16:9 slide: the real road on the OpenStreetMap map, with the robot's DRIVEN path (from a driver-mode run) mapped back
onto it, next to the simulator's top-down view of the same run. Shows that the robot drives the real road's shape.

    python scripts/osm_slide.py b500_black_forest results/driver/osm_b500_floor_it.csv
Output: results/slides/osm_<key>.png (1920x1080). Map tiles (c) OpenStreetMap contributors, fetched once and cached
(OSM tile usage policy: light use, identifying User-Agent, attribution).
"""
import io
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from PIL import Image

import config as C
from data.osm_roads import build_route, smooth

TILE_DIR = os.path.join(ROOT, "data", "osm", "tiles")
UA = {"User-Agent": "sim-autonomy-research/0.1 (one-off slide figure)"}
CREDIT = "Map data & road geometry © OpenStreetMap contributors (ODbL)"
INK, INK2, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"


def sim_to_latlon(xy_sim, meta):
    p, (cx, cy), k = meta["projection"], meta["center_m"], meta["scale_factor"]
    x = (xy_sim[:, 0] - C.ARENA / 2) / k + cx
    y = (xy_sim[:, 1] - C.ARENA / 2) / k + cy
    lon = p["lon_origin"] + x / (111320 * math.cos(math.radians(p["lat_cos"])))
    lat = p["lat_origin"] + y / 111320
    return lat, lon


def merc(lat, lon, z):
    n = 2 ** z
    x = (np.asarray(lon) + 180) / 360 * n * 256
    y = (1 - np.arcsinh(np.tan(np.radians(lat))) / math.pi) / 2 * n * 256
    return x, y


def basemap(lat, lon, max_px=1400, pad=0.15):
    """Stitch OSM tiles covering the lat/lon extent; returns (image, z, x0_px, y0_px)."""
    for z in range(17, 9, -1):
        x, y = merc(lat, lon, z)
        w, h = x.max() - x.min(), y.max() - y.min()
        if max(w, h) * (1 + 2 * pad) <= max_px:
            break
    x0, x1 = x.min() - pad * w - 40, x.max() + pad * w + 40
    y0, y1 = y.min() - pad * h - 40, y.max() + pad * h + 40
    tx0, tx1, ty0, ty1 = int(x0 // 256), int(x1 // 256), int(y0 // 256), int(y1 // 256)
    canvas = Image.new("RGB", ((tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256), (240, 240, 240))
    os.makedirs(TILE_DIR, exist_ok=True)
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            f = os.path.join(TILE_DIR, f"{z}_{tx}_{ty}.png")
            if not os.path.exists(f):
                r = requests.get(f"https://tile.openstreetmap.org/{z}/{tx}/{ty}.png", headers=UA, timeout=20)
                r.raise_for_status()
                open(f, "wb").write(r.content)
            canvas.paste(Image.open(f).convert("RGB"), ((tx - tx0) * 256, (ty - ty0) * 256))
    crop = canvas.crop((int(x0 - tx0 * 256), int(y0 - ty0 * 256), int(x1 - tx0 * 256), int(y1 - ty0 * 256)))
    return np.asarray(crop), z, x0, y0


def main(key, run_csv, out=None):
    d = json.load(open(os.path.join(ROOT, "data", "osm", f"{key}.json")))
    meta = d["meta"]
    raw = json.load(open(os.path.join(ROOT, "data", "osm", "raw", f"{key}.json")))
    xy, edges, sig_xy, ll, proj = build_route(raw)
    sm = smooth(xy, edges)
    i0, i1 = meta["window_real_m"]
    P = sm["P"][i0:i1]
    kx = 111320 * math.cos(math.radians(proj["lat_cos"]))
    road_lat, road_lon = proj["lat_origin"] + P[:, 1] / 111320, proj["lon_origin"] + P[:, 0] / kx
    run = pd.read_csv(run_csv)
    drv_lat, drv_lon = sim_to_latlon(run[["x", "y"]].to_numpy(), meta)
    img, z, x0, y0 = basemap(road_lat, road_lon)

    fig = plt.figure(figsize=(16, 9), dpi=120)
    fig.patch.set_facecolor("white")
    fig.text(0.03, 0.94, f"Real road → robot: {meta['description']}", fontsize=22, color=INK, weight="bold")
    fig.text(0.03, 0.885, f"A {meta['window_length_real_m'] / 1000:.1f} km stretch of the real road, scaled {meta['scale']} into the "
                          f"10 m arena.\nLeft: the OpenStreetMap map with the robot's driven path mapped back onto it.  "
                          f"Right: the same run in the simulator.", fontsize=12.5, color=INK2, linespacing=1.4)
    ax = fig.add_axes([0.03, 0.08, 0.55, 0.77])
    ax.imshow(img, interpolation="lanczos")
    rx, ry = merc(road_lat, road_lon, z)
    dx, dy = merc(drv_lat, drv_lon, z)
    ax.plot(rx - x0, ry - y0, color="white", lw=9, alpha=0.9, solid_capstyle="round")
    ax.plot(rx - x0, ry - y0, color=ORANGE, lw=5, alpha=0.9, solid_capstyle="round", label="road centreline from OpenStreetMap")
    ax.plot(dx - x0, dy - y0, color=BLUE, lw=2.2, label="robot's driven path (sim run, mapped back to the real map)")
    for o in meta["objects"]:
        j = min(int(round(o["s_sim"] / meta["sim_length_m"] * (len(P) - 1))), len(P) - 1)   # where the sign stands in the sim
        px, py = merc(road_lat[j], road_lon[j], z)
        txt = f"{o['value']}" if o["kind"] == "speed" else "signal"
        ax.annotate(txt, (px - x0, py - y0), xytext=(14, -14), textcoords="offset points", fontsize=10, color=INK,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#dc3c3d" if o["kind"] == "speed" else INK, lw=1.5),
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    sx, sy = merc(road_lat[0], road_lon[0], z)
    ax.annotate("start", (sx - x0, sy - y0), xytext=(-40, 10), textcoords="offset points", fontsize=10, color=INK, weight="bold")
    m_per_px = 156543.03 * math.cos(math.radians(road_lat.mean())) / 2 ** z
    bar_m = 200 if m_per_px * img.shape[1] > 800 else 100
    bx, by = img.shape[1] * 0.05, img.shape[0] * 0.95
    ax.plot([bx, bx + bar_m / m_per_px], [by, by], color=INK, lw=4)
    ax.text(bx, by - 12, f"{bar_m} m (real)", fontsize=10, color=INK)
    ax.text(img.shape[1] - 6, img.shape[0] - 6, "© OpenStreetMap contributors", fontsize=10, ha="right", va="bottom",
            color=INK, bbox=dict(fc="white", ec="none", alpha=0.8, pad=2))
    ax.set_xticks([]), ax.set_yticks([])
    ax.legend(loc="upper left", fontsize=10, framealpha=0.9)

    ax2 = fig.add_axes([0.60, 0.36, 0.30, 0.49])
    from sim.roads import make_road
    tr, world = make_road(f"osm:{key}")
    left, right = tr.edges()
    ax2.fill(np.r_[left[:, 0], right[::-1, 0]], np.r_[left[:, 1], right[::-1, 1]], color="#d4d4d4", lw=0)
    ax2.plot(tr.xy[:, 0], tr.xy[:, 1], color="#c8a400", lw=0.8, ls="--")
    sc = ax2.scatter(run.x, run.y, c=run.v_act, cmap="Blues", vmin=0, vmax=1.0, s=3)
    for o in world.objects:
        x, y = o.pos
        if o.kind == "speed":
            ax2.plot(x, y, "o", ms=15, mfc="white", mec="#dc3c3d", mew=2)
            ax2.text(x, y, str(o.value), ha="center", va="center", fontsize=7)
        else:
            ax2.plot(x, y, "s", ms=10, mfc=INK, mec="white")
    ax2.set_xlim(0, C.ARENA), ax2.set_ylim(0, C.ARENA), ax2.set_aspect("equal")
    ax2.set_xlabel("m (sim arena)", color=INK2), ax2.set_title("In the simulator (10 m arena), coloured by speed", loc="left", color=INK)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)
    cb = fig.colorbar(sc, cax=fig.add_axes([0.915, 0.40, 0.012, 0.40]))
    cb.set_label("robot speed (m/s)")
    over = 100 * (run.v_act > run.true_limit * 1.05 + 1e-9).mean()
    lim_txt = ", ".join(f"{o['value']} km/h" + (" (rounded from OSM " + o['provenance'].split('=')[1].split(' ')[0] + ")" if o.get("rounded") else "")
                        for o in meta["objects"] if o["kind"] == "speed")
    facts = [f"Real stretch: {meta['window_length_real_m'] / 1000:.2f} km  ->  {meta['sim_length_m']:.1f} m of track ({meta['scale']})",
             f"Tightest real bend: radius {meta['min_radius_real_m']:.0f} m",
             f"Posted limits from OSM: {lim_txt}",
             f"Traffic signals from OSM: {sum(o['kind'] == 'light' for o in meta['objects'])}",
             f"This run: driver floors it (120); within the limit {100 - over:.1f}% of the time",
             ("Steering: the CNN, from the camera only" if run.get("steer", pd.Series(["gt"])).iloc[0] == "cnn"
              else "Steering: ideal path (stand-in, not the CNN)") +
             f" (max lane error {100 * run.e_ct.abs().max():.1f} cm)",
             "Geometry: OSM centreline, smoothed 12 m along the road",
             "Lane width is not to scale (the robot's 0.4 m lane)"]
    fig.text(0.60, 0.29, "\n".join(facts), fontsize=11.5, color=INK, va="top", linespacing=1.55)
    fig.text(0.03, 0.03, CREDIT, fontsize=11, color=INK2)
    out = out or os.path.join(ROOT, "results", "slides", f"osm_{key}.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print("slide:", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
