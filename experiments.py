"""Phase 7 experiments: held-out tracks 2000-2004 x 3 seeds, headless, 1 lap each, for every configuration; extra conditions
(battery sag, lighting shift, latency sweep 0/100/200/400 ms) on configs 5 (brief) and 4 (scaled, the default); configs 4/5
also on the two real OpenStreetMap roads. Results: results/metrics.csv (+ per-run logs/summaries in results/runs/).

    python experiments.py --workers 4          # resumable: finished runs are skipped
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(ROOT, "results", "runs")
W = lambda f: os.path.join(ROOT, "weights", f)
TRACKS = [2000, 2001, 2002, 2003, 2004]
SEEDS = [1, 2, 3]
CONFIGS = {
    "C1 CNN only (raw)": ["--no_yolo", "--no_curv", "--yaw", "raw"],
    "C2 +curvature (raw)": ["--no_yolo", "--yaw", "raw"],
    "C3 full (raw)": ["--yaw", "raw"],
    "C4 full (scaled)": ["--yaw", "scaled"],
    "C5 full (curv)": ["--yaw", "curv"],
    "C6 full (curv+uncert)": ["--yaw", "curv", "--uncert"],
    "C7a curv, point-κ λc=0.5": ["--yaw", "curv", "--cnn", W("mtcnn.pt")],
    "C7b curv, point-κ λc=0": ["--yaw", "curv", "--cnn", W("mtcnn_lc0.pt")],
    "C4-GT scaled, true signs": ["--yaw", "scaled", "--gt_signs"],
}
CONDITIONS = {"battery_sag": ["--battery_sag"], "lighting_shift": ["--lighting_shift"],
              "latency_100": ["--latency_ms", "100"], "latency_200": ["--latency_ms", "200"], "latency_400": ["--latency_ms", "400"]}
EXTRA_ON = ["C4 full (scaled)", "C5 full (curv)"]
OSM = ["osm:thamarassery_ghat", "osm:b500_black_forest"]


def slug(*parts):
    return "_".join(str(p).replace(" ", "").replace("(", "").replace(")", "").replace("+", "p").replace(",", "")
                    .replace("=", "").replace("κ", "k").replace("λ", "l").replace(":", "-") for p in parts)


def jobs():
    out = []
    for cfg, args in CONFIGS.items():
        for tr in TRACKS:
            for sd in SEEDS:
                out.append((cfg, "base", tr, sd, args))
    for cfg in EXTRA_ON:
        for cond, extra in CONDITIONS.items():
            for tr in TRACKS:
                for sd in SEEDS:
                    out.append((cfg, cond, tr, sd, CONFIGS[cfg] + extra))
    for cfg in EXTRA_ON:
        for road in OSM:
            for sd in SEEDS:
                out.append((cfg, "osm_road", road, sd, CONFIGS[cfg]))
    return out


def run_one(job, max_time):
    cfg, cond, track, seed, args = job
    tag = slug(cfg.split()[0], cond, track, f"s{seed}")
    summ, log = os.path.join(RUNS, tag + ".json"), os.path.join(RUNS, tag + ".csv.gz")
    if not os.path.exists(summ):
        tflag = ["--road", track] if str(track).startswith("osm:") else ["--track_seed", str(track)]
        cmd = [sys.executable, os.path.join(ROOT, "run.py"), *tflag, "--headless", "--laps", "1", "--seed", str(seed),
               "--max_time", str(max_time), "--csv", log, "--summary", summ, *args]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print("FAILED", tag, r.stderr[-500:], flush=True)
            return None
    s = json.load(open(summ))
    flat = {k: v for k, v in s.items() if not isinstance(v, (list, dict)) and k not in ("track", "yaw")}
    flat["red_stop_dist_mean_m"] = (sum(s["red_stop_dist_m"]) / len(s["red_stop_dist_m"])) if s.get("red_stop_dist_m") else None
    return dict(config=cfg, condition=cond, track=str(track), seed=seed, log=os.path.relpath(log, ROOT), **flat)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max_time", type=float, default=180.0)
    a = ap.parse_args()
    os.makedirs(RUNS, exist_ok=True)
    J = jobs()
    print(f"{len(J)} runs, {a.workers} in parallel", flush=True)
    t0, rows, done = time.time(), [], 0
    with ThreadPoolExecutor(a.workers) as ex:
        for r in ex.map(lambda j: run_one(j, a.max_time), J):
            done += 1
            if r:
                rows.append(r)
            if done % 10 == 0:
                print(f"  {done}/{len(J)}  {time.time() - t0:.0f} s", flush=True)
                pd.DataFrame(rows).to_csv(os.path.join(ROOT, "results", "metrics.csv"), index=False)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ROOT, "results", "metrics.csv"), index=False)
    print(df[df.condition == "base"].groupby("config")[["completed", "mean_abs_ect_cm", "slow_curve_mean_abs_ect_cm",
                                                         "sign_compliance_pct", "ran_red"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
