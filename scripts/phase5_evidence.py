"""Phase 5 evidence: yaw raw / scaled / curv on track 7 + held-out experiment tracks 2000-2004 (1 lap each), plus curv
with the point-kappa CNN; focus on cross-track error during SIGN-INDUCED SLOWDOWNS ON CURVES.

    python scripts/phase5_evidence.py            # runs (3 in parallel) + tables + figures -> results/phase5/
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "results", "phase5")
TRACKS = [7, 2000, 2001, 2002, 2003, 2004]
RECOMPUTE = "--recompute" in sys.argv
CONFIGS = {"raw": [], "scaled": [], "curv": [], "curv_pointk": ["--cnn", os.path.join(ROOT, "weights", "mtcnn_lc0.pt")]}


def one(job):
    cfg, track = job
    tag = f"{cfg}_t{track}"
    csv, summ = os.path.join(OUT, "runs", tag + ".csv"), os.path.join(OUT, "runs", tag + ".json")
    if os.path.exists(summ) and os.path.exists(csv) and RECOMPUTE:   # re-derive metrics from the saved log
        import pandas as pd
        from sim.metrics import summarise
        from sim.roads import make_road
        tr, world = make_road(track)
        s = summarise(pd.read_csv(csv), tr, world, 1.0)
        old = json.load(open(summ))
        old.update(s)
        json.dump(old, open(summ, "w"), indent=1, default=float)
    if not os.path.exists(summ):
        yaw = cfg.split("_")[0]
        cmd = [sys.executable, os.path.join(ROOT, "run.py"), "--track_seed", str(track), "--yaw", yaw, "--headless",
               "--laps", "1", "--csv", csv, "--summary", summ] + CONFIGS[cfg]
        subprocess.run(cmd, check=True, capture_output=True)
    return cfg, track, json.load(open(summ))


def main():
    os.makedirs(os.path.join(OUT, "runs"), exist_ok=True)
    jobs = [(c, t) for t in TRACKS for c in CONFIGS]
    with ThreadPoolExecutor(3) as ex:
        res = list(ex.map(one, jobs))
    import pandas as pd
    df = pd.DataFrame([dict(config=c, track=t, **{k: v for k, v in s.items() if not isinstance(v, list) and k not in ("track", "yaw")}) for c, t, s in res])
    df.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    cols = ["completed", "lost", "mean_abs_ect_cm", "max_abs_ect_cm", "lane_departures", "slow_curve_s",
            "slow_curve_mean_abs_ect_cm", "slow_curve_max_abs_ect_cm", "sign_compliance_pct", "ran_red", "dilemma_crossings",
            "red_stops", "max_abs_alat", "tight_bend_max_alat", "loop_hz"]
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.precision", 2):
        print(df.pivot_table(index="config", values=[c for c in cols if c not in ("completed", "lost")], aggfunc="mean").round(2).T.to_string())
        print("\ncompleted:", df.groupby("config").completed.sum().to_dict(), " lost:", df.groupby("config").lost.sum().to_dict())
        print("\nper track, slow-curve mean |e_ct| (cm):")
        print(df.pivot_table(index="track", columns="config", values="slow_curve_mean_abs_ect_cm").round(2).to_string())


if __name__ == "__main__":
    main()
