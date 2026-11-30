"""Demo-safety list: the default closed loop (scaled yaw, YOLO + CNN) on track seeds 1-30 and both OSM roads, 1 lap each.
SAFE = completed, not lost, 0 lane departures, 0 red-light violations (missed lights count), sign compliance >= 95 %.

    python scripts/demo_safety.py --workers 2      -> results/demo_safety/{summary.csv, list.md}
"""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "demo_safety")
TRACKS = [str(i) for i in range(1, 31)] + ["osm:b500_black_forest", "osm:thamarassery_ghat"]


def one(track):
    tag = track.replace(":", "_")
    summ = os.path.join(OUT, f"{tag}.json")
    if not os.path.exists(summ):
        flag = ["--road", track] if track.startswith("osm:") else ["--track_seed", track]
        subprocess.run([sys.executable, os.path.join(ROOT, "run.py"), *flag, "--headless", "--laps", "1", "--max_time", "180",
                        "--summary", summ, "--csv", os.path.join(OUT, f"{tag}.csv.gz")], capture_output=True)
    s = json.load(open(summ))
    issues = []
    if not s["completed"]:
        issues.append("LOST (left the road)" if s["lost"] else "did not finish the lap in 180 s")
    if s["lane_departures"]:
        issues.append(f"{s['lane_departures']} lane departure(s)")
    if s["ran_red"]:
        issues.append(f"{s['ran_red']} red-light violation(s)" + (f" ({s.get('missed_red', 0)} missed)" if s.get("missed_red") else ""))
    if s["sign_compliance_pct"] < 95:
        issues.append(f"sign compliance {s['sign_compliance_pct']:.1f}%")
    return dict(track=track, safe=not issues, issues="; ".join(issues), lap_s=round(s["sim_time_s"], 1),
                mean_ect_cm=round(s["mean_abs_ect_cm"], 2), max_ect_cm=round(s["max_abs_ect_cm"], 2),
                compliance=round(s["sign_compliance_pct"], 1), red_stops=s["red_stops"], ran_red=s["ran_red"],
                missed_red=s.get("missed_red", 0), dilemma=s["dilemma_crossings"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    with ThreadPoolExecutor(a.workers) as ex:
        df = pd.DataFrame(list(ex.map(one, TRACKS)))
    df.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    safe = df[df.safe].track.tolist()
    lines = ["# Demo-safety list (default: scaled yaw, YOLO sim+real, CNN κ-window)", "",
             f"**SAFE ({len(safe)}/{len(df)}):** " + ", ".join(safe), "", "| track | safe | lap (s) | mean/max e_ct (cm) | compliance % | red stops | issues |",
             "|---|---|---|---|---|---|---|"]
    lines += [f"| {r.track} | {'yes' if r.safe else 'NO'} | {r.lap_s} | {r.mean_ect_cm}/{r.max_ect_cm} | {r.compliance} | {r.red_stops} | {r.issues} |"
              for r in df.itertuples()]
    open(os.path.join(OUT, "list.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
