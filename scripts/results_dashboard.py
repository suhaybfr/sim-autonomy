"""Interactive results dashboard: one self-contained HTML page (works offline) built ONLY from the saved results.

    python scripts/results_dashboard.py            -> results/dashboard.html

Sources: results/metrics.csv (+ per-run logs results/runs/*.csv.gz for the lap traces), results/demo_safety/summary.csv,
results/phase3/yolo_mixed_overall.csv + yolo_mixed_recall_by_dist.csv, results/phase4/metrics.json.
"""
import datetime
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
sys.path.insert(0, ROOT)
RES = os.path.join(ROOT, "results")
SHORT = {"C1 CNN only (raw)": "C1 CNN only", "C2 +curvature (raw)": "C2 + curvature bound", "C3 full (raw)": "C3 full · raw yaw",
         "C4 full (scaled)": "C4 full · scaled yaw (default)", "C4-GT scaled, true signs": "C4-GT · perfect sign labels",
         "C5 full (curv)": "C5 full · curv yaw", "C6 full (curv+uncert)": "C6 curv + uncertainty",
         "C7a curv, point-κ λc=0.5": "C7a curv · point-κ, λc 0.5", "C7b curv, point-κ λc=0": "C7b curv · point-κ, λc 0"}
ORDER = list(SHORT)


def num(v, d=3):
    if v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v))):
        return None
    return round(float(v), d)


def demo_entry(track):
    """One demo-safety track: two honest tiers (safety vs strict speed compliance), what went wrong and WHEN, and the command."""
    from sim.metrics import red_light_events
    from sim.roads import make_road
    tag = track.replace(":", "_")
    s = json.load(open(os.path.join(RES, "demo_safety", tag + ".json")))
    d = pd.read_csv(os.path.join(RES, "demo_safety", tag + ".csv.gz"))
    safety_ok = bool(s["completed"] and s["lane_departures"] == 0 and s["ran_red"] == 0)
    strict_ok = s["sign_compliance_pct"] >= 95
    problems = []
    off = d.e_ct.abs() > d.width / 2
    if off.any():
        problems.append(f"drifts {100 * d.e_ct.abs().max():.0f} cm out of its lane at t ≈ {d.t[off].min():.0f} s (CNN mis-steers)")
    if s["ran_red"]:
        tr, w = make_road(track if track.startswith("osm:") else int(track))
        for e in red_light_events(d, tr, w):
            if e["crossed_on"] == "red" and not e["dilemma"] and not e["overrun"]:
                problems.append(f"drives through a red light at t ≈ {e['crossed_t']:.0f} s (YOLO {'missed it' if e['missed'] else 'released early'})")
    if not s["completed"]:
        problems.append("did not finish the lap")
    over = (d.v_act > d.true_limit * 1.05 + 1e-9)
    note = ""
    if over.any():
        g = (over != over.shift()).cumsum()
        runs = d[over].groupby(g[over]).agg(a=("t", "min"), b=("t", "max"), lat=("latched_limit", "max"), true=("true_limit_units", "min"))
        top = runs.assign(dur=runs.b - runs.a).sort_values("dur").iloc[-1]
        cause = "a speed sign was missed by YOLO" if top.lat > top.true + 1e-6 else "slowed down late for a lower limit"
        note = f"{s['over_limit_s']:.1f} s over the limit; longest t ≈ {top.a:.0f}–{top.b:.0f} s ({cause})"
    cmd = f"python run.py --road {track} --web" if track.startswith("osm:") else f"python run.py --track_seed {track} --web"
    return dict(track=track, tier="safe" if safety_ok and strict_ok else "speed" if safety_ok else "unsafe",
                problems=problems, speed_note=note, lap=num(s["sim_time_s"], 1), ect=num(s["mean_abs_ect_cm"], 2),
                max_ect=num(s["max_abs_ect_cm"], 1), comp=num(s["sign_compliance_pct"], 1), cmd=cmd)


def main():
    m = pd.read_csv(os.path.join(RES, "metrics.csv"))
    m["completed"] = m.completed.astype(bool)
    m["track"] = m.track.astype(str)
    base = m[m.condition == "base"]
    D = {"generated": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), "n_runs": int(len(m))}

    # ---- configurations (base: 5 held-out tracks x 3 seeds)
    cfg = []
    for c in ORDER:
        x = base[base.config == c]
        if not len(x):
            continue
        cfg.append(dict(key=c, name=SHORT[c], n=int(len(x)), completed_pct=num(100 * x.completed.mean(), 1),
                        mean_ect=num(x.mean_abs_ect_cm.mean(), 2), max_ect=num(x.max_abs_ect_cm.max(), 2),
                        slow_curve=num(x.slow_curve_mean_abs_ect_cm.mean(), 2), slow_curve_max=num(x.slow_curve_max_abs_ect_cm.max(), 2),
                        departures=int(x.lane_departures.sum()), ran_red=int(x.ran_red.sum()), missed_red=int(x.missed_red.sum()),
                        overrun=int(x.red_overrun.sum()), dilemma=int(x.dilemma_crossings.sum()), red_crossings=int(x.red_crossings.sum()),
                        red_stops=int(x.red_stops.sum()), over_limit=num(x.over_limit_s.mean(), 2),
                        compliance=num(x.sign_compliance_pct.mean(), 1), max_alat=num(x.max_abs_alat.max(), 3)))
    D["configs"] = cfg

    # ---- yaw modes in sign slowdowns on curves, per track
    yaw = {"raw": "C3 full (raw)", "scaled": "C4 full (scaled)", "curv": "C5 full (curv)"}
    D["yaw_tracks"] = sorted(base.track.unique().tolist())
    D["yaw"] = {k: [num(base[(base.config == c) & (base.track == t)].slow_curve_mean_abs_ect_cm.mean(), 2) for t in D["yaw_tracks"]]
                for k, c in yaw.items()}
    D["yaw_max"] = {k: [num(base[(base.config == c) & (base.track == t)].slow_curve_max_abs_ect_cm.max(), 2) for t in D["yaw_tracks"]]
                    for k, c in yaw.items()}

    # ---- lap traces (lane error + speed) for raw/scaled/curv on every base track/seed, 5 Hz
    traces = {}
    for k, c in yaw.items():
        for r in base[base.config == c].itertuples():
            d = pd.read_csv(os.path.join(ROOT, r.log), usecols=["t", "e_ct", "v_act", "true_limit"]).iloc[::4]
            traces[f"{k}|{r.track}|{r.seed}"] = dict(t=d.t.round(2).tolist(), e=(100 * d.e_ct).round(2).tolist(),
                                                     v=d.v_act.round(3).tolist(), lim=d.true_limit.clip(upper=1.2).round(3).tolist(),
                                                     completed=bool(r.completed), lost=bool(r.lost))
    D["traces"] = traces
    D["seeds"] = sorted(base.seed.unique().tolist())

    # ---- robustness: C4 vs C5 across conditions
    conds = ["base", "battery_sag", "lighting_shift", "latency_100", "latency_200", "latency_400"]
    rob = {}
    for c in ("C4 full (scaled)", "C5 full (curv)"):
        rows = []
        for cond in conds:
            x = m[(m.config == c) & (m.condition == cond)]
            rows.append(dict(completed_pct=num(100 * x.completed.mean(), 1), mean_ect=num(x.mean_abs_ect_cm.mean(), 2),
                             departures=int(x.lane_departures.sum()), ran_red=int(x.ran_red.sum()), over_limit=num(x.over_limit_s.mean(), 2),
                             watchdog=int(x.watchdog_steps.sum())))
        rob[SHORT[c]] = rows
    D["rob_conds"], D["rob"] = conds, rob

    # ---- OSM roads
    osm = []
    for (c, t), x in m[m.condition == "osm_road"].groupby(["config", "track"]):
        osm.append(dict(config=SHORT[c], road={"osm:b500_black_forest": "B 500, Black Forest (DE)",
                                                "osm:thamarassery_ghat": "Thamarassery ghat (IN)"}.get(t, t),
                        completed=f"{int(x.completed.sum())}/{len(x)}", mean_ect=num(x.mean_abs_ect_cm.mean(), 2),
                        max_ect=num(x.max_abs_ect_cm.max(), 1), departures=int(x.lane_departures.sum()),
                        over_limit=num(x.over_limit_s.mean(), 2), ran_red=int(x.ran_red.sum())))
    D["osm"] = osm

    # ---- perception models
    y = pd.read_csv(os.path.join(RES, "phase3", "yolo_mixed_overall.csv"))
    D["yolo"] = [dict(model=r.model, sim_map50=num(r.sim_mAP50), sim_map=num(r.sim_mAP50_95), sim_r=num(r.sim_recall_at_0_5),
                      sim_p=num(r.sim_precision_at_0_5), real_map50=num(r.real_mAP50)) for r in y.itertuples()]
    rd = pd.read_csv(os.path.join(RES, "phase3", "yolo_mixed_recall_by_dist.csv"), header=[0, 1], index_col=0)
    rd = rd[~rd.index.isna() & (rd.index != "distance")]
    rd = rd[[str(i) != ">=6 m" for i in rd.index]]          # no boxes in that bin
    D["yolo_dist_bins"] = [str(i) for i in rd.index]
    D["yolo_dist"] = {mdl: [num(v) for v in rd[(mdl, "recall")].astype(float)] for mdl in y.model}
    cm = json.load(open(os.path.join(RES, "phase4", "metrics.json")))
    names = {"lc0.5_point": "point κ, λc 0.5 (brief)", "lc0.0_point": "point κ, λc 0", "lc0.0_window": "window κ, λc 0 (used)"}
    D["cnn"] = []
    for k, nm in names.items():
        if k in cm:
            for split, lab in (("random_test_tracks", "random test tracks"), ("osm_real_roads", "real OSM roads")):
                s = cm[k][split]
                D["cnn"].append(dict(model=nm, split=lab, omega=num(s["rmse_omega"]), v=num(s["rmse_v_nom"]),
                                     kappa=num(s["mae_kappa"]), within1=num(s["within_1sigma_pct"], 1)))

    # ---- demo safety
    ds = pd.read_csv(os.path.join(RES, "demo_safety", "summary.csv"))
    D["demo"] = [demo_entry(str(r.track)) for r in ds.itertuples()]

    # ---- headline numbers
    c4 = base[base.config == "C4 full (scaled)"]
    yolo_cfgs = [c for c in ORDER if not c.startswith(("C1", "C2"))]
    kw = cm.get("lc0.0_window", {})
    D["kpi"] = dict(
        slow_curve=num(c4.slow_curve_mean_abs_ect_cm.mean(), 2), slow_curve_max=num(c4.slow_curve_max_abs_ect_cm.max(), 2),
        c4_departures=int(c4.lane_departures.sum()), c4_n=int(len(c4)),
        red_ran_yolo=int(base[base.config.isin(yolo_cfgs)].ran_red.sum()), red_n_yolo=int(base.config.isin(yolo_cfgs).sum()),
        red_ran_noyolo=int(base[base.config.str.startswith(("C1", "C2"))].ran_red.sum()),
        yolo_sim=num(y[y.model == "fine-tuned (sim+real)"].sim_mAP50.iloc[0]), yolo_real=num(y[y.model == "fine-tuned (sim+real)"].real_mAP50.iloc[0]),
        cnn_k_rand=num(kw.get("random_test_tracks", {}).get("mae_kappa")), cnn_k_osm=num(kw.get("osm_real_roads", {}).get("mae_kappa")),
        demo_safe=int(ds.safe.sum()), demo_n=int(len(ds)), demo_drove_safe=int(sum(e["tier"] != "unsafe" for e in D["demo"])),
        curv_active_pct=num(100 * pd.concat([pd.read_csv(os.path.join(ROOT, l), usecols=["active"]) for l in
                                             base[base.config == "C2 +curvature (raw)"].log]).active.eq("curvature").mean(), 2),
        alat_runs=int((m[m.condition.isin(["base", "osm_road"])].pct_alat_over > 0).sum()),
        alat_max=num(m[m.condition.isin(["base", "osm_road"])].max_abs_alat.max(), 2))

    html = open(os.path.join(ROOT, "web", "results_template.html")).read().replace("/*__DATA__*/null", json.dumps(D, allow_nan=False))
    out = os.path.join(RES, "dashboard.html")
    open(out, "w").write(html)
    print(f"results dashboard: {out} ({os.path.getsize(out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
