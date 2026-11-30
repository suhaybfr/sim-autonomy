"""Phase 7 report: figures in results/figures/ and ONE self-contained results/report.html (images embedded).

    python report.py
Reads results/metrics.csv + per-run logs (experiments.py), results/phase3 (YOLO) and results/phase4 (CNN).
"""
import base64
import io
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")
INK, INK2 = "#191919", "#666666"
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647", "#888888"]
ACT = {"cnn_nominal": "#257de0", "sign": "#f47230", "curvature": "#00b894", "vmax": "#bbbbbb", "watchdog": "#191919"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2, "legend.frameon": False})
FIGS = []   # (title, path, caption)


def save(fig, name, title, caption=""):
    path = os.path.join(FIG, name)
    fig.savefig(path, bbox_inches="tight", dpi=110)
    plt.close(fig)
    FIGS.append((title, path, caption))


def short(cfg):
    return cfg.split(" ", 1)[0]


def bars(df, metrics, name, title, caption=""):
    cfgs = list(dict.fromkeys(df.config))
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 3.8), squeeze=False)
    for ax, (col, lab) in zip(axes[0], metrics):
        g = df.groupby("config", sort=False)[col]
        m, s = g.mean().reindex(cfgs), g.std().reindex(cfgs)
        x = np.arange(len(cfgs))
        ax.bar(x, m, yerr=s, color=[PAL[i % len(PAL)] for i in range(len(cfgs))], width=0.7, capsize=3,
               error_kw=dict(ecolor=INK2, lw=0.8))
        ax.set_xticks(x, [short(c) for c in cfgs], rotation=0)
        ax.set_title(lab, loc="left", color=INK, fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", color=INK)
    save(fig, name, title, caption)


def table(df, cols, index="config"):
    g = df.groupby(index, sort=False)[cols]
    m, s = g.mean(), g.std()
    out = m.copy().astype(object)
    for c in cols:
        out[c] = [f"{a:.2f} ± {b:.2f}" if not np.isnan(b) else f"{a:.2f}" for a, b in zip(m[c], s[c].fillna(np.nan))]
    out.insert(0, "runs", g.size())
    return out


def load_log(row):
    return pd.read_csv(os.path.join(ROOT, row.log))


def speed_profile(df):
    r = df[(df.config == "C4 full (scaled)") & (df.condition == "base") & (df.completed)].iloc[0]
    d = load_log(r)
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1, 1], hspace=0.12))
    ax = axes[0]
    t, act = d.t.to_numpy(), d.active.to_numpy()
    i0 = 0
    for i in range(1, len(act) + 1):
        if i == len(act) or act[i] != act[i0]:
            ax.axvspan(t[i0], t[min(i, len(t) - 1)], color=ACT.get(act[i0], "#bbbbbb"), alpha=0.15, lw=0)
            i0 = i
    ax.plot(d.t, d.v_cmd, color=INK2, lw=1, label="target v_cmd = min(...)")
    ax.plot(d.t, d.v_ref, color=INK, lw=1.5, label="v_ref (slew/jerk limited)")
    ax.plot(d.t, d.v_act, color="#6a4ce2", lw=1, label="actual")
    ax.plot(d.t, d.true_limit, color=INK2, lw=0.8, ls=":", label="posted limit (truth)")
    ax.set_ylim(0, 1.08), ax.set_ylabel("m/s"), ax.legend(ncol=4, fontsize=8, loc="upper right")
    ax.set_title(f"Speed profile over one lap: {r.config}, track {r.track}, seed {r.seed}. Shading: blue CNN nominal, "
                 "orange sign/red/stop, green curvature", loc="left", color=INK)
    axes[1].plot(d.t, d.kappa_hat, color="#00b894", lw=1.2, label="κ̂ (CNN, window)")
    axes[1].fill_between(d.t, d.kappa_hat - d.sigma_kappa, d.kappa_hat + d.sigma_kappa, color="#00b894", alpha=0.2, lw=0, label="±σ_κ")
    axes[1].plot(d.t, d.kappa_true_win, color=INK, lw=1, label="true κ (window 0.3-1.3 m)")
    axes[1].plot(d.t, d.kappa_true, color=INK2, lw=0.8, ls=":", label="true κ (0.3 m ahead)")
    axes[1].set_ylabel("curvature (1/m)"), axes[1].legend(ncol=4, fontsize=8)
    axes[2].plot(d.t, d.omega_cmd, color=INK, lw=1.2, label="ω_cmd")
    axes[2].plot(d.t, d.omega_act, color="#6a4ce2", lw=0.9, label="actual ω")
    axes[2].plot(d.t, d.omega_hat, color="#257de0", lw=0.8, ls="--", label="ω̂ (CNN, at nominal speed)")
    axes[2].set_ylabel("yaw rate (rad/s)"), axes[2].set_xlabel("sim time (s)"), axes[2].legend(ncol=3, fontsize=8)
    save(fig, "speed_profile_lap.png", "Speed profile, curvature and yaw rate over one lap")
    # predicted vs actual yaw rate (all C4 base runs)
    rows = df[(df.config == "C4 full (scaled)") & (df.condition == "base")]
    dd = pd.concat([load_log(r) for r in rows.itertuples()])
    dd = dd[dd.v_act > 0.05]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(dd.omega_cmd, dd.omega_act, s=2, alpha=0.2, color="#257de0")
    axes[1].scatter(dd.omega_hat * dd.v_ref / dd.v_nom_hat.clip(lower=0.05), dd.omega_act, s=2, alpha=0.2, color="#f47230")
    for ax, xl in zip(axes, ("commanded ω (rad/s)", "ω̂ scaled to v_ref (rad/s)")):
        ax.plot([-2, 2], [-2, 2], color=INK2, ls=":", lw=0.8)
        ax.set_xlim(-2, 2), ax.set_ylim(-2, 2), ax.set_xlabel(xl), ax.set_ylabel("actual ω (rad/s)")
    rmse = np.sqrt(np.mean((dd.omega_cmd - dd.omega_act) ** 2))
    axes[0].set_title(f"commanded vs actual yaw rate (RMSE {rmse:.3f} rad/s)", loc="left", color=INK)
    axes[1].set_title("CNN-predicted (scaled) vs actual yaw rate", loc="left", color=INK)
    save(fig, "yaw_pred_vs_actual.png", "Predicted vs actual yaw rate (config C4, all base runs, moving)")


def slowdown_highlight(df):
    sel = df[(df.condition == "base") & df.config.isin(["C3 full (raw)", "C4 full (scaled)", "C5 full (curv)"])]
    bars(sel, [("slow_curve_mean_abs_ect_cm", "mean |e_ct| in sign slowdowns on curves (cm)"),
               ("slow_curve_max_abs_ect_cm", "max |e_ct| in those slowdowns (cm)"), ("mean_abs_ect_cm", "whole-lap mean |e_ct| (cm)")],
         "highlight_yaw_slowdown.png", "HIGHLIGHT: yaw raw vs scaled vs curv during sign-induced slowdowns on curves",
         "Samples where the active constraint is a sign, v_sign < v̂_nom - 0.05 m/s, |κ_true| > 0.5 1/m and the robot is moving.")
    return table(sel, ["slow_curve_mean_abs_ect_cm", "slow_curve_max_abs_ect_cm", "slow_curve_s", "mean_abs_ect_cm"])


def latency(df):
    out = []
    for cfg in ("C4 full (scaled)", "C5 full (curv)"):
        b = df[(df.config == cfg) & (df.condition == "base")].assign(latency_ms=0)
        l = df[(df.config == cfg) & df.condition.str.startswith("latency")].copy()
        l["latency_ms"] = l.condition.str.split("_").str[1].astype(int)
        out.append(pd.concat([b, l]))
    d = pd.concat(out)
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.8))
    for ax, (col, lab) in zip(axes, (("completed", "lap completion rate"), ("mean_abs_ect_cm", "mean |e_ct| (cm)"),
                                     ("sign_compliance_pct", "sign compliance (%)"), ("watchdog_steps", "watchdog steps"))):
        for i, cfg in enumerate(("C4 full (scaled)", "C5 full (curv)")):
            g = d[d.config == cfg].groupby("latency_ms")[col]
            ax.errorbar(g.mean().index, g.mean(), yerr=g.std(), color=PAL[i], marker="o", capsize=3, label=short(cfg) + " " + cfg.split(" ", 1)[1])
        ax.set_xlabel("one-way perception latency (ms)"), ax.set_title(lab, loc="left", color=INK)
    axes[0].legend(fontsize=8)
    save(fig, "latency_sweep.png", "Latency sweep (Pi <-> laptop split emulation; watchdog 300 ms)",
         "Perception messages are delayed by the given latency; the watchdog zeroes the PWM when the newest message is > 300 ms old.")
    return d.groupby(["config", "latency_ms"])[["completed", "mean_abs_ect_cm", "sign_compliance_pct", "watchdog_steps"]].mean().round(2)


def overshoot(df):
    """Classify every over-limit sample (v > 1.05 x posted) by cause."""
    res = []
    for r in df[(df.condition == "base") & df.config.isin(["C4 full (scaled)", "C4-GT scaled, true signs", "C5 full (curv)", "C3 full (raw)"])].itertuples():
        d = load_log(r)
        over = d[d.v_act > d.true_limit * 1.05 + 1e-9]
        for x in over.itertuples():
            pend = [int(v) for v in re.findall(r"\((\d+),", str(x.pending))]
            if x.latched_limit > x.true_limit_units + 1e-6:
                cause = "limit pending: sign seen, not yet 'reached' (range/dead-reckoning late)" if int(x.true_limit_units) in pend \
                    else "sign missed or misread (perception)"
            else:
                cause = "braking: latched limit correct, still slowing down"
            res.append(dict(config=r.config, cause=cause))
    c = pd.DataFrame(res)
    if c.empty:
        return pd.DataFrame()
    tab = (c.groupby(["config", "cause"]).size() * C.DT).unstack(fill_value=0.0)
    runs = df[df.condition == "base"].groupby("config").size()
    return (tab.div(runs.reindex(tab.index), axis=0)).round(2)   # seconds over the limit per lap, by cause


def peak_kappa_check(df):
    """Analysis only (no re-simulation): at every sample with a_lat > a_y,max, would a curvature bound using the TRUE PEAK |kappa|
    over the visible 0.3-1.3 m (the proposed 'peak curvature ahead' output) have demanded a lower speed than the robot had?"""
    from sim.roads import make_road
    tracks, rows = {}, []
    for r in df[df.condition.isin(["base", "osm_road"]) & (df.pct_alat_over > 0)].itertuples():
        key = str(r.track)
        if key not in tracks:
            tracks[key] = make_road(key if key.startswith("osm:") else int(key))[0]
        tr = tracks[key]
        d = pd.read_csv(os.path.join(ROOT, r.log))
        over = d[d.a_lat.abs() > C.AY_MAX]
        for x in over.itertuples():
            k_peak = max(abs(float(tr.lane_curvature(x.s + o))) for o in np.linspace(0.3, 1.3, 21))
            v_peak = np.sqrt(C.AY_MAX / (k_peak + C.EPS_KAPPA))
            rows.append(dict(config=r.config, v_act=x.v_act, kappa_hat=abs(x.kappa_hat), kappa_peak_true=k_peak,
                             v_curv_used=x.v_curv, v_curv_peak=v_peak, would_slow=x.v_act > v_peak))
    out = pd.DataFrame(rows)
    if len(out):
        out["v_curv_used"] = out.v_curv_used.replace(np.inf, np.nan)
    return out


def tight_bends(df):
    t = table(df[df.condition == "base"], ["tight_bend_max_alat", "tight_bend_pct_alat_over", "max_abs_alat", "pct_alat_over"])
    worst = df[df.condition == "base"].tight_bend_max_alat.max()
    any_over = (df[df.condition == "base"].pct_alat_over > 0).any()
    verdict = (f"No lateral-acceleration violations: the highest a_lat on the tightest bends (|κ| ≥ max(p90, 0.5)) was {worst:.2f} m/s² "
               f"against a_y,max = {C.AY_MAX} m/s²." if not any_over else
               f"VIOLATIONS found (worst tight-bend a_lat {worst:.2f} m/s² > {C.AY_MAX}). Proposed fix: add a 'peak curvature ahead' "
               f"output (max |κ| over 0.3-2 m) to the CNN and use it in v_curv, so averaging cannot hide a bend peak.")
    return t, verdict


def failures(df):
    bad = df[~df.completed.astype(bool)]
    rows = []
    for r in bad.itertuples():
        d = load_log(r)
        e = d.iloc[-1]
        why = "LOST (left the road)" if e.lost else (f"stopped: {e.reg_text}" if e.v_act < 0.02 else "timeout while moving")
        rows.append(dict(config=r.config, condition=r.condition, track=r.track, seed=r.seed, reason=why, laps=round(e.laps, 2)))
    return pd.DataFrame(rows)


def html(sections):
    css = ("body{font-family:system-ui,sans-serif;max-width:1250px;margin:auto;padding:24px;color:#191919}"
           "table{border-collapse:collapse;font-size:12px;margin:8px 0}td,th{border:1px solid #ddd;padding:3px 6px;text-align:right}"
           "th{background:#f3f3f3}h2{margin-top:36px;border-bottom:1px solid #ddd}img{max-width:100%}.cap{color:#666;font-size:12px}")
    body = []
    for kind, a, b in sections:
        if kind == "h":
            body.append(f"<h2>{a}</h2>")
        elif kind == "p":
            body.append(f"<p>{a}</p>")
        elif kind == "t":
            body.append(f"<h4>{a}</h4>" + b.to_html(na_rep="–", float_format=lambda v: f"{v:.3f}"))
        elif kind == "f":
            title, path, cap = a
            data = base64.b64encode(open(path, "rb").read()).decode()
            body.append(f"<h4>{title}</h4><img src='data:image/png;base64,{data}'/><div class='cap'>{cap}</div>")
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>sim-autonomy results</title><style>{css}</style></head><body>{''.join(body)}</body></html>"


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default=os.path.join(RES, "metrics.csv"))
    ap.add_argument("--html", default=os.path.join(RES, "report.html"))
    a = ap.parse_args()
    os.makedirs(FIG, exist_ok=True)
    df = pd.read_csv(a.metrics)
    df["completed"] = df.completed.astype(bool)
    base = df[df.condition == "base"]
    S = [("h", "sim-autonomy: closed-loop results", None),
         ("p", f"{len(df)} runs. Held-out random tracks 2000–2004 × seeds 1–3, one lap each, two-lane LEFT-hand road (the robot drives "
               "the left lane). Perception = YOLO (sim+real fine-tune, yolo_signs_mix.pt) + multi-task CNN (mtcnn_kwin.pt: κ averaged over "
               "0.3–1.3 m, λc = 0) unless stated; actuation through gpiozero mock pins → L298N/gearmotor model. All values come from the "
               "simulator, real model inference or controller code.", None),
         ("t", "Per-configuration summary (base condition, mean ± std over tracks × seeds)",
          table(base, ["completed", "mean_abs_ect_cm", "max_abs_ect_cm", "lane_departures", "sign_compliance_pct", "over_limit_s",
                       "ran_red", "missed_red", "red_overrun", "dilemma_crossings", "red_stops", "speed_rmse_cmd_vs_act", "loop_hz"])),
          ("p", "ran_red = drove through a red light (missed lights included); red_overrun = braked for the red but came to rest up to "
                "0.6 m past the stop line (before the light); dilemma = saw the red and decided it could not stop. Sign compliance % is the "
                "share of time at or under the posted limit + 5 %; long stops inflate it, so over_limit_s (seconds over the limit per lap) is "
                "the fairer number.", None)]
    sc = base[base.config == "C4 full (scaled)"]
    S += [("h", "Default mode (C4: scaled yaw) on the two-lane left-hand road", None),
          ("p", f"{len(sc)} runs: slowdown-on-curve |e_ct| mean {sc.slow_curve_mean_abs_ect_cm.mean():.2f} cm (max {sc.slow_curve_max_abs_ect_cm.max():.2f} cm); "
                f"lane departures {int(sc.lane_departures.sum())}; red-light violations (drove through) {int(sc.ran_red.sum())} "
                f"(of which missed lights {int(sc.missed_red.sum())}); stopped past the line {int(sc.red_overrun.sum())}; "
                f"dilemma crossings {int(sc.dilemma_crossings.sum())}; seconds over the limit per lap {sc.over_limit_s.mean():.2f}; "
                f"red-light stops {int(sc.red_stops.sum())}; laps completed {int(sc.completed.sum())}/{len(sc)}.", None),
          ("t", "Red-light outcomes per track (sum over seeds, C4 scaled vs C4-GT true signs)",
           df[(df.condition == "base") & df.config.isin(["C4 full (scaled)", "C4-GT scaled, true signs"])]
           .groupby(["track", "config"])[["red_crossings", "red_stops", "ran_red", "missed_red", "red_overrun", "dilemma_crossings", "completed"]].sum())]
    t3 = df[df.track.astype(str) == "2003"]
    S += [("p", f"<b>Track 2003 red light</b> (missed by the previous YOLO model): over {len(t3)} runs on track 2003 (all configs and conditions), "
                f"red crossings {int(t3.red_crossings.sum())}, missed lights {int(t3.missed_red.sum())}, drove through {int(t3.ran_red.sum())}, "
                f"stops {int(t3.red_stops.sum())}.", None)]
    c2 = base[base.config == "C2 +curvature (raw)"]
    if len(c2):
        share = pd.concat([pd.read_csv(os.path.join(ROOT, l), usecols=["active"]) for l in c2.log]).active.eq("curvature").mean()
        S += [("p", f"<b>Curvature bound:</b> active {100 * share:.2f} % of the time in C2. The CNN's window curvature stays ≤ ~1.2 1/m on these "
                    f"tracks, so v_curv = sqrt({C.AY_MAX}/(|κ̂|+{C.EPS_KAPPA})) ≥ ~0.8 m/s, above v̂_nom almost everywhere: C1 vs C2 (and C5 vs C6) "
                    f"therefore barely differ. See the tight-bend lateral-acceleration check below.", None)]
    bars(base, [("mean_abs_ect_cm", "mean |e_ct| (cm)"), ("max_abs_ect_cm", "max |e_ct| (cm)"), ("completed", "lap completion"),
                ("sign_compliance_pct", "sign compliance (%)")], "configs_tracking.png", "Per-configuration tracking and compliance")
    bars(base, [("max_abs_alat", "max |a_lat| (m/s²)"), ("pct_alat_over", "% time a_lat > a_y,max"),
                ("speed_rmse_cmd_vs_act", "cmd-vs-actual speed RMSE (m/s)"), ("loop_hz", "loop rate (Hz)")],
         "configs_dynamics.png", "Per-configuration dynamics, speed tracking and loop rate")
    hl = slowdown_highlight(df)
    S += [("f", FIGS[0], None), ("f", FIGS[1], None), ("h", "Highlight: yaw modes during sign-induced slowdowns on curves", None),
          ("f", FIGS[2], None), ("t", "Slowdown-on-curve cross-track error (cm) and time in such slowdowns (s)", hl)]
    tb, verdict = tight_bends(df)
    S += [("h", "Lateral acceleration on the tightest bends (κ averaged over the visible window)", None), ("p", verdict, None),
          ("t", "Tight-bend lateral acceleration (|κ_true| ≥ max(p90, 0.5))", tb)]
    pk = peak_kappa_check(df)
    if len(pk):
        S += [("p", f"<b>Cause and proposed fix (analysis of the saved logs, no re-simulation):</b> {len(pk)} samples exceeded "
                    f"a_y,max in {int((df.condition.isin(['base', 'osm_road']) & (df.pct_alat_over > 0)).sum())} runs. At those samples the CNN's window "
                    f"curvature averaged {pk.kappa_hat.mean():.2f} 1/m while the true PEAK curvature over the same 0.3–1.3 m window averaged "
                    f"{pk.kappa_peak_true.mean():.2f} 1/m, so where the curvature bound was on, it allowed "
                    f"{pk.v_curv_used.mean():.2f} m/s vs {pk.v_curv_peak.mean():.2f} m/s with the peak (C1 has no bound). "
                    f"A peak-based bound would have demanded a lower speed at {100 * pk.would_slow.mean():.0f} % of these samples. "
                    f"Proposed fix: add a 'peak |κ| ahead' head to the CNN (label = max |κ| over 0.3–1.3 m, computed from the track like the window "
                    f"label) and use it in v_curv, keeping the window κ̂ for steering/speed planning.", None),
              ("t", "Violation samples per config (means)", pk.groupby("config")[["v_act", "kappa_hat", "kappa_peak_true", "v_curv_used",
                                                                                   "v_curv_peak", "would_slow"]].agg(["mean"]).round(3))]
    speed_profile(df)
    S += [("h", "One lap in detail", None), ("f", FIGS[3], None), ("f", FIGS[4], None)]
    lt = latency(df)
    S += [("h", "Latency sweep", None), ("f", FIGS[5], None), ("t", "Latency sweep (means)", lt)]
    cond = df[df.config.isin(["C4 full (scaled)", "C5 full (curv)"]) & df.condition.isin(["base", "battery_sag", "lighting_shift"])]
    S += [("h", "Battery sag and lighting shift", None),
          ("t", "Conditions (means)", cond.groupby(["config", "condition"])[["completed", "mean_abs_ect_cm", "sign_compliance_pct",
                                                                             "speed_rmse_cmd_vs_act", "ran_red"]].mean().round(3))]
    osm = df[df.condition == "osm_road"]
    if len(osm):
        S += [("h", "Real OpenStreetMap roads (held-out; road data © OpenStreetMap contributors)", None),
              ("t", "OSM roads (means over 3 seeds)", osm.groupby(["config", "track"])[["completed", "mean_abs_ect_cm", "max_abs_ect_cm",
                                                                                       "lane_departures", "sign_compliance_pct", "over_limit_s",
                                                                                       "ran_red", "red_stops", "max_abs_alat"]].mean().round(3))]
    ov = overshoot(df)
    S += [("h", "Speed-limit overshoot investigation", None),
          ("p", "Every sample with actual speed > 1.05 × the posted limit is classified by cause; numbers are seconds over the limit "
                "per lap. C4-GT uses true sign labels, so whatever remains there is control/estimation, not perception.", None),
          ("t", "Seconds over the limit per lap, by cause", ov)]
    yolo_p = os.path.join(RES, "phase3", "yolo_mixed_overall.csv")
    if os.path.exists(yolo_p):
        S += [("h", "Perception: YOLO transfer (held-out sim test frames + real dataset test split)", None),
              ("t", "YOLO", pd.read_csv(yolo_p).set_index("model").round(3))]
    cnn_p = os.path.join(RES, "phase4", "metrics.json")
    if os.path.exists(cnn_p):
        m = json.load(open(cnn_p))
        rows = [dict(model=k, split=s, **{c: v[c] for c in ("rmse_omega", "rmse_v_nom", "mae_kappa", "within_1sigma_pct", "z_std")})
                for k, r in m.items() for s, v in r.items() if isinstance(v, dict) and "rmse_omega" in v]
        S += [("h", "Perception: multi-task CNN test metrics (random test tracks vs real OSM roads)", None),
              ("t", "CNN", pd.DataFrame(rows).set_index(["model", "split"]).round(3))]
    ds = os.path.join(RES, "demo_safety", "summary.csv")
    if os.path.exists(ds):
        d = pd.read_csv(ds)
        S += [("h", "Demo-safety list (default mode, track seeds 1-30 + OSM roads, 1 lap)", None),
              ("p", f"SAFE ({int(d.safe.sum())}/{len(d)}): " + ", ".join(d[d.safe].track.astype(str)), None),
              ("t", "Demo safety", d.set_index("track"))]
    fl = failures(df)
    S += [("h", "Runs that did not complete", None), ("t", f"{len(fl)} of {len(df)} runs", fl if len(fl) else pd.DataFrame({"none": []}))]
    out = a.html
    open(out, "w").write(html(S))
    print("report:", out, f"({os.path.getsize(out) / 1e6:.1f} MB), figures in", FIG)


if __name__ == "__main__":
    main()
