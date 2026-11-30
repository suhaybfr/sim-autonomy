"""Phase 1 evidence: the expert drives 3 laps on 3 random tracks through the real actuation path + motor model.

Outputs (results/phase1/):
  tracks.png       top-down: road (surface types), expert trajectory coloured by actual speed, signs/lights
  curvature.png    kappa(s) per track with object positions, and the lap-2 speed profile (separate panels)
  timeseries.png   seed-1 run: speeds + active constraint, cross-track error, wheel commands vs actual
  texture.png      the 0.5 cm/px rendered texture (full arena + 1:1 crops)
  motor.png        motor model: steady wheel speed vs duty, and commanded vs actual for both PWM maps
  summary.csv      per-run metrics
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

import config as C
from control.actuation import speed_to_pwm
from sim.expert import run_expert
from sim.motor import Motor
from sim.track import ROUGH, Track
from sim.world import World

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
ACTIVE_ORDER = ["nominal", "curvature", "sign", "stop_sign", "red_light"]
ACTIVE_COL = dict(zip(ACTIVE_ORDER, SERIES)) | {"vmax": "#bbbbbb"}
SPEED_CMAP = LinearSegmentedColormap.from_list("blue_ramp", ["#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"])
ROAD_COL = {0: "#cfcfcf", 1: "#e8d9c4"}  # smooth / rough (light tints so the trajectory reads on top)

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlecolor": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "legend.frameon": False, "figure.dpi": 110})


def draw_road(ax, tr):
    left, right = tr.edges()
    for a, b, typ in tr.segments:
        idx = np.arange(int(np.ceil(a / tr.ds)), int(np.ceil(b / tr.ds)) + 1) % tr.N
        poly = np.vstack([left[idx], right[idx][::-1]])
        ax.fill(poly[:, 0], poly[:, 1], color=ROAD_COL[typ], lw=0)
    for e in (left, right):
        ax.plot(*np.vstack([e, e[:1]]).T, color="#9a9a9a", lw=0.5)


def draw_objects(ax, world, annotate=True):
    for o in world.objects:
        x, y = o.pos
        if o.kind == "speed":
            ax.plot(x, y, "o", ms=13, mfc="white", mec="#dc3c3d", mew=1.8, zorder=5)
            ax.text(x, y, str(o.value), ha="center", va="center", fontsize=6.5, color=INK, zorder=6)
        elif o.kind == "stop":
            ax.plot(x, y, "8", ms=12, mfc="#dc3c3d", mec="white", mew=1, zorder=5)
            ax.text(x, y, "S", ha="center", va="center", fontsize=6.5, color="white", zorder=6, weight="bold")
        else:
            ax.plot(x, y, "s", ms=11, mfc=INK, mec="white", zorder=5)
            ax.text(x, y, "TL", ha="center", va="center", fontsize=5.5, color="white", zorder=6)
        if o.s_line is not None:
            tr = world.track
            p, psi = tr.point(o.s_line), tr.heading(o.s_line)
            n = np.array([-np.sin(psi), np.cos(psi)]) * tr.width_at(o.s_line) / 2
            ax.plot([p[0] - n[0], p[0] + n[0]], [p[1] - n[1], p[1] + n[1]], color=INK, lw=2, zorder=4)


def fig_tracks(runs, out):
    fig, axes = plt.subplots(1, len(runs), figsize=(5.2 * len(runs), 5.6))
    vmax = max(r["df"].v_act.max() for r in runs)
    for ax, r in zip(axes, runs):
        tr, df, sm = r["track"], r["df"], r["summary"]
        draw_road(ax, tr)
        pts = df[["x", "y"]].to_numpy()
        lc = LineCollection(np.stack([pts[:-1], pts[1:]], 1), cmap=SPEED_CMAP, norm=plt.Normalize(0, vmax), lw=1.6)
        lc.set_array(df.v_act.to_numpy()[:-1])
        ax.add_collection(lc)
        draw_objects(ax, r["world"])
        p0 = tr.point(0.0)
        ax.annotate("start", p0, xytext=(p0[0], p0[1] - 0.6), ha="center", fontsize=8, color=INK2,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
        ax.set_aspect("equal")
        ax.set_xlim(0, C.ARENA), ax.set_ylim(0, C.ARENA)
        ax.set_xlabel("x (m)"), ax.set_ylabel("y (m)")
        ax.set_title(f"Track seed {tr.seed}: {tr.length:.1f} m, {sm['laps_done']}/{sm['laps_target']} laps, "
                     f"laps {', '.join(f'{x:.0f}' for x in sm['lap_times_s'])} s\n"
                     f"|e_ct| mean {sm['mean_abs_ect_cm']:.1f} cm, max {sm['max_abs_ect_cm']:.1f} cm, "
                     f"departures {sm['lane_departures']}", fontsize=9)
    cb = fig.colorbar(lc, ax=axes, shrink=0.6, pad=0.01)
    cb.set_label("actual speed (m/s)")
    handles = [Patch(color=ROAD_COL[0], label="smooth surface"), Patch(color=ROAD_COL[1], label="rough surface"),
               plt.Line2D([], [], marker="o", ls="", mfc="white", mec="#dc3c3d", ms=9, label="speed-limit sign"),
               plt.Line2D([], [], marker="8", ls="", mfc="#dc3c3d", mec="white", ms=9, label="stop sign"),
               plt.Line2D([], [], marker="s", ls="", mfc=INK, ms=8, label="traffic light"),
               plt.Line2D([], [], color=INK, lw=2, label="stop line")]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=8)
    fig.suptitle("Phase 1: expert (pure pursuit) driving 3 laps through IK, Eq. 8/9 PWM, motor model and kinematics",
                 color=INK, fontsize=11)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_curvature(runs, out):
    fig, axes = plt.subplots(2 * len(runs), 1, figsize=(11, 3.0 * len(runs) * 1.1), sharex=False,
                             gridspec_kw=dict(height_ratios=[1, 1] * len(runs), hspace=0.75))
    for i, r in enumerate(runs):
        tr, df, w = r["track"], r["df"], r["world"]
        ax = axes[2 * i]
        ax.axhspan(-0.9, 0.9, color="#f3f3f3", lw=0)
        ax.plot(tr.s, tr.kappa, color=SERIES[0], lw=1.5)
        ax.axhline(0, color=INK2, lw=0.6)
        for o in w.objects:
            lab = str(o.value) if o.kind == "speed" else ("STOP" if o.kind == "stop" else "TL")
            ax.axvline(o.s, color=INK2, lw=0.6, ls=":")
            ax.text(o.s + 0.08, 2.45, lab, ha="left", va="top", fontsize=7, color=INK)
        ax.set_ylim(-2.6, 2.6)
        ax.set_xlabel("arc length s (m)")
        ax.set_xlim(0, tr.length)
        ax.set_ylabel("κ (1/m)")
        ax.set_title(f"Seed {tr.seed}: signed curvature κ(s); band = |κ| < 0.9 (not 'tight'); "
                     f"dotted = signs / lights", fontsize=9, loc="left", pad=4)
        ax = axes[2 * i + 1]
        lap = df[(df.S >= tr.length) & (df.S < 2 * tr.length)]
        sl = (lap.S - tr.length).to_numpy()
        ax.plot(sl, lap.v_curvature, color=SERIES[1], lw=1.2, label="curvature bound (expert profile)")
        ax.plot(sl, lap.v_ref, color=SERIES[0], lw=1.5, label="v_ref (slew-limited command)")
        ax.plot(sl, lap.v_act, color=INK, lw=1.0, ls="--", label="actual speed")
        ax.set_xlim(0, tr.length), ax.set_ylim(0, 1.05)
        ax.set_ylabel("m/s")
        ax.set_xlabel("arc length s (m)")
        ax.set_title(f"Seed {tr.seed}: lap-2 speed profile", fontsize=9, loc="left")
        if i == 0:
            ax.legend(loc="upper right", ncol=3, fontsize=8)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def shade_active(ax, df):
    t, act = df.t.to_numpy(), df.active.to_numpy()
    start = 0
    for i in range(1, len(act) + 1):
        if i == len(act) or act[i] != act[start]:
            ax.axvspan(t[start], t[min(i, len(t) - 1)], color=ACTIVE_COL[act[start]], alpha=0.22, lw=0)
            start = i


def fig_timeseries(r, out):
    df = r["df"]
    fig, axes = plt.subplots(4, 1, figsize=(12, 9.5), sharex=True, gridspec_kw=dict(hspace=0.35))
    ax = axes[0]
    shade_active(ax, df)
    ax.plot(df.t, df.v_target, color=INK2, lw=1.0, label="v_target = min(constraints)")
    ax.plot(df.t, df.v_ref, color=SERIES[0], lw=1.6, label="v_ref (slew-limited)")
    ax.plot(df.t, df.v_act, color=INK, lw=1.0, ls="--", label="actual speed")
    ax.set_ylim(0, 1.05), ax.set_ylabel("speed (m/s)")
    h, l = ax.get_legend_handles_labels()
    h += [Patch(color=ACTIVE_COL[k], alpha=0.35) for k in ACTIVE_ORDER]
    l += [f"active: {k}" for k in ACTIVE_ORDER]
    ax.legend(h, l, ncol=4, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 1.42))
    ax.set_title(f"Seed {r['track'].seed}: 3 expert laps (shading = which constraint sets the speed)",
                 fontsize=9, loc="left", pad=48)
    ax = axes[1]
    ax.plot(df.t, df.vL_cmd, color=SERIES[0], lw=1.2, label="left commanded")
    ax.plot(df.t, df.vL_act, color=SERIES[0], lw=0.9, ls="--", label="left actual")
    ax.plot(df.t, df.vR_cmd, color=SERIES[1], lw=1.2, label="right commanded")
    ax.plot(df.t, df.vR_act, color=SERIES[1], lw=0.9, ls="--", label="right actual")
    ax.set_ylabel("wheel speed (m/s)"), ax.legend(ncol=4, fontsize=7.5, loc="upper right")
    ax = axes[2]
    ax.plot(df.t, df.duty_L, color=SERIES[0], lw=1.0, label="duty L (ENA)")
    ax.plot(df.t, df.duty_R, color=SERIES[1], lw=1.0, label="duty R (ENB)")
    ax.axhline(C.U_MIN["L"], color=SERIES[0], lw=0.7, ls=":")
    ax.axhline(C.U_MIN["R"], color=SERIES[1], lw=0.7, ls=":")
    ax.set_ylim(0, 1), ax.set_ylabel("PWM duty"), ax.legend(ncol=2, fontsize=7.5, loc="upper right")
    ax = axes[3]
    ax.plot(df.t, 100 * df.e_ct, color=SERIES[0], lw=1.0, label="cross-track error")
    ax.plot(df.t, 100 * df.width / 2, color=INK2, lw=0.7, ls=":", label="± half lane width")
    ax.plot(df.t, -100 * df.width / 2, color=INK2, lw=0.7, ls=":")
    ax.set_ylabel("e_ct (cm, + = left)"), ax.set_xlabel("sim time (s)")
    ax.legend(ncol=2, fontsize=7.5, loc="upper right")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_texture(r, out):
    import cv2
    tr, w = r["track"], r["world"]
    tex = w.paint_stop_lines(tr.render_texture())
    rgb = cv2.cvtColor(tex, cv2.COLOR_BGR2RGB)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.3), gridspec_kw=dict(width_ratios=[1.2, 1, 1]))
    axes[0].imshow(rgb, extent=(0, C.ARENA, 0, C.ARENA))
    axes[0].set_title(f"Seed {tr.seed} texture: {tex.shape[1]}×{tex.shape[0]} px at {C.TEX_RES * 100:.1f} cm/px",
                      fontsize=9)
    axes[0].set_xlabel("x (m)"), axes[0].set_ylabel("y (m)"), axes[0].grid(False)
    # crop 1: a surface boundary; crop 2: the first stop line
    s_b = tr.segments[1][0]
    s_l = next(o.s_line for o in w.objects if o.s_line is not None)
    for ax, s0, name in ((axes[1], s_b, "smooth/rough boundary"), (axes[2], s_l, "stop line")):
        u, v = tr.world_to_tex(*tr.point(s0))
        u, v, hw = int(u), int(v), 160
        ax.imshow(rgb[v - hw:v + hw, u - hw:u + hw], interpolation="nearest")
        ax.set_title(f"1:1 crop, 1.6 m: {name} (s = {s0:.1f} m)", fontsize=9)
        ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_motor(out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    duty = np.linspace(0, 1, 401)
    ax = axes[0]
    for side, col in (("L", SERIES[0]), ("R", SERIES[1])):
        m = Motor(side)
        for vb, ls in ((C.BATTERY_V_FRESH, "-"), (C.BATTERY_V_SAGGED, "--")):
            ax.plot(duty, [m.steady_speed(d, 1, vb) for d in duty], color=col, ls=ls, lw=1.5,
                    label=f"{side}, battery {vb:.1f} V")
    ax.set_xlabel("PWM duty"), ax.set_ylabel("steady wheel speed (m/s)")
    ax.set_title("Motor model: deadzone (u_min L 0.18 / R 0.21), 4% gain mismatch, sag", fontsize=9, loc="left")
    ax.legend(fontsize=8)
    ax = axes[1]
    v = np.linspace(0, 1, 401)
    for pwm_map, vb, col, ls in (("comp", C.BATTERY_V_FRESH, SERIES[0], "-"),
                                 ("comp", C.BATTERY_V_SAGGED, SERIES[0], "--"),
                                 ("pi_linear", C.BATTERY_V_FRESH, SERIES[1], "-"),
                                 ("pi_linear", C.BATTERY_V_SAGGED, SERIES[1], "--")):
        m = Motor("L")
        act = [m.steady_speed(*speed_to_pwm(x, "L", pwm_map), vb) for x in v]
        ax.plot(v, act, color=col, ls=ls, lw=1.5, label=f"{pwm_map}, {vb:.1f} V")
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.7, ls=":", label="ideal")
    for val in (10, 20, 30):
        x = val * C.ALPHA_SCALE
        ax.axvline(x, color=INK2, lw=0.6, ls=":")
        ax.text(x, 0.97, f"SL{val}", rotation=90, ha="right", va="top", fontsize=7, color=INK2)
    ax.set_xlabel("commanded wheel speed (m/s)"), ax.set_ylabel("actual steady speed, left wheel (m/s)")
    ax.set_title("Eq. 9 deadzone compensation vs the Pi's linear map", fontsize=9, loc="left")
    ax.legend(fontsize=8, loc="lower right")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--laps", type=int, default=3)
    ap.add_argument("--out", default="results/phase1")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    runs, rows = [], []
    for seed in a.seeds:
        tr = Track(seed)
        w = World(tr)
        df, sm = run_expert(tr, w, laps=a.laps)
        runs.append(dict(track=tr, world=w, df=df, summary=sm))
        rows.append(dict(condition="fresh battery, comp", n_objects=len(w.objects), **sm))
    # same tracks with battery sag on, and with the Pi's linear map (no compensation)
    for seed in a.seeds:
        tr = Track(seed)
        w = World(tr)
        for cond, kw in (("battery sag, comp", dict(battery_sag=True)), ("fresh battery, pi_linear", dict(pwm_map="pi_linear"))):
            _, sm = run_expert(tr, w, laps=a.laps, **kw)
            rows.append(dict(condition=cond, n_objects=len(w.objects), **sm))

    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(a.out, "summary.csv"), index=False)
    cols = ["seed", "condition", "length_m", "n_objects", "laps_done", "lap_times_s", "mean_abs_ect_cm",
            "max_abs_ect_cm", "lane_departures", "max_abs_alat", "pct_alat_over", "speed_rmse_cmd_vs_act",
            "stop_sign_stops", "red_light_stops", "red_light_go_through"]
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.precision", 3):
        print(summ[cols].sort_values(["seed", "condition"]).to_string(index=False))

    fig_tracks(runs, os.path.join(a.out, "tracks.png"))
    fig_curvature(runs, os.path.join(a.out, "curvature.png"))
    fig_timeseries(runs[0], os.path.join(a.out, "timeseries.png"))
    fig_texture(runs[0], os.path.join(a.out, "texture.png"))
    fig_motor(os.path.join(a.out, "motor.png"))
    for r in runs:
        print(f"seed {r['track'].seed} objects:",
              ", ".join(f"{o.class_name(0) if o.kind != 'light' else 'Light'}@{o.s:.1f}" for o in r["world"].objects))
    print("figures written to", os.path.abspath(a.out))


if __name__ == "__main__":
    main()
