"""Phase 5 figures from results/phase5 (run scripts/phase5_evidence.py first)."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = os.path.join(ROOT, "results", "phase5")
INK, INK2 = "#191919", "#666666"
COL = {"raw": "#f47230", "scaled": "#257de0", "curv": "#00b894", "curv_pointk": "#ee7fac"}
LAB = {"raw": "raw: ω = ω̂", "scaled": "scaled: ω = ω̂·v_ref/v̂_nom", "curv": "curv: v_ref·(κ̂ + 0.5·corr), κ̂ window",
       "curv_pointk": "curv with point-κ CNN"}
ACT = {"cnn_nominal": "#257de0", "sign": "#f47230", "curvature": "#00b894", "vmax": "#bbbbbb", "watchdog": "#191919"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2, "legend.frameon": False})


def bars(df):
    cfgs = [c for c in COL if c in set(df.config)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col, title in zip(axes, ("slow_curve_mean_abs_ect_cm", "slow_curve_max_abs_ect_cm", "mean_abs_ect_cm"),
                              ("mean |e_ct| during sign-induced slowdowns on curves", "max |e_ct| during those slowdowns",
                               "mean |e_ct| over the whole lap")):
        g = df.groupby("config")[col]
        m, s = g.mean().reindex(cfgs), g.std().reindex(cfgs)
        x = np.arange(len(cfgs))
        ax.bar(x, m, yerr=s, color=[COL[c] for c in cfgs], width=0.65, capsize=4, error_kw=dict(ecolor=INK2, lw=1))
        for xi, v in zip(x, m):
            ax.text(xi, v + 0.1, f"{v:.1f}", ha="center", va="bottom", fontsize=8, color=INK)
        ax.set_xticks(x, cfgs), ax.set_ylabel("cm"), ax.set_title(title, loc="left", color=INK, fontsize=9)
    fig.suptitle(f"Yaw modes, {df.track.nunique()} tracks (7 + held-out 2000-2004), 1 lap each; bars = mean, whiskers = std across tracks",
                 x=0.01, ha="left", color=INK)
    fig.savefig(os.path.join(OUT, "yaw_modes_bars.png"), bbox_inches="tight", dpi=110)
    plt.close(fig)


def zoom(track):
    runs = {c: pd.read_csv(os.path.join(OUT, "runs", f"{c}_t{track}.csv")) for c in COL
            if os.path.exists(os.path.join(OUT, "runs", f"{c}_t{track}.csv"))}
    ref = runs["scaled"]
    m = ((ref.active == "sign") & (ref.v_sign < ref.v_nom_hat - 0.05) & (ref.kappa_true.abs() > 0.5)).to_numpy()
    if not m.any():
        return
    # longest slowdown-on-curve episode in the scaled run, +-1.5 m of track around it
    idx = np.flatnonzero(m)
    splits = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    ep = max(splits, key=len)
    S0, S1 = ref.S_abs.iloc[ep[0]] - 1.5, ref.S_abs.iloc[ep[-1]] + 1.5
    fig, axes = plt.subplots(3, 1, figsize=(12, 7.5), sharex=True, gridspec_kw=dict(hspace=0.12))
    for c, d in runs.items():
        w = d[(d.S_abs >= S0) & (d.S_abs <= S1)]
        axes[0].plot(w.S_abs, 100 * w.e_ct, color=COL[c], lw=1.6, label=LAB[c])
        axes[1].plot(w.S_abs, w.v_ref, color=COL[c], lw=1.2)
        axes[2].plot(w.S_abs, w.omega_cmd / w.v_act.clip(lower=0.05), color=COL[c], lw=1.0)
    w = ref[(ref.S_abs >= S0) & (ref.S_abs <= S1)]
    axes[1].plot(w.S_abs, w.v_nom_hat, color=INK2, lw=0.8, ls=":", label="v̂_nom (CNN)")
    axes[1].plot(w.S_abs, w.v_sign.clip(upper=1.05), color=INK, lw=0.8, ls="--", label="v_sign (latched)")
    axes[2].plot(w.S_abs, w.kappa_true, color=INK, lw=1.4, ls="--", label="true path curvature 0.3 m ahead")
    for a in axes:
        a.axvspan(ref.S_abs.iloc[ep[0]], ref.S_abs.iloc[ep[-1]], color="#f47230", alpha=0.08, lw=0)
    axes[0].set_ylabel("cross-track error (cm)"), axes[0].legend(fontsize=8, ncol=2, loc="upper left")
    axes[0].axhline(0, color=INK2, lw=0.6)
    axes[1].set_ylabel("v_ref (m/s)"), axes[1].legend(fontsize=8, loc="upper right")
    axes[2].set_ylabel("commanded ω / v (1/m)"), axes[2].set_xlabel("progress along the track (m)"), axes[2].legend(fontsize=8)
    axes[2].set_ylim(-3, 3)
    axes[0].set_title(f"Track {track}: a sign-induced slowdown on a curve (shaded), same stretch of track for every yaw mode",
                      loc="left", color=INK)
    fig.savefig(os.path.join(OUT, f"zoom_slowdown_curve_t{track}.png"), bbox_inches="tight", dpi=110)
    plt.close(fig)


def full_lap(cfg, track):
    d = pd.read_csv(os.path.join(OUT, "runs", f"{cfg}_t{track}.csv"))
    fig, axes = plt.subplots(2, 1, figsize=(13, 6.5), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1], hspace=0.1))
    ax = axes[0]
    t, act = d.t.to_numpy(), d.active.to_numpy()
    i0 = 0
    for i in range(1, len(act) + 1):
        if i == len(act) or act[i] != act[i0]:
            ax.axvspan(t[i0], t[min(i, len(t) - 1)], color=ACT.get(act[i0], "#bbbbbb"), alpha=0.15, lw=0)
            i0 = i
    ax.plot(d.t, d.v_nom_hat, color="#257de0", lw=1.0, label="v̂_nom (CNN)")
    ax.plot(d.t, d.v_sign.clip(upper=1.05), color="#f47230", lw=1.2, ls="--", label="v_sign (YOLO latch, range mode)")
    ax.plot(d.t, d.v_curv.clip(upper=1.05), color="#00b894", lw=1.0, label="v_curv (from κ̂)")
    ax.plot(d.t, d.true_limit, color=INK2, lw=1.0, ls=":", label="true posted limit")
    ax.plot(d.t, d.v_ref, color=INK, lw=1.5, label="v_ref")
    ax.plot(d.t, d.v_act, color="#6a4ce2", lw=1.0, label="actual")
    red = (d.reg_mode == "red").to_numpy()
    if red.any():
        ax.fill_between(d.t, 0, 1.08, where=red, color="#ec4647", alpha=0.25, lw=0, step="post", label="RED latched")
    ax.set_ylim(0, 1.08), ax.set_ylabel("m/s"), ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    ax.set_title(f"Closed loop, track {track}, yaw={cfg}: shading = active constraint (blue CNN nominal, orange sign/red/stop, green curvature)",
                 loc="left", color=INK, pad=36)
    axes[1].plot(d.t, 100 * d.e_ct, color="#257de0", lw=1.0, label="cross-track error")
    axes[1].plot(d.t, 100 * d.width / 2, color=INK2, lw=0.6, ls=":")
    axes[1].plot(d.t, -100 * d.width / 2, color=INK2, lw=0.6, ls=":", label="± half lane")
    axes[1].set_ylabel("cm"), axes[1].set_xlabel("sim time (s)"), axes[1].legend(fontsize=8, ncol=2)
    fig.savefig(os.path.join(OUT, f"full_lap_{cfg}_t{track}.png"), bbox_inches="tight", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    df = pd.read_csv(os.path.join(OUT, "summary.csv"))
    bars(df)
    for tr in sorted(set(df.track)):
        zoom(tr)
    for cfg in ("scaled", "curv"):
        full_lap(cfg, 7)
    print("figures in", OUT)
