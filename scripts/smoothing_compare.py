"""Before/after comparison of the regulatory braking smoothing (same throttle script, weights and track).

    python scripts/smoothing_compare.py results/driver/before_smoothing/mixed.csv results/driver/mixed.csv results/driver/smoothing_before_after.png
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DT = 0.05
INK, INK2 = "#191919", "#666666"
COL = {"before": "#f47230", "after": "#257de0"}


def stats(df):
    a = np.diff(df.v_act.to_numpy()) / DT
    a_ref = np.diff(df.v_ref.to_numpy()) / DT
    j = np.diff(a_ref) / DT
    brake = a < -0.05
    return dict(peak_decel=-a.min(), p95_decel=-np.percentile(a[brake], 5) if brake.any() else 0.0,
                peak_jerk_cmd=np.abs(j).max(), p99_jerk_cmd=np.percentile(np.abs(j), 99),
                time_s=df.t.iloc[-1] + DT)


def events(df, kind):
    """Start times of stops (reg_mode -> stop) or speed-limit decreases (latched limit drops)."""
    if kind == "stop":
        m = (df.reg_mode == "stop").to_numpy()
        return df.t.to_numpy()[1:][m[1:] & ~m[:-1]]
    lim = df.true_limit.to_numpy()
    return df.t.to_numpy()[1:][lim[1:] < lim[:-1] - 1e-9]


def main(before_csv, after_csv, out):
    dfs = {"before": pd.read_csv(before_csv), "after": pd.read_csv(after_csv)}
    for k, d in dfs.items():
        print(k, {a: round(float(b), 2) for a, b in stats(d).items()})
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2, "legend.frameon": False})
    fig, axes = plt.subplots(2, 2, figsize=(13, 6.4), sharex="col", gridspec_kw=dict(hspace=0.12))
    for col, (kind, title) in enumerate((("stop", "Stop-sign stop"), ("limit", "Lower speed limit (sign reached at t=0)"))):
        for name, d in dfs.items():
            ev = events(d, kind)
            if not len(ev):
                continue
            t0 = ev[1] if (kind == "stop" and len(ev) > 1) else ev[0]
            w = d[(d.t >= t0 - 4) & (d.t <= t0 + 4)]
            tt = w.t - t0
            a = np.gradient(w.v_act.to_numpy(), DT)
            axes[0, col].plot(tt, w.v_act, color=COL[name], lw=1.6, label=f"{name}: actual speed")
            axes[0, col].plot(tt, w.v_ref, color=COL[name], lw=0.9, ls="--", label=f"{name}: commanded")
            axes[1, col].plot(tt, a, color=COL[name], lw=1.4, label=name)
        axes[0, col].set_title(title, loc="left", color=INK)
        axes[0, col].set_ylabel("speed (m/s)"), axes[1, col].set_ylabel("acceleration (m/s²)")
        axes[1, col].set_xlabel("time relative to the event (s)")
        axes[1, col].axhline(0, color=INK2, lw=0.6)
    axes[0, 0].legend(fontsize=8, loc="lower left")
    axes[1, 0].legend(fontsize=8, loc="lower left")
    fig.savefig(out, bbox_inches="tight", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main(*sys.argv[1:4])
