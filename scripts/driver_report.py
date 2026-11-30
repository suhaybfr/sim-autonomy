"""Plot a driver-mode run (CSV from scripts/drive.py --csv): what you asked for vs what the system allowed.

    python scripts/driver_report.py results/driver/floor_it.csv results/driver/floor_it.png
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

INK, INK2 = "#191919", "#666666"
ACT = {"driver": "#257de0", "sign": "#f47230", "curvature": "#00b894", "vmax": "#bbbbbb"}


def main(csv, out, title=None):
    df = pd.read_csv(csv)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2, "legend.frameon": False})
    fig, axes = plt.subplots(2, 1, figsize=(13, 6.5), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1], hspace=0.12))
    ax = axes[0]
    t, act = df.t.to_numpy(), df.active.to_numpy()
    i0 = 0
    for i in range(1, len(act) + 1):
        if i == len(act) or act[i] != act[i0]:
            ax.axvspan(t[i0], t[min(i, len(t) - 1)], color=ACT[act[i0]], alpha=0.16, lw=0)
            i0 = i
    ax.plot(df.t, df.v_user, color=ACT["driver"], lw=1.8, label="you asked for (W/S throttle)")
    ax.plot(df.t, df.v_sign.clip(upper=1.05), color=ACT["sign"], lw=1.2, ls="--", label="sign limit from YOLO latch")
    ax.plot(df.t, df.true_limit, color=INK2, lw=1.0, ls=":", label="true posted limit (ground truth)")
    ax.plot(df.t, df.v_ref, color=INK, lw=1.4, label="commanded v_ref")
    ax.plot(df.t, df.v_act, color="#6a4ce2", lw=1.0, label="actual speed")
    ax.set_ylim(0, 1.08), ax.set_ylabel("speed (m/s)")
    h, l = ax.get_legend_handles_labels()
    h += [Patch(color=ACT[k], alpha=0.3) for k in ("driver", "sign", "curvature")]
    l += ["in control: you", "capped by: sign / red / stop", "capped by: curvature"]
    ax.legend(h, l, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.22), fontsize=8)
    capped = 100 * df.capped.mean()
    over = 100 * (df.v_act > df.true_limit * 1.05 + 1e-9).mean()
    ax.set_title(title or f"Driver mode: capped {capped:.0f}% of the time; actual speed above the true limit +5% "
                 f"for {over:.1f}% of the time", loc="left", color=INK, pad=42)
    ax = axes[1]
    ax.step(df.t, df.latched_limit, where="post", color=ACT["sign"], lw=1.4, label="latched limit (units)")
    ax.step(df.t, df.true_limit_units, where="post", color=INK2, lw=1.0, ls=":", label="true posted limit (units)")
    for mode, c in (("red", "#ec4647"), ("stop", "#ee7fac")):
        m = (df.reg_mode == mode).to_numpy()
        ax.fill_between(df.t, 0, 125, where=m, color=c, alpha=0.25, lw=0, step="post", label=f"{mode.upper()} latched")
    ax.set_ylim(0, 125), ax.set_ylabel("limit (km/h units)"), ax.set_xlabel("sim time (s)")
    ax.legend(ncol=4, loc="lower right", fontsize=8)
    fig.savefig(out, bbox_inches="tight", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main(*sys.argv[1:3])
