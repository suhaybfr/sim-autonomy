"""Plot simulated vs measured left-wheel speed from HIL runs (CSV from scripts/drive.py --hil left --csv ...).

    python scripts/hil_report.py out.png run1.csv[:label] run2.csv[:label] ...
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main(out, *runs):
    fig, axes = plt.subplots(len(runs), 1, figsize=(13, 3.2 * len(runs)), squeeze=False)
    for ax, spec in zip(axes[:, 0], runs):
        path, _, label = spec.partition(":")
        d = pd.read_csv(path)
        m = d.v_meas_L.notna()
        e = d.v_sim_L[m] - d.v_meas_L[m]
        ax.plot(d.t, d.v_sim_L, color="#257de0", lw=1.4, label="simulated left wheel (motor model)")
        ax.plot(d.t[m], d.v_meas_L[m], color="#f47230", lw=1.0, label="measured left wheel (encoder via Pi)")
        ax.plot(d.t, d.duty_L, color="#999999", lw=0.8, ls=":", label="PWM duty sent (0..1)")
        ax.set_ylabel("m/s  |  duty")
        ax.set_title(f"{label or path}: RMSE {np.sqrt((e ** 2).mean()):.3f} m/s, bias {e.mean():+.3f} m/s, "
                     f"HIL replies {100 * d.hil_ok.mean():.0f}%, RTT median {d.hil_rtt_ms.median():.1f} ms", loc="left", fontsize=9)
        ax.spines["top"].set_visible(False), ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper right")
    axes[-1, 0].set_xlabel("sim time (s)")
    fig.savefig(out, bbox_inches="tight", dpi=110)
    print("written", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
