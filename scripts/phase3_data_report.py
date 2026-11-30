"""Phase 3 dataset report: sample counts, label distributions per split, ROI samples.

Outputs results/phase3/: data_labels.png, data_roi_samples.png, data_summary.csv
"""
import glob
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C

OUT = os.path.join(ROOT, "results", "phase3")
SPLITS = ["train", "val", "test"]
COLS = dict(zip(SPLITS, ["#257de0", "#f47230", "#00b894"]))
INK, INK2 = "#191919", "#666666"


def load(split):
    return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(ROOT, "data", "cnn", split, "*.csv")))])


def main():
    os.makedirs(OUT, exist_ok=True)
    meta = {s: load(s) for s in SPLITS}
    rows = []
    for s, m in meta.items():
        rows.append(dict(split=s, tracks=m.track.nunique(), samples=len(m), noisy_pct=100 * (m["mode"] == "noisy").mean(),
                         rough_pct=100 * (m.surface == 1).mean(), still_pct=100 * (m.v_act.abs() < 0.02).mean(),
                         omega_clipped_pct=100 * (m.omega_star.abs() > C.OMEGA_MAX).mean(),
                         e_ct_std_cm=100 * m.e_ct.std(), e_psi_std_deg=np.degrees(m.e_psi.std()),
                         v_nom_mean=m.v_nom_star.mean(), omega_std=m.omega_star.clip(-3, 3).std(), kappa_std=m.kappa_star.std()))
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(OUT, "data_summary.csv"), index=False)
    with pd.option_context("display.width", 200, "display.precision", 2):
        print(summ.to_string(index=False))
    assert not set(meta["train"].track) & set(meta["test"].track) and not set(meta["val"].track) & set(meta["test"].track)
    print("track sets are disjoint across splits:", {s: sorted(m.track.unique()) for s, m in meta.items()})

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2, "legend.frameon": False})
    fig, axes = plt.subplots(1, 5, figsize=(19, 3.4))
    specs = [("v_nom_star", "v_nom* (m/s)", np.linspace(0.45, 0.95, 26), 1),
             ("omega_star", "ω* (rad/s, clipped ±3 for training)", np.linspace(-3.2, 3.2, 33), 1),
             ("kappa_star", "κ* (1/m)", np.linspace(-1.5, 2.6, 42), 1),
             ("e_ct", "cross-track error at record (cm)", np.linspace(-35, 35, 36), 100),
             ("e_psi", "heading error at record (deg)", np.linspace(-32, 32, 33), 180 / np.pi)]
    for ax, (col, xl, bins, k) in zip(axes, specs):
        for s in SPLITS:
            v = meta[s][col].to_numpy() * k
            if col == "omega_star":
                v = np.clip(v, -C.OMEGA_MAX, C.OMEGA_MAX)
            ax.hist(v, bins=bins, density=True, histtype="step", lw=1.6, color=COLS[s], label=f"{s} (n={len(v)})")
        ax.set_xlabel(xl), ax.set_yticks([])
    axes[0].legend(loc="upper left", fontsize=8)
    axes[0].set_ylabel("density")
    fig.suptitle("Phase 3 CNN dataset: label and pose-error distributions per split (split by track)", color=INK, x=0.01,
                 ha="left")
    fig.savefig(os.path.join(OUT, "data_labels.png"), bbox_inches="tight", dpi=110)
    plt.close(fig)

    # ROI samples: 4 per split, spread over tracks
    tiles = []
    rng = np.random.default_rng(0)
    for s in SPLITS:
        files = sorted(glob.glob(os.path.join(ROOT, "data", "cnn", s, "*.npz")))
        for f in rng.choice(files, 4, replace=False):
            z = np.load(f)
            m = pd.read_csv(f[:-4] + ".csv")
            i = int(rng.integers(len(m)))
            im = cv2.resize(z["roi"][i], (400, 132), interpolation=cv2.INTER_NEAREST)
            r = m.iloc[i]
            cv2.rectangle(im, (0, 0), (400, 30), (0, 0, 0), -1)
            cv2.putText(im, f"{s} t{r.track} {r['mode']}  v*={r.v_nom_star:.2f} w*={z['omega'][i]:+.2f} k*={r.kappa_star:+.2f}",
                        (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(im, f"e_ct={100 * r.e_ct:+.1f}cm  e_psi={np.degrees(r.e_psi):+.0f}deg  "
                            f"{['smooth', 'rough'][int(r.surface)]}  w={r.width:.2f}m",
                        (4, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(im)
    cv2.imwrite(os.path.join(OUT, "data_roi_samples.png"), np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, 12, 4)]))


if __name__ == "__main__":
    main()
