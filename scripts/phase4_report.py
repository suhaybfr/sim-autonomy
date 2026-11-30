"""Phase 4 figures from results/phase4 (written by train.py): loss curves, predicted-vs-true per head (random test
tracks vs real OSM roads, separately), and sigma_kappa calibration.

    python scripts/phase4_report.py
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

OUT = os.path.join(ROOT, "results", "phase4")
INK, INK2 = "#191919", "#666666"
MODELS = {"lc0.5_point": ("λc=0.5, κ point (brief)", "#f47230"), "lc0.0_point": ("λc=0, κ point (brief)", "#257de0"),
          "lc0.0_window": ("λc=0, κ window 0.3–1.3 m", "#00b894")}
SPLITS = {"random_test_tracks": ("random test tracks", "#257de0"), "osm_real_roads": ("real OSM roads (never trained on)", "#f47230")}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2, "legend.frameon": False})


def curves():
    fig, axes = plt.subplots(1, 4, figsize=(18, 3.8))
    for tag, (lab, col) in MODELS.items():
        h = json.load(open(os.path.join(OUT, f"history_{tag}.json")))
        ep = [r["epoch"] for r in h]
        for ax, key, title in zip(axes, ("total", "omega", "v", "kappa_nll"), ("total loss", "ω Huber (normalised)",
                                                                                  "v_nom Huber (normalised)", "κ Gaussian NLL")):
            ax.plot(ep, [r[f"train_{key}"] for r in h], color=col, lw=1, ls="--")
            ax.plot(ep, [r[f"val_{key}"] for r in h], color=col, lw=1.6, label=lab)
            ax.set_title(title, loc="left", color=INK), ax.set_xlabel("epoch")
    axes[0].legend(fontsize=8)
    axes[0].text(0.02, 0.02, "solid = val, dashed = train", transform=axes[0].transAxes, fontsize=8, color=INK2)
    fig.savefig(os.path.join(OUT, "loss_curves.png"), bbox_inches="tight", dpi=110)
    plt.close(fig)


def scatter(tag):
    p = np.load(os.path.join(OUT, f"preds_{tag}.npz"))
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, (pk, tk, lab, lim) in zip(axes, (("omega", "omega", "ω (rad/s)", 3.2), ("v_nom", "v", "v_nom (m/s)", None),
                                             ("kappa", "kappa", "κ (1/m)", 2.6))):
        for split, (slab, col) in SPLITS.items():
            yt, yp = p[f"{split}_true_{tk}"], p[f"{split}_{pk}"]
            err = np.sqrt(np.mean((yp - yt) ** 2)) if pk != "kappa" else np.mean(np.abs(yp - yt))
            ax.scatter(yt, yp, s=3, alpha=0.25 if split.startswith("random") else 0.4, color=col,
                       label=f"{slab}: {'MAE' if pk == 'kappa' else 'RMSE'} {err:.3f}")
        lo, hi = (-lim, lim) if lim else (0.4, 1.0)
        ax.plot([lo, hi], [lo, hi], color=INK2, lw=0.8, ls=":")
        ax.set_xlim(lo, hi), ax.set_ylim(lo, hi), ax.set_aspect("equal")
        ax.set_xlabel(f"true {lab}"), ax.set_ylabel(f"predicted {lab}")
        ax.legend(fontsize=8, loc="upper left", markerscale=4)
    fig.suptitle(f"Predicted vs true per head: {MODELS[tag][0]}", color=INK, x=0.01, ha="left")
    fig.savefig(os.path.join(OUT, f"scatter_{tag}.png"), bbox_inches="tight", dpi=110)
    plt.close(fig)


def calibration():
    fig, ax = plt.subplots(figsize=(6.5, 5))
    q = np.linspace(0.05, 0.95, 19)
    for tag, (lab, col) in MODELS.items():
        p = np.load(os.path.join(OUT, f"preds_{tag}.npz"))
        for split, ls in (("random_test_tracks", "-"), ("osm_real_roads", "--")):
            z = np.abs(p[f"{split}_kappa"] - p[f"{split}_true_kappa"]) / p[f"{split}_sigma_kappa"]
            obs = [np.mean(z <= norm.ppf(0.5 + c / 2)) for c in q]
            ax.plot(q, obs, color=col, ls=ls, lw=1.5, label=f"{lab} – {'random test' if ls == '-' else 'OSM roads'}")
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=":")
    ax.set_xlabel("expected coverage of the ±kσ interval"), ax.set_ylabel("observed coverage")
    ax.set_title("σ_κ calibration (after val temperature scaling)\nbelow the diagonal = overconfident", loc="left", color=INK)
    ax.legend(fontsize=7)
    fig.savefig(os.path.join(OUT, "sigma_calibration.png"), bbox_inches="tight", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    curves()
    for tag in MODELS:
        scatter(tag)
    calibration()
    print("figures in", OUT)
