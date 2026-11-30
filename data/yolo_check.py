"""Phase 3: YOLO transfer check on held-out sim test frames (6 test tracks, eval-split sign crops).

1. weights/yolo_signs.pt, UNMODIFIED, on data/yolo test frames:
     * ultralytics val: precision, recall (at its max-F1 confidence), mAP@0.5, mAP@0.5:0.95, per class
     * operating point used by the controller (conf >= YOLO_CONF = 0.5, IoU >= 0.5, class must match):
       recall/precision overall, per class, by GT box height and by distance (user requirement)
2. If mAP@0.5 < 0.7: fine-tune a COPY for 30 epochs on the sim TRAIN frames (val = sim val frames), save it as
   weights/yolo_signs_sim.pt and evaluate both models side by side, also on the REAL dataset's test split
   (a copy of its 638 images) to show what the fine-tune costs on real photos.
The original weights' sha256 is checked before and after.

    python data/yolo_check.py            # everything
    python data/yolo_check.py --no_finetune
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2
import numpy as np
import pandas as pd

import config as C
from sim.overlay import draw, iou

DATA = os.path.join(ROOT, "data", "yolo")
OUT = os.path.join(ROOT, "results", "phase3")
RUNS = os.path.join(ROOT, "runs")
W_ORIG = os.path.join(ROOT, "weights", "yolo_signs.pt")
W_SIM = os.path.join(ROOT, "weights", "yolo_signs_sim.pt")
REAL_DS = os.path.join(os.path.dirname(ROOT), "Self-Driving Cars.v4-version-4-prescan-640x640.yolov11")
REAL_COPY = os.path.join(ROOT, "data", "real_test")
SIZE_BINS = [0, 16, 24, 32, 48, 64, 96, 128, 10_000]
SIZE_LABELS = ["<16", "16-24", "24-32", "32-48", "48-64", "64-96", "96-128", ">=128"]
DIST_BINS = [0, 1, 1.5, 2, 3, 4, 6, 100]
DIST_LABELS = ["<1 m", "1-1.5", "1.5-2", "2-3", "3-4", "4-6", ">=6 m"]
MAP_THRESHOLD = 0.7
FT_EPOCHS = 30


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def ultra_val(weights, data_yaml, split, tag):
    from ultralytics import YOLO
    m = YOLO(weights, task="detect")
    r = m.val(data=data_yaml, split=split, imgsz=640, batch=16, device=0, plots=False, verbose=False,
              project=os.path.join(RUNS, "val"), name=tag, exist_ok=True)
    per = []
    for i, c in enumerate(r.ap_class_index):
        p, rec, ap50, ap = r.box.class_result(i)
        per.append(dict(cls=int(c), name=C.CLASS_NAMES[int(c)], P=p, R=rec, AP50=ap50, AP50_95=ap))
    overall = dict(P=r.box.mp, R=r.box.mr, mAP50=r.box.map50, mAP50_95=r.box.map,
                   ms_per_img=sum(r.speed.values()))
    return overall, pd.DataFrame(per)


def operating_point(weights, split="test", conf=C.YOLO_CONF, tag=""):
    """Greedy class-aware matching at the controller's confidence threshold."""
    from ultralytics import YOLO
    m = YOLO(weights, task="detect")
    meta = pd.read_csv(os.path.join(DATA, f"meta_{split}.csv"))
    gts, fps, confusions, lat = [], [], [], []
    imgs = sorted(meta.image.unique())
    for name in imgs:
        img = cv2.imread(os.path.join(DATA, "images", split, name + ".jpg"))
        t0 = time.perf_counter()
        r = m.predict(img, conf=conf, verbose=False, device=0)[0]
        lat.append(1000 * (time.perf_counter() - t0))
        dets = sorted([dict(box=b.tolist(), cls=int(c), conf=float(s)) for b, c, s in
                       zip(r.boxes.xyxy.cpu(), r.boxes.cls.cpu(), r.boxes.conf.cpu())], key=lambda d: -d["conf"])
        g = meta[meta.image == name].to_dict("records")
        hit = [False] * len(g)
        for d in dets:
            best, bi = 0.5, None
            for i, gt in enumerate(g):
                if hit[i] or gt["cls"] != d["cls"]:
                    continue
                v = iou(d["box"], (gt["x0"], gt["y0"], gt["x1"], gt["y1"]))
                if v >= best:
                    best, bi = v, i
            if bi is None:
                fps.append(dict(image=name, cls=d["cls"], conf=d["conf"]))
                for gt in g:  # a wrong-class box on top of a GT is a confusion
                    if iou(d["box"], (gt["x0"], gt["y0"], gt["x1"], gt["y1"])) >= 0.5:
                        confusions.append(dict(true=gt["name"], pred=C.CLASS_NAMES[d["cls"]], conf=d["conf"]))
                        break
            else:
                hit[bi] = True
        for gt, h in zip(g, hit):
            gts.append(dict(gt, hit=h))
    gt = pd.DataFrame(gts)
    gt["size"] = pd.cut(gt.h, SIZE_BINS, right=False, labels=SIZE_LABELS)
    gt["distance"] = pd.cut(gt.dist, DIST_BINS, right=False, labels=DIST_LABELS)
    fp = pd.DataFrame(fps, columns=["image", "cls", "conf"])
    tp = int(gt.hit.sum())
    overall = dict(images=len(imgs), gt=len(gt), TP=tp, FP=len(fp), FN=len(gt) - tp, recall=tp / len(gt),
                   precision=tp / max(tp + len(fp), 1), ms_per_img_predict=float(np.median(lat)))
    per_cls = gt.groupby("name").agg(n_gt=("hit", "size"), TP=("hit", "sum"))
    fp_cls = fp.groupby(fp.cls.map(C.CLASS_NAMES)).size() if len(fp) else pd.Series(dtype=int)
    per_cls["FP"] = fp_cls.reindex(per_cls.index).fillna(0).astype(int)
    per_cls["recall@0.5"] = per_cls["TP"] / per_cls["n_gt"]
    per_cls["precision@0.5"] = per_cls["TP"] / (per_cls["TP"] + per_cls["FP"]).clip(lower=1)
    by_size = gt.groupby("size", observed=False).hit.agg(["sum", "count"]).reindex(SIZE_LABELS)
    by_dist = gt.groupby("distance", observed=False).hit.agg(["sum", "count"]).reindex(DIST_LABELS)
    for b in (by_size, by_dist):
        b["recall"] = b["sum"] / b["count"].replace(0, np.nan)
    gt.to_csv(os.path.join(OUT, f"gt_hits_{tag}.csv"), index=False)
    return overall, per_cls, by_size, by_dist, pd.DataFrame(confusions)


def make_real_copy():
    """Copy the real dataset's test split (read-only source) so ultralytics' label cache is written here."""
    if not os.path.isdir(os.path.join(REAL_COPY, "images", "test")):
        for k in ("images", "labels"):
            shutil.copytree(os.path.join(REAL_DS, "test", k), os.path.join(REAL_COPY, k, "test"))
    yaml = os.path.join(REAL_COPY, "data.yaml")
    with open(yaml, "w") as f:
        f.write(f"path: {REAL_COPY}\ntrain: images/test\nval: images/test\ntest: images/test\nnc: {len(C.CLASS_NAMES)}\n"
                "names:\n" + "".join(f"  {k}: {v}\n" for k, v in C.CLASS_NAMES.items()))
    return yaml


def finetune():
    from ultralytics import YOLO
    tmp = os.path.join(RUNS, "yolo_signs_copy.pt")
    shutil.copy(W_ORIG, tmp)
    m = YOLO(tmp, task="detect")
    m.train(data=os.path.join(DATA, "data.yaml"), epochs=FT_EPOCHS, imgsz=640, batch=16, device=0, workers=8, seed=0,
            deterministic=True, fliplr=0.0,  # mirrored speed-limit digits are not realistic
            project=os.path.join(RUNS, "yolo_ft"), name="sim", exist_ok=True, plots=True, verbose=False)
    best = os.path.join(RUNS, "yolo_ft", "sim", "weights", "best.pt")
    shutil.copy(best, W_SIM)
    return pd.read_csv(os.path.join(RUNS, "yolo_ft", "sim", "results.csv"))


def plot_breakdowns(results, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2 = "#191919", "#666666"
    cols = {"original": "#257de0", "fine-tuned (sim)": "#f47230"}
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": ink2,
                         "xtick.color": ink2, "ytick.color": ink2, "axes.labelcolor": ink2, "legend.frameon": False})
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
    for ax, key, labels, xl in ((axes[0], "by_size", SIZE_LABELS, "GT box height (px)"),
                                (axes[1], "by_dist", DIST_LABELS, "distance camera→sign (m)")):
        names = list(results)
        wbar = 0.8 / len(names)
        x = np.arange(len(labels))
        for j, name in enumerate(names):
            b = results[name][key]
            rec = b["recall"].to_numpy(dtype=float)
            xs = x + (j - (len(names) - 1) / 2) * wbar
            ax.bar(xs, np.nan_to_num(rec), width=wbar * 0.92, color=cols.get(name, "#00b894"), label=name)
            for xi, rv in zip(xs, rec):
                if not np.isnan(rv):
                    ax.text(xi, rv + 0.015, f"{rv:.2f}", ha="center", va="bottom", fontsize=7, color=ink)
        n = results[names[0]][key]["count"].to_numpy()
        ax.set_xticks(x, [f"{l}\nn={int(c)}" for l, c in zip(labels, n)])
        ax.set_ylim(0, 1.1), ax.set_xlabel(xl), ax.set_ylabel(f"recall (conf≥{C.YOLO_CONF}, IoU≥0.5)")
        ax.set_title(f"YOLO recall on held-out sim test frames, by {'box height' if key == 'by_size' else 'distance'}",
                     loc="left", color=ink)
    axes[0].legend(loc="upper left")
    fig.savefig(out, bbox_inches="tight", dpi=110)
    plt.close(fig)


def plot_per_class(per_class, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2 = "#191919", "#666666"
    cols = {"original": "#257de0", "fine-tuned (sim)": "#f47230"}
    names = list(per_class)
    order = list(C.CLASS_NAMES.values())
    fig, ax = plt.subplots(figsize=(14, 4))
    x = np.arange(len(order))
    wbar = 0.8 / len(names)
    for j, name in enumerate(names):
        v = per_class[name].set_index("name").reindex(order)["AP50"].to_numpy(dtype=float)
        ax.bar(x + (j - (len(names) - 1) / 2) * wbar, np.nan_to_num(v), width=wbar * 0.92,
               color=cols.get(name, "#00b894"), label=name)
    ax.set_xticks(x, [o.replace("Speed Limit ", "SL").replace(" Light", "") for o in order])
    ax.set_ylim(0, 1.18), ax.set_ylabel("AP@0.5"), ax.legend(frameon=False, ncol=2, loc="upper left")
    ax.set_title("Per-class AP@0.5 on held-out sim test frames", loc="left", color=ink)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.savefig(out, bbox_inches="tight", dpi=110)
    plt.close(fig)


def sample_montage(weights_list, out, n=8):
    from ultralytics import YOLO
    from sim.overlay import yolo_detections
    meta = pd.read_csv(os.path.join(DATA, "meta_test.csv"))
    rng = np.random.default_rng(0)
    imgs = rng.choice(sorted(meta.image.unique()), n, replace=False)
    models = [(tag, YOLO(w, task="detect")) for tag, w in weights_list]
    rows = []
    for name in imgs:
        img = cv2.imread(os.path.join(DATA, "images", "test", name + ".jpg"))
        g = meta[meta.image == name]
        labels = [dict(name=r["name"], box=(r["x0"], r["y0"], r["x1"], r["y1"])) for r in g.to_dict("records")]
        tiles = [cv2.resize(draw(img, labels, [f"{tag}: GT (green/red) vs YOLO conf>=0.5 (orange)"],
                                 yolo_detections(m, img)), (480, 360)) for tag, m in models]
        rows.append(np.hstack(tiles))
    cv2.imwrite(out, np.vstack(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no_finetune", action="store_true")
    ap.add_argument("--force_finetune", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    h0 = sha256(W_ORIG)
    data_yaml = os.path.join(DATA, "data.yaml")
    real_yaml = make_real_copy()

    models = {"original": W_ORIG}
    ov, pc, bs, bd, conf = {}, {}, {}, {}, {}
    ov["original"], pc["original"] = ultra_val(W_ORIG, data_yaml, "test", "orig_sim_test")
    op = operating_point(W_ORIG, tag="original")
    print(f"ORIGINAL on sim test: mAP50 {ov['original']['mAP50']:.3f}  mAP50-95 {ov['original']['mAP50_95']:.3f}  "
          f"P {ov['original']['P']:.3f}  R {ov['original']['R']:.3f}")

    ft_hist = None
    need = ov["original"]["mAP50"] < MAP_THRESHOLD
    if (need and not a.no_finetune) or a.force_finetune:
        print(f"mAP50 {ov['original']['mAP50']:.3f} < {MAP_THRESHOLD}: fine-tuning a copy for {FT_EPOCHS} epochs ...")
        ft_hist = finetune()
        models["fine-tuned (sim)"] = W_SIM
    elif os.path.exists(W_SIM) and a.no_finetune:
        models["fine-tuned (sim)"] = W_SIM

    ops = {"original": op}
    for name, w in models.items():
        if name != "original":
            ov[name], pc[name] = ultra_val(w, data_yaml, "test", "ft_sim_test")
            ops[name] = operating_point(w, tag="finetuned")
    real = {name: ultra_val(w, real_yaml, "test", f"{'orig' if name == 'original' else 'ft'}_real_test")[0]
            for name, w in models.items()}
    assert sha256(W_ORIG) == h0, "original weights changed!"

    # ---------------- tables
    rows = []
    for name in models:
        o, opo = ov[name], ops[name][0]
        rows.append(dict(model=name, eval_set="sim test (6 tracks, eval crops)", P=o["P"], R=o["R"], mAP50=o["mAP50"],
                         mAP50_95=o["mAP50_95"], recall_at_0_5=opo["recall"], precision_at_0_5=opo["precision"],
                         TP=opo["TP"], FP=opo["FP"], FN=opo["FN"], ms_per_img=o["ms_per_img"]))
        r = real[name]
        rows.append(dict(model=name, eval_set="REAL dataset test split (638 imgs)", P=r["P"], R=r["R"], mAP50=r["mAP50"],
                         mAP50_95=r["mAP50_95"], ms_per_img=r["ms_per_img"]))
    overall = pd.DataFrame(rows)
    overall.to_csv(os.path.join(OUT, "yolo_overall.csv"), index=False)

    per = []
    for name in models:
        t = pc[name].set_index("name")[["AP50", "AP50_95", "P", "R"]].join(ops[name][1], how="outer")
        t.insert(0, "model", name)
        per.append(t.reindex(list(C.CLASS_NAMES.values())).assign(model=name))
    per_class = pd.concat(per)
    per_class.to_csv(os.path.join(OUT, "yolo_per_class.csv"))
    for key, idx in (("by_size", 2), ("by_dist", 3)):
        pd.concat({name: ops[name][idx] for name in models}, axis=1).to_csv(os.path.join(OUT, f"yolo_recall_{key}.csv"))
    for name in models:
        cf = ops[name][4]
        if len(cf):
            cf.groupby(["true", "pred"]).size().rename("count").to_csv(
                os.path.join(OUT, f"yolo_confusions_{'original' if name == 'original' else 'finetuned'}.csv"))

    plot_breakdowns({n: dict(by_size=ops[n][2], by_dist=ops[n][3]) for n in models},
                    os.path.join(OUT, "yolo_recall_breakdown.png"))
    plot_per_class({n: pc[n] for n in models}, os.path.join(OUT, "yolo_per_class_ap50.png"))
    sample_montage([(n if n == "original" else "fine-tuned", w) for n, w in models.items()],
                   os.path.join(OUT, "yolo_samples.png"))
    json.dump(dict(original_sha256=h0, finetuned=W_SIM if len(models) > 1 else None, threshold=MAP_THRESHOLD,
                   epochs=FT_EPOCHS if ft_hist is not None else None),
              open(os.path.join(OUT, "yolo_run.json"), "w"), indent=1)

    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.precision", 3):
        print("\n=== overall ===")
        print(overall.to_string(index=False))
        print("\n=== per class (sim test) ===")
        print(per_class[["model", "n_gt", "AP50", "AP50_95", "recall@0.5", "precision@0.5", "TP", "FP"]].to_string())
        for name in models:
            print(f"\n=== recall by box height / distance ({name}) ===")
            print(ops[name][2][["sum", "count", "recall"]].T.to_string())
            print(ops[name][3][["sum", "count", "recall"]].T.to_string())
            cf = ops[name][4]
            if len(cf):
                print("top confusions:", cf.groupby(["true", "pred"]).size().sort_values(ascending=False).head(6).to_dict())
    print("\noriginal weights unchanged (sha256 verified)")


if __name__ == "__main__":
    main()
