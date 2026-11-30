"""Step (c): fine-tune a COPY of weights/yolo_signs.pt on sim TRAIN frames + REAL dataset TRAIN images (mixed), validate on
sim val + real valid, and compare original / sim-only / mixed on BOTH held-out test sets (sim test tracks with eval crops,
real dataset test split). Recall by box height and distance at the controller's operating point (conf 0.5) as well.

    python data/yolo_finetune_mixed.py            # train + evaluate
    python data/yolo_finetune_mixed.py --eval_only

The real dataset is copied into data/real (read-only source; ultralytics writes label caches next to the labels).
Output: weights/yolo_signs_mix.pt, results/phase3/yolo_mixed_*.csv/png. The original weights' sha256 is verified.
"""
import argparse
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pandas as pd

import config as C
from data import yolo_check as Y

REAL = os.path.join(ROOT, "data", "real")
W_MIX = os.path.join(ROOT, "weights", "yolo_signs_mix.pt")
EPOCHS = 30


def make_real_trainval():
    for split in ("train", "valid"):
        for k in ("images", "labels"):
            dst = os.path.join(REAL, k, split)
            if not os.path.isdir(dst):
                shutil.copytree(os.path.join(Y.REAL_DS, split, k), dst)


def mixed_yaml():
    path = os.path.join(ROOT, "data", "mixed.yaml")
    sim = os.path.join(Y.DATA, "images")
    with open(path, "w") as f:
        f.write(f"train:\n  - {sim}/train\n  - {REAL}/images/train\nval:\n  - {sim}/val\n  - {REAL}/images/valid\n"
                f"nc: {len(C.CLASS_NAMES)}\nnames:\n" + "".join(f"  {k}: {v}\n" for k, v in C.CLASS_NAMES.items()))
    return path


def train(data_yaml):
    from ultralytics import YOLO
    tmp = os.path.join(Y.RUNS, "yolo_signs_copy_mix.pt")
    shutil.copy(Y.W_ORIG, tmp)
    YOLO(tmp, task="detect").train(data=data_yaml, epochs=EPOCHS, imgsz=640, batch=16, device=0, workers=8, seed=0,
                                   deterministic=True, fliplr=0.0, project=os.path.join(Y.RUNS, "yolo_ft"), name="mixed",
                                   exist_ok=True, plots=True, verbose=False)
    shutil.copy(os.path.join(Y.RUNS, "yolo_ft", "mixed", "weights", "best.pt"), W_MIX)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_only", action="store_true")
    a = ap.parse_args()
    os.makedirs(Y.OUT, exist_ok=True)
    h0 = Y.sha256(Y.W_ORIG)
    make_real_trainval()
    real_yaml = Y.make_real_copy()
    if not a.eval_only:
        train(mixed_yaml())
    models = {"original": Y.W_ORIG, "fine-tuned (sim)": Y.W_SIM, "fine-tuned (sim+real)": W_MIX}
    sim_yaml = os.path.join(Y.DATA, "data.yaml")
    rows, ops, pcs = [], {}, {}
    for name, w in models.items():
        tag = {"original": "orig", "fine-tuned (sim)": "ft", "fine-tuned (sim+real)": "mix"}[name]
        o_sim, pcs[name] = Y.ultra_val(w, sim_yaml, "test", f"{tag}_sim_test_c")
        o_real, _ = Y.ultra_val(w, real_yaml, "test", f"{tag}_real_test_c")
        ops[name] = Y.operating_point(w, tag=f"{tag}_c")
        rows.append(dict(model=name, sim_mAP50=o_sim["mAP50"], sim_mAP50_95=o_sim["mAP50_95"],
                         sim_recall_at_0_5=ops[name][0]["recall"], sim_precision_at_0_5=ops[name][0]["precision"],
                         real_mAP50=o_real["mAP50"], real_mAP50_95=o_real["mAP50_95"], real_P=o_real["P"], real_R=o_real["R"]))
    assert Y.sha256(Y.W_ORIG) == h0, "original weights changed!"
    overall = pd.DataFrame(rows)
    overall.to_csv(os.path.join(Y.OUT, "yolo_mixed_overall.csv"), index=False)
    for key, idx in (("by_size", 2), ("by_dist", 3)):
        pd.concat({n: ops[n][idx] for n in models}, axis=1).to_csv(os.path.join(Y.OUT, f"yolo_mixed_recall_{key}.csv"))
    per = pd.concat([pcs[n].assign(model=n) for n in models])
    per.to_csv(os.path.join(Y.OUT, "yolo_mixed_per_class.csv"), index=False)
    Y.plot_breakdowns({n: dict(by_size=ops[n][2], by_dist=ops[n][3]) for n in models},
                      os.path.join(Y.OUT, "yolo_mixed_recall_breakdown.png"))
    Y.plot_per_class(pcs, os.path.join(Y.OUT, "yolo_mixed_per_class_ap50.png"))
    with pd.option_context("display.width", 250, "display.precision", 3):
        print(overall.to_string(index=False))
        for n in models:
            print(f"--- {n}: recall by height / distance")
            print(ops[n][2][["recall"]].T.to_string())
            print(ops[n][3][["recall"]].T.to_string())
    print("original weights unchanged (sha256 verified)")


if __name__ == "__main__":
    main()
