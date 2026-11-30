"""Phase 4: train the multi-task road CNN on the RANDOM-track data only and evaluate it on held-out random test tracks
AND on the real OpenStreetMap roads (never trained on), reported separately.

    python train.py                      # trains lambda_c = 0.5 (weights/mtcnn.pt) and lambda_c = 0 (weights/mtcnn_lc0.pt)
    python train.py --lambda_c 0.5 --out weights/mtcnn.pt

Loss (targets normalised per head by their train std):
  L = l_w*Huber(omega) + l_v*Huber(v_nom) + l_k*GaussianNLL(kappa; log-variance) + l_c*Huber(omega_hat - v_hat*kappa_hat)
Augmentation (GPU): brightness/contrast jitter, small shifts (whole batch, replicate padding), horizontal flip with
omega, kappa negated. AMP, AdamW + cosine LR, batch 256, seeded.
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import config as C
from models.mtcnn import MTCNN

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "results", "phase4")


WINDOW = np.linspace(0.3, 1.3, 21)   # "window" kappa label: mean path curvature over the visible 0.3-1.3 m ahead


def kappa_window(track_name, s):
    from sim.roads import make_road
    tr, _ = make_road(track_name.replace("osm_", "osm:") if track_name.startswith("osm_") else int(track_name))
    return np.mean([tr.lane_curvature(s + d) for d in WINDOW], axis=0).astype(np.float32)


def load_split(split, kappa_label="point"):
    """kappa_label 'point' = the brief's kappa* (path curvature 0.3 m ahead, as saved by data/generate.py);
    'window' = mean path curvature over 0.3-1.3 m ahead, recomputed from the track geometry and the saved s."""
    import pandas as pd
    xs, w, v, k, tracks = [], [], [], [], []
    for f in sorted(glob.glob(os.path.join(ROOT, "data", "cnn", split, "*.npz"))):
        z = np.load(f)
        name = os.path.basename(f)[6:-4]
        xs.append(z["roi"]); w.append(z["omega"]); v.append(z["v_nom"])
        k.append(z["kappa"] if kappa_label == "point" else kappa_window(name, pd.read_csv(f[:-4] + ".csv").s.to_numpy()))
        tracks += [name] * len(z["omega"])
    x = np.concatenate(xs).transpose(0, 3, 1, 2)          # N, 3, 66, 200 uint8 BGR
    return dict(x=torch.from_numpy(np.ascontiguousarray(x)), omega=torch.from_numpy(np.concatenate(w)),
                v=torch.from_numpy(np.concatenate(v)), kappa=torch.from_numpy(np.concatenate(k)), track=np.array(tracks))


def augment(x, omega, kappa, g):
    """x uint8 (B,3,H,W) on GPU -> float 0..255 augmented; returns flipped targets too."""
    B = x.shape[0]
    x = x.float()
    flip = torch.rand(B, device=x.device, generator=g) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(-1), x)
    omega = torch.where(flip, -omega, omega)
    kappa = torch.where(flip, -kappa, kappa)
    c = 1 + (torch.rand(B, 1, 1, 1, device=x.device, generator=g) - 0.5) * 0.5        # contrast 0.75..1.25
    b = (torch.rand(B, 1, 1, 1, device=x.device, generator=g) - 0.5) * 60             # brightness +-30
    x = ((x - 128) * c + 128 + b).clamp(0, 255)
    dx, dy = (torch.randint(-3, 4, (2,), device=x.device, generator=g)).tolist()       # small shift, whole batch
    if dx or dy:
        x = F.pad(x, (3, 3, 3, 3), mode="replicate")[:, :, 3 + dy:3 + dy + C.ROI_H, 3 + dx:3 + dx + C.ROI_W]
    return x, omega, kappa


def losses(out, omega, v, kappa, std, lam):
    hub = lambda a, b, s: F.huber_loss(a / s, b / s, delta=1.0)
    l_w = hub(out["omega"], omega, std["omega"])
    l_v = hub(out["v_nom"], v, std["v"])
    z = (out["kappa"] - kappa) / std["kappa"]
    l_k = (0.5 * (out["logvar"] + z ** 2 * torch.exp(-out["logvar"]))).mean()
    l_c = hub(out["omega"], out["v_nom"] * out["kappa"], std["omega"])
    total = lam["w"] * l_w + lam["v"] * l_v + lam["k"] * l_k + lam["c"] * l_c
    return total, dict(omega=l_w.item(), v=l_v.item(), kappa_nll=l_k.item(), consistency=l_c.item(), total=total.item())


@torch.no_grad()
def predict(model, d, device, bs=1024):
    model.eval()
    outs = {k: [] for k in ("omega", "v_nom", "kappa", "sigma_kappa")}
    for i in range(0, len(d["omega"]), bs):
        o = model(d["x"][i:i + bs].to(device, non_blocking=True))
        for k in outs:
            outs[k].append(o[k].float().cpu())
    return {k: torch.cat(v).numpy() for k, v in outs.items()}


def metrics(p, d):
    w, v, k = d["omega"].numpy(), d["v"].numpy(), d["kappa"].numpy()
    err_k = p["kappa"] - k
    z = err_k / np.maximum(p["sigma_kappa"], 1e-6)
    cover = {f"within_{n}sigma_pct": 100 * float(np.mean(np.abs(z) <= n)) for n in (1, 2)}
    from scipy.stats import spearmanr
    return dict(n=int(len(w)), rmse_omega=float(np.sqrt(np.mean((p["omega"] - w) ** 2))),
                rmse_v_nom=float(np.sqrt(np.mean((p["v_nom"] - v) ** 2))), mae_kappa=float(np.mean(np.abs(err_k))),
                rmse_kappa=float(np.sqrt(np.mean(err_k ** 2))), mean_sigma_kappa=float(np.mean(p["sigma_kappa"])),
                z_std=float(np.std(z)), **cover,
                spearman_sigma_vs_abs_err=float(spearmanr(p["sigma_kappa"], np.abs(err_k)).correlation),
                consistency_resid_mean=float(np.mean(np.abs(p["omega"] - p["v_nom"] * p["kappa"]))),
                baseline_rmse_omega_predict_mean=float(np.std(w)), baseline_mae_kappa_predict_median=float(np.mean(np.abs(k - np.median(k)))))


def latency(model, device):
    x1 = torch.randint(0, 255, (1, 3, C.ROI_H, C.ROI_W), dtype=torch.uint8, device=device)
    model.eval()
    with torch.no_grad():
        for _ in range(50):
            model(x1)
        ts = []
        for _ in range(500):
            torch.cuda.synchronize(); t0 = time.perf_counter(); model(x1); torch.cuda.synchronize()
            ts.append(1000 * (time.perf_counter() - t0))
    mc = MTCNN().eval()
    mc.load_state_dict({k: v.cpu() for k, v in model.state_dict().items()})
    torch.set_num_threads(1)
    with torch.no_grad():
        xc = x1.cpu()
        for _ in range(10):
            mc(xc)
        tc = []
        for _ in range(100):
            t0 = time.perf_counter(); mc(xc); tc.append(1000 * (time.perf_counter() - t0))
    torch.set_num_threads(os.cpu_count())
    return dict(gpu_ms_batch1_median=float(np.median(ts)), gpu_ms_batch1_p99=float(np.percentile(ts, 99)),
                cpu_1thread_ms_median=float(np.median(tc)))


def train(lambda_c, out_path, epochs=20, bs=256, lr=2e-3, seed=0, kappa_label="point"):
    torch.manual_seed(seed); np.random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    dev = "cuda"
    tr, va = load_split("train", kappa_label), load_split("val", kappa_label)
    xf = tr["x"].float() / 255
    mean = xf.mean((0, 2, 3)).tolist(); std_px = xf.std((0, 2, 3)).tolist()
    del xf
    std = dict(omega=float(tr["omega"].std()), v=float(tr["v"].std()), kappa=float(tr["kappa"].std()))
    lam = dict(w=1.0, v=1.0, k=1.0, c=lambda_c)
    model = MTCNN(mean, std_px).to(dev)
    model.kappa_std.fill_(std["kappa"])
    xg = tr["x"].to(dev); wg, vg, kg = tr["omega"].to(dev), tr["v"].to(dev), tr["kappa"].to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * ((len(wg) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1, anneal_strategy="cos")
    scaler = torch.amp.GradScaler("cuda")
    g = torch.Generator(device=dev).manual_seed(seed)
    hist = []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(wg), device=dev, generator=g)
        agg, nb = {}, 0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            x, w, k = augment(xg[idx], wg[idx], kg[idx], g)
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(x)
            out = {kk: vv.float() for kk, vv in out.items()}
            loss, parts = losses(out, w, vg[idx], k, std, lam)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            for kk, vv in parts.items():
                agg[kk] = agg.get(kk, 0) + vv
            nb += 1
        model.eval()
        with torch.no_grad():
            vagg, vn = {}, 0
            for i in range(0, len(va["omega"]), 1024):
                out = model(va["x"][i:i + 1024].to(dev))
                _, parts = losses({kk: vv.float() for kk, vv in out.items()}, va["omega"][i:i + 1024].to(dev),
                                  va["v"][i:i + 1024].to(dev), va["kappa"][i:i + 1024].to(dev), std, lam)
                for kk, vv in parts.items():
                    vagg[kk] = vagg.get(kk, 0) + vv
                vn += 1
        hist.append(dict(epoch=ep + 1, lr=sched.get_last_lr()[0], **{f"train_{k}": v / nb for k, v in agg.items()},
                         **{f"val_{k}": v / vn for k, v in vagg.items()}))
        print(f"  ep {ep + 1:2d}  train {hist[-1]['train_total']:.4f}  val {hist[-1]['val_total']:.4f}  "
              f"(val omega {hist[-1]['val_omega']:.3f} v {hist[-1]['val_v']:.3f} k_nll {hist[-1]['val_kappa_nll']:.3f} "
              f"cons {hist[-1]['val_consistency']:.3f})")
    # post-hoc calibration of sigma_kappa: one temperature T so that the val z-scores have unit std
    p = predict(model, va, dev)
    T = float(np.std((p["kappa"] - va["kappa"].numpy()) / p["sigma_kappa"]))
    model.kappa_std.mul_(T)
    print(f"  sigma_kappa temperature (val): x{T:.2f}")
    torch.save(dict(state_dict=model.state_dict(), lambda_c=lambda_c, kappa_label=kappa_label, sigma_temperature=T, lambdas=lam, target_std=std, pixel_mean=mean,
                    pixel_std=std_px, epochs=epochs, batch=bs, lr=lr, seed=seed, roi=dict(y0=C.ROI_Y0, w=C.ROI_W, h=C.ROI_H),
                    trained_on="random tracks 1000-1029 only (val 1030-1033)", history=hist), out_path)
    return model, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lambda_c", type=float, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--kappa_label", default="point", choices=["point", "window"])
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    runs = [(a.lambda_c, a.out, a.kappa_label)] if a.lambda_c is not None else [
        (0.5, os.path.join(ROOT, "weights", "mtcnn.pt"), "point"), (0.0, os.path.join(ROOT, "weights", "mtcnn_lc0.pt"), "point"),
        (0.0, os.path.join(ROOT, "weights", "mtcnn_kwin.pt"), "window")]
    sets = {lab: (load_split("test", lab), load_split("osm", lab)) for lab in {r[2] for r in runs}}
    report = {}
    for lc, path, lab in runs:
        te, osm = sets[lab]
        print(f"=== training lambda_c = {lc}, kappa label = {lab} -> {path}")
        t0 = time.time()
        model, hist = train(lc, path, epochs=a.epochs, kappa_label=lab)
        res = {"train_time_s": round(time.time() - t0, 1)}
        preds = {}
        for name, d in (("random_test_tracks", te), ("osm_real_roads", osm)):
            p = predict(model, d, "cuda")
            preds[name] = p
            res[name] = metrics(p, d)
            for road in sorted(set(d["track"])) if name == "osm_real_roads" else []:
                m = d["track"] == road
                res[f"osm_{road}"] = metrics({k: v[m] for k, v in p.items()},
                                             {k: (v[m] if k == "track" else v[m]) for k, v in d.items()})
        res["latency"] = latency(model, "cuda")
        tag = f"lc{lc}_{lab}"
        report[tag] = res
        np.savez(os.path.join(OUT, f"preds_{tag}.npz"), **{f"{n}_{k}": v for n, p in preds.items() for k, v in p.items()},
                 **{f"{n}_true_{k}": d[k].numpy() for n, d in (("random_test_tracks", te), ("osm_real_roads", osm))
                    for k in ("omega", "v", "kappa")})
        json.dump(hist, open(os.path.join(OUT, f"history_{tag}.json"), "w"), indent=1)
    json.dump(report, open(os.path.join(OUT, "metrics.json"), "w"), indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
