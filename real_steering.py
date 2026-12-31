"""Steering angle on REAL road video: the same CNN as in the simulator, further trained on real dashcam pictures.

    python real_steering.py train      # about a minute on the GPU -> weights/steer_real.pt + results/real_steering/metrics.json
    python steering_demo.py            # the demo: runs the network live on the clip in the browser
    python real_steering.py video      # the clip with predictions, saved -> results/real_steering/steering_demo.mp4 (predicted vs the driver's real angle)

Data: github.com/SullyChen/driving-datasets, "Dataset 1" (MIT licence), Rancho Palos Verdes, California. Every picture has the angle
of the real steering wheel in degrees (+ = right). The demo clip (pictures 19150-21249) and 900 pictures on either side of it are
never used for training or for choosing anything. Only for research and demonstration, never to steer a real car.
"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

from models.mtcnn import DEVICE, load

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA, OUT = os.path.join(ROOT, "data", "real_road"), os.path.join(ROOT, "results", "real_steering")
WEIGHTS = os.path.join(ROOT, "weights", "steer_real.pt")
CLIP, GAP, VAL = range(19150, 21250), 900, range(30000, 34000)
TOP, BOTTOM = 105, 238                         # rows of the 256-row picture: from just above the horizon to the car's bonnet
MAX_DEG = 90.0                                 # sharper than this is a junction or parking, not a bend


def roi(picture):
    return cv2.resize(picture[TOP:BOTTOM], (200, 66), interpolation=cv2.INTER_AREA)


def read(numbers):
    def one(k):
        return cv2.imread(os.path.join(DATA, "frames", f"{k}.jpg"))
    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(one, numbers))


def angles():
    with open(os.path.join(DATA, "angles.txt")) as f:
        return np.array([float(line.split()[1]) for line in f])


def predict(model, rois):
    """Steering wheel angle in degrees, + = right. The network's own 'omega' output, in units of MAX_DEG / 3 (OMEGA_MAX = 3)."""
    x = torch.from_numpy(np.stack(rois)).permute(0, 3, 1, 2)
    with torch.no_grad():
        return np.concatenate([(model(x[i:i + 256].to(DEVICE))["omega"] * MAX_DEG / 3).cpu().numpy() for i in range(0, len(x), 256)])


def scores(predicted, real):
    error = predicted - real
    bends = np.abs(real) >= 8
    return dict(pictures=len(real), match=round(float(np.corrcoef(predicted, real)[0, 1]), 3),
                mean_error_deg=round(float(np.abs(error).mean()), 2),
                always_straight_error_deg=round(float(np.abs(real).mean()), 2),
                right_direction_in_bends_pct=round(100 * float((np.sign(predicted) == np.sign(real))[bends].mean()), 1))


def train(epochs=60):
    angle = angles()
    have = sorted(int(f[:-4]) for f in os.listdir(os.path.join(DATA, "frames")))
    usable = [k for k in have if not CLIP.start - GAP <= k < CLIP.stop + GAP and abs(angle[k]) <= MAX_DEG]
    val = [k for k in usable if k in VAL]
    tr = [k for k in usable if not VAL.start - GAP <= k < VAL.stop + GAP]
    x = torch.from_numpy(np.stack([roi(p) for p in read(tr)])).permute(0, 3, 1, 2).to(DEVICE)
    y = torch.tensor(angle[tr], dtype=torch.float32, device=DEVICE)
    val_rois = [roi(p) for p in read(val)]
    print(f"train {len(tr)}, validation {len(val)}, demo clip kept out")
    torch.manual_seed(0)
    model, _ = load(os.path.join(ROOT, "weights", "mtcnn_kwin.pt"))        # start from the simulator's network
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    steps = epochs * (len(tr) // 64)
    plan = torch.optim.lr_scheduler.OneCycleLR(optimiser, 2e-3, total_steps=steps)
    bend_weight = 1 + y.abs().clamp(max=40) / 10                            # most of the drive is nearly straight
    best = (1e9, None, None)
    for epoch in range(epochs):
        model.train()
        order = torch.multinomial(bend_weight, len(tr), replacement=True)
        for i in range(len(tr) // 64):
            pick = order[64 * i:64 * i + 64]
            a, b = x[pick].float(), y[pick].clone()
            flip = torch.rand(len(pick), device=DEVICE) < 0.5               # mirrored road = opposite steering
            a[flip], b[flip] = a[flip].flip(-1), -b[flip]
            n = (len(pick), 1, 1, 1)
            a = (a - 128) * (0.6 + 0.8 * torch.rand(n, device=DEVICE)) + 128 + 60 * (torch.rand(n, device=DEVICE) - 0.5)
            loss = torch.nn.functional.smooth_l1_loss(model(a.clamp(0, 255))["omega"] * MAX_DEG / 3, b, beta=4.0)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            plan.step()
        model.eval()
        s = scores(predict(model, val_rois), angle[val])
        if s["mean_error_deg"] < best[0]:
            best = (s["mean_error_deg"], {k: v.cpu().clone() for k, v in model.state_dict().items()}, s | dict(epoch=epoch))
        if epoch % 10 == 9:
            print(epoch + 1, s)
    torch.save(dict(state_dict=best[1], validation=best[2]), WEIGHTS)
    model.load_state_dict(best[1])
    report = dict(validation=best[2], demo_clip=scores(predict(model, [roi(p) for p in read(CLIP)]), angle[CLIP.start:CLIP.stop]))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "metrics.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))


# ---------------------------------------------------------------- the demo picture
BLUE, GREEN, INK, SOFT = (237, 140, 51), (90, 190, 60), (245, 245, 245), (170, 165, 160)      # BGR
FONT = cv2.FONT_HERSHEY_SIMPLEX


# Camera geometry, measured from the yellow lane line in the clip: straight road ends at row 137, column 229.5, and the line bends by
# 35 / (rows below 137) pixels per degree of steering. That fits a 1.17 m high camera (3.6 m lanes) and the typical car below.
HORIZON, CENTRE, FOCAL, CAM_HEIGHT = 137.0, 229.5, 376.0, 1.17
BEND_PER_DEG = np.radians(1) / (15.3 * 2.7)     # 1/m per degree at the steering wheel: steering ratio 15.3, wheelbase 2.7 m
AHEAD = np.linspace(3.8, 35, 60)               # metres


def path_on_road(degrees, half_width, scale):
    """The strip of road a car covers if it holds this steering angle, as a polygon in pixels of the enlarged picture."""
    middle = degrees * BEND_PER_DEG * AHEAD ** 2 / 2
    y = HORIZON + FOCAL * CAM_HEIGHT / AHEAD
    left, right = (np.stack([CENTRE + FOCAL * (middle + side) / AHEAD, y], 1) for side in (-half_width, half_width))
    return np.round(np.concatenate([left, right[::-1]]) * scale).astype(np.int32)


def draw_paths(picture, predicted, real, scale=2):
    """Blue: where the network would steer. Green: where the real driver steered."""
    img = cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    ribbon, tint = path_on_road(predicted, 0.75, scale), img.copy()
    cv2.fillPoly(tint, [ribbon], BLUE, cv2.LINE_AA)
    img = cv2.addWeighted(tint, 0.6, img, 0.4, 0)
    cv2.polylines(img, [ribbon], True, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.fillPoly(img, [path_on_road(real, 0.13, scale)], GREEN, cv2.LINE_AA)
    return img


def text(img, words, at, size=0.6, colour=INK, bold=1):
    cv2.putText(img, words, at, FONT, size, colour, bold, cv2.LINE_AA)


def wheel(img, centre, degrees, colour, title):
    """A steering wheel turned by the true number of degrees (+ = right)."""
    x, y = centre
    text(img, title, (x - 135, y - 98), 0.62, INK, 2)
    cv2.circle(img, centre, 66, colour, 9, cv2.LINE_AA)
    for spoke in (0, 90, 180):
        a = np.radians(degrees + spoke)
        cv2.line(img, centre, (int(x + 62 * np.cos(a)), int(y + 62 * np.sin(a))), colour, 7, cv2.LINE_AA)
    side = "straight" if abs(degrees) < 2 else "right" if degrees > 0 else "left"
    text(img, f"{abs(degrees):.0f} deg {side}", (x - 60, y + 106), 0.75, colour, 2)


def chart(img, box, predicted, real, seconds=8, top=35, fps=30):
    """The last few seconds of both angles, newest on the right."""
    x0, y0, w, h = box
    mid, n = y0 + h // 2, seconds * fps
    cv2.line(img, (x0, mid), (x0 + w, mid), (90, 85, 80), 1)
    text(img, "right", (x0 - 58, y0 + 14), 0.5, SOFT)
    text(img, "left", (x0 - 58, y0 + h - 4), 0.5, SOFT)
    for values, colour in ((real, GREEN), (predicted, BLUE)):
        v = np.clip(np.asarray(values[-n:]), -top, top)
        px = x0 + w - (len(v) - 1 - np.arange(len(v))) * w / n
        cv2.polylines(img, [np.stack([px, mid - v / top * h / 2], 1).astype(np.int32)], False, colour, 2, cv2.LINE_AA)


def compose(picture, predicted, real, fps):
    img = np.full((720, 1280, 3), (38, 32, 28), np.uint8)
    img[:540, :960] = cv2.resize(draw_paths(picture, predicted[-1], real[-1]), (960, 540), interpolation=cv2.INTER_AREA)
    wheel(img, (1120, 145), predicted[-1], BLUE, "Network's prediction")
    wheel(img, (1120, 415), real[-1], GREEN, "Real driver")
    chart(img, (80, 560, 1000, 130), predicted, real, fps=fps)
    text(img, "Network", (1105, 600), 0.6, BLUE, 2)
    text(img, "Real driver", (1105, 630), 0.6, GREEN, 2)
    text(img, "last 8 seconds", (1105, 660), 0.5, SOFT)
    text(img, "Video: S. Chen, driving-datasets (MIT). Pictures never used in training.", (80, 712), 0.45, SOFT)
    return img


def steps():
    """Yields (picture, predictions so far, real angles so far); the network runs on each picture as it comes."""
    model, _ = load(WEIGHTS)
    angle, predicted, real = angles(), [], []
    for k in CLIP:
        picture = cv2.imread(os.path.join(DATA, "frames", f"{k}.jpg"))
        predicted.append(float(predict(model, [roi(picture)])[0]))
        real.append(float(angle[k]))
        yield picture, predicted, real


def video(fps=30):
    from sim.video import to_h264
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "steering_demo.mp4")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 720))
    for step in steps():
        out.write(compose(*step, fps))
    out.release()
    to_h264(path)
    print("saved", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["train", "video"])
    {"train": train, "video": video}[ap.parse_args().what]()
