"""Visual output for the multi-task CNN, drawn onto the camera image (the CNN's counterpart of YOLO's boxes).

Everything drawn is the CNN's own prediction for this frame, projected onto the road with the camera's real geometry:
  * the CNN's input strip (rows ROI_Y0..H, resized to 200x66 for the network)
  * STEERING PATH (blue ribbon): the arc the CNN steers along, curvature omega_hat / v_nom_hat (its pure-pursuit
    curvature; the scaled yaw mode keeps exactly this curvature at any speed)
  * ROAD CURVATURE (aqua dots): the road shape the CNN predicts, an arc of curvature kappa_hat from the robot
Optional (truth=True): the TRUE driving-line centre ahead (white dashes), for comparison only; never used for control.
"""
import math

import cv2
import numpy as np

import config as C

STEER_BGR = (237, 140, 51)     # blue  #338ced
ROAD_BGR = (136, 168, 0)       # aqua  #00a888
TRUTH_BGR = (235, 235, 235)
HALF_W = 0.07                  # ribbon half-width ~ the robot's half track (m)


def arc(k, l):
    """Robot-frame points (x forward, y left) along an arc of curvature k starting at the axle, heading forward."""
    l = np.asarray(l, float)
    if abs(k) < 1e-4:
        return np.stack([l, np.zeros_like(l)], 1)
    return np.stack([np.sin(k * l) / k, (1 - np.cos(k * l)) / k], 1)


class _Geom:
    """The camera's pinhole geometry, identical to sim.camera.Camera.__init__ (same config values)."""
    def __init__(self):
        w, h = C.CAM_W, C.CAM_H
        self.fx = self.fy = (w / 2) / math.tan(math.radians(C.CAM_HFOV_DEG) / 2)
        self.cx, self.cy = (w - 1) / 2, (h - 1) / 2
        phi = math.radians(-C.CAM_PITCH_DEG)
        self.f = np.array([math.cos(phi), 0.0, -math.sin(phi)])
        self.r = np.array([0.0, -1.0, 0.0])
        self.d = np.array([-math.sin(phi), 0.0, -math.cos(phi)])
        self.x_off, self.height = C.CAM_X_OFFSET, C.CAM_HEIGHT


GEOM = _Geom()


def project_robot(pts, cam=GEOM):
    """Robot-frame ground points (N, 2) -> pixels (N, 2), visible mask (in front of the camera, on the ground)."""
    pts = np.asarray(pts, float)
    rel = np.stack([pts[:, 0] - cam.x_off, pts[:, 1], np.full(len(pts), -cam.height)], 1)
    zc = rel @ cam.f
    zs = np.where(zc > 1e-3, zc, 1e-3)
    uv = np.stack([cam.cx + cam.fx * (rel @ cam.r) / zs, cam.cy + cam.fy * (rel @ cam.d) / zs], 1)
    return uv, zc > 0.05


def world_to_robot(P, x, y, theta):
    c, s = math.cos(theta), math.sin(theta)
    dx, dy = P[:, 0] - x, P[:, 1] - y
    return np.stack([c * dx + s * dy, -s * dx + c * dy], 1)


def _tag(img, text, org, col):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
    x, y = int(org[0]), int(org[1])
    x = min(max(x, 2), img.shape[1] - tw - 6)
    y = min(max(y, th + 4), img.shape[0] - 4)
    cv2.rectangle(img, (x - 2, y - th - 4), (x + tw + 3, y + 4), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)


def draw_cnn(img, row, track=None, truth=False, l_max=2.2, labels=True):
    """Return a copy of img with the CNN's predictions drawn on the road. row needs omega_hat, v_nom_hat, kappa_hat."""
    out = img.copy()
    if row.get("omega_hat") is None or row.get("kappa_hat") is None:
        return out
    H, W = out.shape[:2]
    # CNN input strip
    y0 = C.ROI_Y0
    if labels:
        for xx in range(0, W, 14):
            cv2.line(out, (xx, y0), (min(xx + 7, W - 1), y0), (200, 200, 200), 1)
        _tag(out, f"CNN input: rows {y0}-{H} -> {C.ROI_W}x{C.ROI_H}", (W, y0 + 16), (220, 220, 220))

    l = np.linspace(0.0, l_max, 60)
    k_steer = float(row["omega_hat"]) / max(float(row["v_nom_hat"]), 0.05)
    k_road = float(row["kappa_hat"])

    if truth and track is not None:   # true driving line ahead, for comparison only
        s = float(row["s"])
        ss = s + np.linspace(0.0, l_max + 0.3, 50)
        if not track.periodic:
            ss = np.clip(ss, 0, track.length)
        P = np.asarray(track.drive_point(ss))
        uv, ok = project_robot(world_to_robot(P, row["x"], row["y"], row["theta"]))
        for i in range(0, len(uv) - 1, 2):
            if ok[i] and ok[i + 1]:
                cv2.line(out, tuple(np.round(uv[i]).astype(int)), tuple(np.round(uv[i + 1]).astype(int)), TRUTH_BGR, 2, cv2.LINE_AA)

    # steering ribbon (filled, translucent) + edges
    c = arc(k_steer, l)
    hd = k_steer * l                                     # heading along the arc
    nrm = np.stack([-np.sin(hd), np.cos(hd)], 1)
    left, right = c + HALF_W * nrm, c - HALF_W * nrm
    uvl, okl = project_robot(left)
    uvr, okr = project_robot(right)
    ok = okl & okr
    if ok.sum() >= 2:
        poly = np.concatenate([uvl[ok], uvr[ok][::-1]]).round().astype(np.int32)
        layer = out.copy()
        cv2.fillPoly(layer, [poly], STEER_BGR, cv2.LINE_AA)
        cv2.addWeighted(layer, 0.35, out, 0.65, 0, out)
        cv2.polylines(out, [uvl[ok].round().astype(np.int32)], False, STEER_BGR, 2, cv2.LINE_AA)
        cv2.polylines(out, [uvr[ok].round().astype(np.int32)], False, STEER_BGR, 2, cv2.LINE_AA)
        far = uvl[ok][-1]
        r_txt = "straight" if abs(k_steer) < 0.05 else f"{'left' if k_steer > 0 else 'right'} R {1 / abs(k_steer):.1f} m"
        if labels:
            _tag(out, f"CNN steer: w^ {row['omega_hat']:+.2f} rad/s ({r_txt})", (far[0] - 40, far[1] - 12), STEER_BGR)

    # road curvature: dotted arc
    rc = arc(k_road, l)
    uv, okr = project_robot(rc)
    for i in range(0, len(uv), 2):
        if okr[i] and 0 <= uv[i, 0] < W and 0 <= uv[i, 1] < H:
            cv2.circle(out, tuple(np.round(uv[i]).astype(int)), 3, ROAD_BGR, -1, cv2.LINE_AA)
    sig = row.get("sigma_kappa")
    if not labels:
        return out
    _tag(out, f"CNN road curvature k^ {k_road:+.2f} /m" + (f" (sigma {sig:.2f})" if sig is not None else "")
         + f"   v_nom^ {row['v_nom_hat']:.2f} m/s", (6, H - 10), ROAD_BGR)
    if truth and track is not None:
        _tag(out, "white dashes = TRUE lane centre (comparison only)", (6, H - 32), TRUTH_BGR)
    return out
