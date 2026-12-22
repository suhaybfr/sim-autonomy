"""Drawing helpers shared by the evidence video and the live viewer (GT boxes, YOLO boxes, HUD)."""
import math

import cv2
import numpy as np

import config as C

COL = {"speed": (60, 200, 60), "Stop": (60, 60, 230), "Red Light": (40, 40, 255), "Green Light": (80, 220, 80)}
YOLO_COL = (255, 160, 0)


def box_colour(name):
    return COL.get(name, COL["speed"])


def draw(img, labels, hud_lines, dets=None):
    """Return a copy of img with GT boxes (class colour), YOLO detections (orange) and a HUD bar."""
    out = img.copy()
    for lb in labels:
        x0, y0, x1, y1 = lb["box"]
        col = box_colour(lb["name"])
        cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), col, 2)
        txt = f"GT {lb['name']}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        ty = y0 - 4 if y0 > th + 6 else y1 + th + 4
        cv2.rectangle(out, (x0, ty - th - 3), (x0 + tw + 4, ty + 3), (0, 0, 0), -1)
        cv2.putText(out, txt, (x0 + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
    for d in dets or []:
        x0, y0, x1, y1 = map(int, d["box"])
        cv2.rectangle(out, (x0, y0), (x1, y1), YOLO_COL, 1)
        txt = f"YOLO {d['name']} {d['conf']:.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        cv2.rectangle(out, (x0, y1 + 2), (x0 + tw + 4, y1 + th + 8), (0, 0, 0), -1)
        cv2.putText(out, txt, (x0 + 2, y1 + th + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, YOLO_COL, 1, cv2.LINE_AA)
    if hud_lines:
        cv2.rectangle(out, (0, 0), (C.CAM_W, 18 * len(hud_lines) + 6), (0, 0, 0), -1)
        for i, s in enumerate(hud_lines):
            cv2.putText(out, s, (6, 16 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def yolo_detections(model, img, conf=C.YOLO_CONF):
    """Run the real model on a BGR frame -> list of dicts (box xyxy, cls, name, conf)."""
    r = model.predict(img, conf=conf, verbose=False)[0]
    return [dict(box=b.tolist(), cls=int(c), name=r.names[int(c)], conf=float(s))
            for b, c, s in zip(r.boxes.xyxy.cpu(), r.boxes.cls.cpu(), r.boxes.conf.cpu())]


class MapPanel:
    def __init__(self, track, world, tex=None, size=C.CAM_H):
        self.track, self.world, self.size = track, world, size
        if tex is None:
            tex = world.paint_stop_lines(track.render_texture())
        self.k = size / C.ARENA  # px per metre
        base = cv2.resize(tex, (size, size), interpolation=cv2.INTER_AREA)
        self.base = (base * 0.75 + 255 * 0.25).astype(np.uint8)  # lighten so overlays read
        self.trail = []

    def px(self, x, y):
        return int(round(x * self.k)), int(round((C.ARENA - y) * self.k))

    def render(self, x, y, theta, t, v):
        img = self.base.copy()
        self.trail.append((self.px(x, y), v))
        for (p0, _), (p1, v1) in zip(self.trail[-1500:-1], self.trail[-1499:]):
            c = int(np.clip(v1 / C.V_MAX, 0, 1) * 255)
            cv2.line(img, p0, p1, (255, 120 + c // 2, 40), 2, cv2.LINE_AA)
        for o in self.world.objects:
            p = self.px(*o.pos)
            if o.kind == "speed":
                cv2.circle(img, p, 9, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(img, p, 9, (40, 40, 220), 2, cv2.LINE_AA)
                txt = str(o.value)
                (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.3, 1)
                cv2.putText(img, txt, (p[0] - tw // 2, p[1] + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 0), 1, cv2.LINE_AA)
            elif o.kind == "stop":
                cv2.circle(img, p, 8, (40, 40, 220), -1, cv2.LINE_AA)
                cv2.putText(img, "S", (p[0] - 4, p[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
            else:
                col = (40, 40, 255) if o.light_state(t) == "red" else (60, 210, 60)
                cv2.rectangle(img, (p[0] - 6, p[1] - 9), (p[0] + 6, p[1] + 9), (30, 30, 30), -1)
                cv2.circle(img, p, 5, col, -1, cv2.LINE_AA)
        # camera field of view and robot arrow
        cx, cy = self.px(x, y)
        for a in (-math.radians(C.CAM_HFOV_DEG / 2), math.radians(C.CAM_HFOV_DEG / 2)):
            ex, ey = self.px(x + 4 * math.cos(theta + a), y + 4 * math.sin(theta + a))
            cv2.line(img, (cx, cy), (ex, ey), (120, 120, 120), 1, cv2.LINE_AA)
        tip = self.px(x + 0.35 * math.cos(theta), y + 0.35 * math.sin(theta))
        cv2.arrowedLine(img, (cx, cy), tip, (0, 0, 0), 3, cv2.LINE_AA, tipLength=0.4)
        cv2.circle(img, (cx, cy), 5, (0, 200, 255), -1, cv2.LINE_AA)
        label = f"OSM road: {self.track.name} (c) OpenStreetMap contributors" if self.track.name else f"track seed {self.track.seed}"
        cv2.putText(img, f"{label}   t={t:5.1f}s", (8, self.size - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 0, 0), 1, cv2.LINE_AA)
        return img


def kmh(v):
    """Robot speed (m/s) -> km/h-equivalent units used by the signs and the Pi code (v * 120 / v_max)."""
    return v / C.ALPHA_SCALE


def speed_text(v):
    return f"{v:.2f} m/s = {kmh(v):.0f} km/h-eq"


def pwm_text(row):
    """The Pi's original mapping vs the Eq. 9 duty actually applied (left wheel)."""
    v_l = row.get("vL_cmd", 0.0)
    u = C.U_MIN["L"]
    pi_duty = min(1.0, kmh(row.get("v_ref", 0.0)) / C.X_MAX)
    return (f"Pi: duty = speed/120 = {kmh(row.get('v_ref', 0.0)):.0f}/120 = {pi_duty:.2f} | "
            f"Eq.9 L: {u:.2f}+(1-{u:.2f})*{abs(v_l):.2f}/{C.V_MAX:.0f} = {row.get('duty_L', 0.0):.2f}")


PANEL_H = 120


def driver_panel(row, events, w=C.CAM_W):
    """Driver mode: what you asked for, what the car allowed, and why."""
    p = np.full((PANEL_H, w, 3), 24, np.uint8)
    text = lambda s, y, size, colour, x=8: cv2.putText(p, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, colour, 1, cv2.LINE_AA)
    why = {"sign": f"SIGN ({row['reg_text']})", "curvature": "BEND", "vmax": "TOP SPEED", "watchdog": "LOST LINK"}.get(row["active"], "")
    asked = f"YOU {row['user_units']:.0f} km/h-eq ({row['v_user']:.2f} m/s) -> "
    if row["capped"]:
        text(asked + f"CAPPED by {why}", 24, 0.55, (60, 60, 255))
    else:
        text(asked + "OK, within limits", 24, 0.55, (90, 220, 90))
    x0, x1 = 120, w - 20
    at = lambda v: x0 + int((x1 - x0) * min(max(v, 0), 1))
    for y, v, colour, label in ((36, row["v_user"], (230, 140, 40), "you"), (52, row["v_ref"], (90, 220, 90), "commanded"),
                                (68, row["v_act"], (235, 235, 235), "actual")):
        text(label, y + 9, 0.42, (220, 220, 220))
        cv2.rectangle(p, (x0, y), (x1, y + 10), (60, 60, 60), -1)
        cv2.rectangle(p, (x0, y), (at(v), y + 10), colour, -1)
    for v, colour in ((row["v_sign"], (60, 60, 255)), (1.0 if np.isnan(row["v_curv"]) else row["v_curv"], (40, 200, 230))):
        cv2.line(p, (at(v), 32), (at(v), 82), colour, 2)
    text("red = sign limit, yellow = bend limit", 80, 0.34, (170, 170, 170), x1 - 300)
    text(f"actual {speed_text(row['v_act'])}   {pwm_text(row)}", 96, 0.36, (200, 220, 255))
    if events:
        text(f"last event t={events[-1][0]:.1f}s: {events[-1][1]}", 114, 0.42, (200, 200, 120))
    return p
