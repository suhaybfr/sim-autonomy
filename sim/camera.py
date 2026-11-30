"""Pinhole camera renderer: textured ground via cv2.remap + sign/light crops via cv2.warpPerspective.

Robot frame: X forward, Y left, Z up. The camera sits CAM_X_OFFSET ahead of the robot centre, CAM_HEIGHT above the
floor, pitched down by -CAM_PITCH_DEG, with no roll. Image: u right, v down.

render() returns the BGR frame and automatic ground-truth labels (the model's exact class IDs) for every sign or
light face that is front-facing, at least MIN_VIS_FRAC visible (truncation + occlusion) and at least MIN_LABEL_H px tall.
"""
import math
from dataclasses import dataclass

import cv2
import numpy as np

import config as C
from sim.signs import SignBank, kind_of
from sim.track import Track
from sim.world import World

FILL_FRAC = {"speed": math.pi / 4, "stop": 2 * (math.sqrt(2) - 1), "light": 1.0}
MIN_VIS_FRAC = 0.5
MIN_LABEL_H = 10          # px
MIN_FACING_COS = 0.26     # faces seen more obliquely than ~75 deg are not labelled
MAX_DRAW_DIST = 9.0       # m
POST_W = 0.02             # m
WALL_TOP, WALL_BOTTOM = np.array((214, 208, 200), np.float32), np.array((168, 165, 160), np.float32)


PANO_W, PANO_H, PANO_TOP, PANO_BOT = 3600, 420, 34.0, -4.0     # 0.1 deg/px; elevation range of the panorama (deg)
TREE_DRAW_DIST = 7.0


def make_panorama(seed=0):
    """World-fixed 360 deg backdrop: sky gradient + soft clouds + three layers of rolling green hills (ghat-like)."""
    rng = np.random.default_rng([seed, 31])
    e = PANO_TOP - (np.arange(PANO_H) + 0.5) / PANO_H * (PANO_TOP - PANO_BOT)          # elevation of each row
    phi = np.arange(PANO_W) / PANO_W * 2 * np.pi
    a = np.clip(e / PANO_TOP, 0, 1)[:, None, None]
    img = (np.array((238, 228, 214), np.float32) * (1 - a) + np.array((214, 168, 112), np.float32) * a) * np.ones((1, PANO_W, 1), np.float32)
    for _ in range(14):                                                                 # clouds
        cx, cy = rng.uniform(0, PANO_W), rng.uniform(0.08, 0.45) * PANO_H
        ax_, ay = rng.uniform(80, 260), rng.uniform(10, 26)
        yy, xx = np.ogrid[:PANO_H, :PANO_W]
        dx = np.minimum(np.abs(xx - cx), PANO_W - np.abs(xx - cx))
        m = np.exp(-((dx / ax_) ** 2 + ((yy - cy) / ay) ** 2) * 2.5)[..., None]
        img = img * (1 - 0.55 * m) + 250 * 0.55 * m
    layers = [(9.0, 3.0, (150, 160, 140)), (6.0, 3.5, (95, 130, 95)), (3.0, 2.5, (55, 105, 65))]   # far -> near
    for base, amp, colour in layers:
        h = np.full(PANO_W, base)
        for k in (2, 3, 5, 7, 11, 17):
            h += amp / k ** 0.6 * np.sin(k * phi + rng.uniform(0, 2 * np.pi))
        hill = e[:, None] < h[None, :]
        shade = np.clip((h[None, :] - e[:, None]) / 6.0, 0, 1)[..., None]
        col = np.array(colour, np.float32) * (1 - 0.25 * shade) + rng.normal(0, 3, (PANO_H, PANO_W, 1)).astype(np.float32)
        img = np.where(hill[..., None], col, img)
    ground = e < 0
    img[ground] = img[ground] * 0.5 + np.array((70, 120, 85), np.float32) * 0.5          # distant haze-green ground
    return np.clip(img, 0, 255).astype(np.uint8)


def make_tree_sprites(n=12, seed=0, h=192):
    """Procedural BGRA tree/shrub sprites (broadleaf and conifer); purely scenery."""
    rng = np.random.default_rng([seed, 41])
    out = []
    for i in range(n):
        w = int(h * rng.uniform(0.55, 0.85))
        s4 = 4
        img = np.zeros((h * s4, w * s4, 3), np.float32)
        a = np.zeros((h * s4, w * s4), np.uint8)
        H, W = h * s4, w * s4
        tw = int(W * rng.uniform(0.08, 0.14))
        trunk_h = int(H * rng.uniform(0.25, 0.4))
        cv2.rectangle(img, (W // 2 - tw // 2, H - trunk_h), (W // 2 + tw // 2, H), (40, 60, 85), -1)
        cv2.rectangle(a, (W // 2 - tw // 2, H - trunk_h), (W // 2 + tw // 2, H), 255, -1)
        green = np.array((rng.uniform(35, 60), rng.uniform(95, 140), rng.uniform(40, 70)))
        if i % 3 == 2:   # conifer
            for k in range(4):
                y0 = int(H * (0.05 + 0.17 * k)); y1 = int(H - trunk_h * 0.6 - (3 - k) * H * 0.02)
                half = int(W * (0.22 + 0.08 * k))
                pts = np.array([[W // 2, y0], [W // 2 - half, min(y1, y0 + int(H * 0.35))], [W // 2 + half, min(y1, y0 + int(H * 0.35))]])
                cv2.fillConvexPoly(img, pts, tuple(float(c) * (0.8 + 0.06 * k) for c in green))
                cv2.fillConvexPoly(a, pts, 255)
        else:            # broadleaf: union of blobs
            for _ in range(rng.integers(7, 13)):
                r = int(W * rng.uniform(0.18, 0.32))
                c = (int(W / 2 + rng.normal(0, W * 0.15)), int(H * rng.uniform(0.18, 0.6)))
                shade = rng.uniform(0.7, 1.15)
                cv2.circle(img, c, r, tuple(float(v) * shade for v in green), -1)
                cv2.circle(a, c, r, 255, -1)
        img += rng.normal(0, 10, img.shape[:2])[..., None]
        img = cv2.resize(np.clip(img, 0, 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA)
        a = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)
        out.append(np.dstack([img, a]))
    return out


TREE_SPRITES = None
_TREE_PYR = {}


class Camera:
    def __init__(self, track: Track, world: World, bank: SignBank, w=C.CAM_W, h=C.CAM_H, hfov_deg=C.CAM_HFOV_DEG,
                 height=C.CAM_HEIGHT, pitch_deg=C.CAM_PITCH_DEG, x_off=C.CAM_X_OFFSET, res=C.TEX_RES):
        self.track, self.world, self.bank = track, world, bank
        self.W, self.H, self.height, self.x_off, self.res = w, h, height, x_off, res
        self.fx = self.fy = (w / 2) / math.tan(math.radians(hfov_deg) / 2)
        self.cx, self.cy = (w - 1) / 2, (h - 1) / 2
        phi = math.radians(-pitch_deg)  # downward pitch, positive
        self.f = np.array([math.cos(phi), 0.0, -math.sin(phi)])   # optical axis
        self.r = np.array([0.0, -1.0, 0.0])                        # image right
        self.d = np.array([-math.sin(phi), 0.0, -math.cos(phi)])  # image down

        # ---- per-pixel ground intersection (robot frame), precomputed once
        self.v_h = int(math.ceil(self.cy - self.fy * math.tan(phi) + 1e-6))  # first row that sees the floor
        u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(self.v_h, h, dtype=np.float64))
        ray = (self.f[None, None] + ((u - self.cx) / self.fx)[..., None] * self.r
               + ((v - self.cy) / self.fy)[..., None] * self.d)
        t = height / np.maximum(-ray[..., 2], 1e-9)
        self.gx = (x_off + t * ray[..., 0]).astype(np.float32)
        self.gy = (t * ray[..., 1]).astype(np.float32)

        # ---- mip level per row (texel footprint), grouped into contiguous bands
        mid = w // 2
        fh = t[:, mid] / self.fx                   # metres per pixel horizontally
        fv = np.abs(np.gradient(self.gx[:, mid]))
        lvl = np.clip(np.floor(np.log2(np.sqrt(fh * fv) / res + 1e-9)), 0, 5).astype(int)
        self.bands = []
        r0 = 0
        for i in range(1, len(lvl) + 1):
            if i == len(lvl) or lvl[i] != lvl[r0]:
                self.bands.append((r0, i, int(lvl[r0])))
                r0 = i

        # ---- texture pyramid, grass beyond the arena, and the 360 deg panorama backdrop
        tex = world.paint_stop_lines(track.render_texture(res))
        self.pyr = [tex]
        for _ in range(5):
            self.pyr.append(cv2.pyrDown(self.pyr[-1]))
        from sim.track import grass_texture
        self.grass_pyr = [grass_texture(400, np.random.default_rng([track.seed, 9])).astype(np.uint8)]   # 2 m tile
        for _ in range(5):
            self.grass_pyr.append(cv2.pyrDown(self.grass_pyr[-1]))
        self.pano = make_panorama(track.seed)
        uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        rays = (self.f[None, None] + ((uu - self.cx) / self.fx)[..., None] * self.r + ((vv - self.cy) / self.fy)[..., None] * self.d)
        self.az = np.arctan2(rays[..., 1], rays[..., 0]).astype(np.float32)                 # + = left of the camera
        elev = np.degrees(np.arcsin(rays[..., 2] / np.linalg.norm(rays, axis=-1)))
        self.pano_y = ((PANO_TOP - elev) / (PANO_TOP - PANO_BOT) * PANO_H - 0.5).astype(np.float32)
        self.wall = None
        global TREE_SPRITES
        if TREE_SPRITES is None:
            TREE_SPRITES = make_tree_sprites()

        self.repick_crops(0)

    def repick_crops(self, key: int):
        """Deterministic crop choice per (world seed, object, class, key); lights get one red and one green crop.
        Data generation calls this with a new key per driving segment for more crop diversity."""
        self.crop_idx = {}
        for o in self.world.objects:
            names = ["Red Light", "Green Light"] if o.kind == "light" else [o.class_name(0)]
            for n in names:
                self.crop_idx[(o.oid, n)] = self.bank.pick(n, [self.world.seed, o.oid, C.NAME_TO_ID[n], 7, key])

    # ------------------------------------------------------------------ geometry
    def cam_pose(self, x, y, theta):
        return np.array([x + self.x_off * math.cos(theta), y + self.x_off * math.sin(theta), self.height])

    def project(self, P, x, y, theta):
        """World points (N, 3) -> pixel coords (N, 2) and depth along the optical axis (N,)."""
        c, s = math.cos(theta), math.sin(theta)
        dx, dy = P[:, 0] - x, P[:, 1] - y
        rel = np.stack([c * dx + s * dy - self.x_off, -s * dx + c * dy, P[:, 2] - self.height], 1)
        zc = rel @ self.f
        uv = np.stack([self.cx + self.fx * (rel @ self.r) / zc, self.cy + self.fy * (rel @ self.d) / zc], 1)
        return uv, zc

    def _face_corners(self, o, aspect):
        h = o.face_h
        w = h * aspect
        n = np.array([math.cos(o.face_yaw), math.sin(o.face_yaw)])
        right = np.array([-n[1], n[0]])  # viewer's right when looking at the face
        zc = o.post_h + h / 2
        c = np.array([o.pos[0], o.pos[1], zc])
        R, U = np.r_[right, 0.0], np.array([0.0, 0.0, 1.0])
        return np.stack([c - R * w / 2 + U * h / 2, c + R * w / 2 + U * h / 2,
                         c + R * w / 2 - U * h / 2, c - R * w / 2 - U * h / 2]), n, right

    def _draw_tree(self, tr_, img, idbuf, cam, x, y, theta):
        spr = TREE_SPRITES[tr_["sprite"] % len(TREE_SPRITES)]
        h_m = tr_["h"]
        w_m = h_m * spr.shape[1] / spr.shape[0]
        to_cam = np.array([cam[0] - tr_["x"], cam[1] - tr_["y"]])
        to_cam /= np.linalg.norm(to_cam) + 1e-9
        right = np.array([to_cam[1], -to_cam[0]])          # billboard faces the camera
        c = np.array([tr_["x"], tr_["y"]])
        P = np.array([[*(c - right * w_m / 2), h_m], [*(c + right * w_m / 2), h_m], [*(c + right * w_m / 2), 0.0],
                      [*(c - right * w_m / 2), 0.0]])
        uv, z = self.project(P, x, y, theta)
        if np.any(z < 0.05) or uv[:, 0].max() < 0 or uv[:, 0].min() >= self.W or uv[:, 1].max() < 0 or uv[:, 1].min() >= self.H:
            return
        x0, y0 = max(0, int(math.floor(uv[:, 0].min()))), max(0, int(math.floor(uv[:, 1].min())))
        x1, y1 = min(self.W, int(math.ceil(uv[:, 0].max())) + 1), min(self.H, int(math.ceil(uv[:, 1].max())) + 1)
        if x1 <= x0 or y1 <= y0:
            return
        hs, ws = spr.shape[:2]
        level = 0
        while hs / 2 ** (level + 1) >= 2 * max(uv[3, 1] - uv[0, 1], 1) and hs / 2 ** (level + 1) >= 8:
            level += 1
        key = (tr_["sprite"] % len(TREE_SPRITES), level)
        src = _TREE_PYR.get(key)
        if src is None:
            src = spr
            for _ in range(level):
                src = cv2.pyrDown(src)
            _TREE_PYR[key] = src
        hs, ws = src.shape[:2]
        Hm = cv2.getPerspectiveTransform(np.float32([[-0.5, -0.5], [ws - 0.5, -0.5], [ws - 0.5, hs - 0.5], [-0.5, hs - 0.5]]),
                                         np.float32(uv - [x0, y0]))
        warped = cv2.warpPerspective(src, Hm, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                     borderValue=(0, 0, 0, 0))
        alpha = warped[..., 3:4].astype(np.float32) / 255.0
        roi = img[y0:y1, x0:x1]
        roi[:] = (roi * (1 - alpha) + warped[..., :3].astype(np.float32) * alpha).astype(np.uint8)
        idbuf[y0:y1, x0:x1][alpha[..., 0] > 0.5] = -3      # occluder, never labelled

    # ------------------------------------------------------------------ rendering
    def render_ground(self, x, y, theta):
        c, s = math.cos(theta), math.sin(theta)
        wx = x + c * self.gx - s * self.gy
        wy = y + s * self.gx + c * self.gy
        U = wx / self.res - 0.5
        V = (C.ARENA - wy) / self.res - 0.5
        px = (np.mod(theta + self.az, 2 * np.pi) * (PANO_W / (2 * np.pi)) - 0.5).astype(np.float32)
        img = cv2.remap(self.pano, px, self.pano_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        g = img[self.v_h:]
        far = np.hypot(self.gx, self.gy) > 40.0                                               # beyond: panorama haze
        outside = ((wx < 0) | (wx > C.ARENA) | (wy < 0) | (wy > C.ARENA)) & ~far
        tile = 400 * self.res
        gu = np.mod(wx, tile) / self.res - 0.5
        gv = np.mod(-wy, tile) / self.res - 0.5
        for r0, r1, L in self.bands:
            k = 2.0 ** L
            mx = ((U[r0:r1] + 0.5) / k - 0.5).astype(np.float32)
            my = ((V[r0:r1] + 0.5) / k - 0.5).astype(np.float32)
            band = cv2.remap(self.pyr[L], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            o = outside[r0:r1]
            if o.any():
                kk = 2.0 ** min(L, 5)
                gx_ = ((gu[r0:r1] + 0.5) / kk - 0.5).astype(np.float32)
                gy_ = ((gv[r0:r1] + 0.5) / kk - 0.5).astype(np.float32)
                band[o] = cv2.remap(self.grass_pyr[min(L, 5)], gx_, gy_, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)[o]
            keep = ~far[r0:r1]
            g[r0:r1][keep] = band[keep]
        return img

    def render(self, x, y, theta, t=0.0):
        img = self.render_ground(x, y, theta)
        idbuf = np.full((self.H, self.W), -1, np.int32)
        cam = self.cam_pose(x, y, theta)
        todo = []
        for o in self.world.objects:
            d = math.hypot(o.pos[0] - cam[0], o.pos[1] - cam[1])
            if d < MAX_DRAW_DIST:
                todo.append((d, o))
        for tr_ in getattr(self.world, "trees", []):
            d = math.hypot(tr_["x"] - cam[0], tr_["y"] - cam[1])
            if d < TREE_DRAW_DIST:
                todo.append((d, tr_))
        records = []
        for d, o in sorted(todo, key=lambda z: -z[0]):  # painter's algorithm: far -> near
            if isinstance(o, dict):
                self._draw_tree(o, img, idbuf, cam, x, y, theta)
                continue
            name = o.class_name(t)
            crop = self.bank.crops[name][self.crop_idx[(o.oid, name)]]
            corners, n, right = self._face_corners(o, crop.shape[1] / crop.shape[0])
            # post: from the floor to the bottom of the face
            pc = np.array([o.pos[0], o.pos[1]])
            post = np.array([[*(pc - right * POST_W / 2), o.post_h], [*(pc + right * POST_W / 2), o.post_h],
                             [*(pc + right * POST_W / 2), 0.0], [*(pc - right * POST_W / 2), 0.0]])
            uv_all, z_all = self.project(np.vstack([corners, post]), x, y, theta)
            if np.any(z_all < 0.05):
                continue
            uv, uvp = uv_all[:4], uv_all[4:]
            if uv_all[:, 0].max() < 0 or uv_all[:, 0].min() >= self.W or uv_all[:, 1].max() < 0 or uv_all[:, 1].min() >= self.H:
                continue
            cv2.fillConvexPoly(img, np.round(uvp * 16).astype(np.int32), (70, 70, 72), cv2.LINE_AA, shift=4)
            to_cam = cam[:2] - corners.mean(0)[:2]
            facing_cos = float(n @ to_cam / (np.linalg.norm(to_cam) + 1e-9))
            front = facing_cos > 0
            proj_h = float(max(uv[3, 1] - uv[0, 1], uv[2, 1] - uv[1, 1]))
            src = self.bank.get(name, self.crop_idx[(o.oid, name)], proj_h)
            hs, ws = src.shape[:2]
            x0, y0 = max(0, int(math.floor(uv[:, 0].min()))), max(0, int(math.floor(uv[:, 1].min())))
            x1, y1 = min(self.W, int(math.ceil(uv[:, 0].max())) + 1), min(self.H, int(math.ceil(uv[:, 1].max())) + 1)
            if x1 <= x0 or y1 <= y0:
                continue
            Hm = cv2.getPerspectiveTransform(
                np.float32([[-0.5, -0.5], [ws - 0.5, -0.5], [ws - 0.5, hs - 0.5], [-0.5, hs - 0.5]]),
                np.float32(uv - [x0, y0]))
            warped = cv2.warpPerspective(src, Hm, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
            alpha = warped[..., 3:4].astype(np.float32) / 255.0
            roi = img[y0:y1, x0:x1]
            colour = warped[..., :3].astype(np.float32) if front else np.full_like(roi, 128, np.float32)
            roi[:] = (roi * (1 - alpha) + colour * alpha).astype(np.uint8)
            idbuf[y0:y1, x0:x1][alpha[..., 0] > 0.5] = o.oid if front else -2
            area = 0.5 * abs(np.dot(uv[:, 0], np.roll(uv[:, 1], 1)) - np.dot(uv[:, 1], np.roll(uv[:, 0], 1)))
            records.append(dict(oid=o.oid, name=name, cls=C.NAME_TO_ID[name], dist=d, front=front,
                                facing_cos=facing_cos, area=area * FILL_FRAC[kind_of(name)]))

        labels = []
        for rec in records:
            if not rec["front"]:
                continue
            ys, xs = np.nonzero(idbuf == rec["oid"])
            vis = len(xs) / max(rec["area"], 1e-6)
            rec["vis"] = min(1.0, vis)
            if len(xs) == 0:
                continue
            box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
            rec["box"] = box
            rec["labeled"] = (vis >= MIN_VIS_FRAC and box[3] - box[1] >= MIN_LABEL_H
                              and rec["facing_cos"] >= MIN_FACING_COS)
            if rec["labeled"]:
                labels.append(dict(cls=rec["cls"], name=rec["name"], box=box, oid=rec["oid"], dist=rec["dist"],
                                   vis=rec["vis"]))
        return img, labels


def to_yolo_lines(labels, w=C.CAM_W, h=C.CAM_H):
    out = []
    for lb in labels:
        x0, y0, x1, y1 = lb["box"]
        out.append(f"{lb['cls']} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}")
    return out


@dataclass
class Photometric:
    """Optional photometric randomisation (brightness, contrast, blur, noise)."""
    brightness: float = 0.0   # added, in [-1, 1] of full scale
    contrast: float = 1.0
    blur_sigma: float = 0.0
    noise_sigma: float = 0.0
    seed: int = 0

    @classmethod
    def random(cls, rng, strength=1.0):
        return cls(brightness=float(rng.uniform(-0.2, 0.2) * strength),
                   contrast=float(1 + rng.uniform(-0.25, 0.25) * strength),
                   blur_sigma=float(rng.choice([0.0, rng.uniform(0.3, 1.2)]) * strength),
                   noise_sigma=float(rng.uniform(0, 6) * strength), seed=int(rng.integers(1 << 31)))

    def apply(self, img, frame_idx=0):
        out = img.astype(np.float32)
        out = (out - 128.0) * self.contrast + 128.0 + 255.0 * self.brightness
        if self.blur_sigma > 0.05:
            out = cv2.GaussianBlur(out, (0, 0), self.blur_sigma)
        if self.noise_sigma > 0:
            noise = np.empty(out.shape, np.float32)
            cv2.setRNGSeed(int((self.seed * 1_000_003 + frame_idx) % (2 ** 31)))  # deterministic per (seed, frame)
            cv2.randn(noise, 0.0, float(self.noise_sigma))
            out += noise
        return np.clip(out, 0, 255).astype(np.uint8)
