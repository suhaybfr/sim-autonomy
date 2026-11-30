"""Random closed tracks from periodic cubic splines.

The centreline is sampled uniformly in arc length (spacing ~TRACK_DS). Driving direction is increasing s
(counter-clockwise). Signed curvature kappa > 0 means a left turn. The left normal is n = (-sin psi, cos psi);
the cross-track error is positive when the robot is left of the centreline.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

import config as C

SMOOTH, ROUGH = 0, 1
SURFACE_NAMES = {SMOOTH: "smooth", ROUGH: "rough"}


def wrap_angle(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


class Track:
    periodic = True   # closed loop; OSM roads built with Track.from_centerline are open (periodic=False)
    name = None
    meta = None

    def __init__(self, seed: int):
        self.seed = int(seed)
        rng = np.random.default_rng([self.seed, 0])
        for attempt in range(500):
            if self._generate(rng):
                break
        else:
            raise RuntimeError(f"could not generate a valid track for seed {seed}")
        self.attempts = attempt + 1
        self._make_width(rng)
        self._make_surfaces(rng)
        self._lane_geometry()
        self.tree = cKDTree(self.xy)

    # ------------------------------------------------------------------ generation
    def _generate(self, rng) -> bool:
        n = int(rng.integers(8, 13))
        step = 2 * np.pi / n
        ang = np.arange(n) * step + rng.uniform(-0.3, 0.3, n) * step
        rad = rng.uniform(2.0, 4.5, n)
        pts = np.c_[rad * np.cos(ang), rad * np.sin(ang)]
        closed = np.vstack([pts, pts[:1]])
        t = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]

        cs = CubicSpline(t, closed, bc_type="periodic")
        tt = np.linspace(0.0, t[-1], 20001)
        P = cs(tt)
        ext = P.max(0) - P.min(0)
        scale = min(1.0, C.TRACK_BOX / ext.max())
        offset = C.ARENA / 2 - scale * (P.max(0) + P.min(0)) / 2

        speed = scale * np.linalg.norm(cs(tt, 1), axis=1)
        s_dense = np.r_[0.0, np.cumsum(0.5 * (speed[1:] + speed[:-1]) * np.diff(tt))]
        length = s_dense[-1]
        N = int(round(length / C.TRACK_DS))
        s = np.arange(N) * (length / N)
        tu = np.interp(s, s_dense, tt)

        xy = scale * cs(tu) + offset
        d1 = scale * cs(tu, 1)
        d2 = scale * cs(tu, 2)
        kappa = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.linalg.norm(d1, axis=1) ** 3
        psi = np.arctan2(d1[:, 1], d1[:, 0])

        if np.abs(kappa).max() > C.TRACK_KAPPA_MAX:
            return False
        # non-adjacent parts of the road must not come close to each other
        sub = slice(None, None, 5)
        pairs = cKDTree(xy[sub]).query_pairs(C.TRACK_MIN_SEP, output_type="ndarray")
        if len(pairs):
            ds = np.abs(s[sub][pairs[:, 0]] - s[sub][pairs[:, 1]])
            ds = np.minimum(ds, length - ds)
            if np.any(ds > 3.0):
                return False

        self.length, self.N, self.ds = length, N, length / N
        self.s, self.xy, self.psi, self.kappa = s, xy, psi, kappa
        self.n_ctrl = n
        return True

    def _make_width(self, rng):
        f = np.zeros(self.N)
        for k in (1, 2, 3):
            f += rng.uniform(0.5, 1.0) / k * np.cos(2 * np.pi * k * self.s / self.length + rng.uniform(0, 2 * np.pi))
        g = (f - f.min()) / (f.max() - f.min())
        self.width = C.LANE_W_MIN + (C.LANE_W_MAX - C.LANE_W_MIN) * g

    def _make_surfaces(self, rng):
        n_seg = int(rng.choice([4, 6, 8]))
        min_len = 2.0
        while n_seg * min_len > 0.6 * self.length:  # keep it an even count so types alternate around the loop
            n_seg -= 2
        lengths = min_len + rng.dirichlet(np.ones(n_seg)) * (self.length - n_seg * min_len)
        cuts = rng.uniform(0, self.length) + np.r_[0.0, np.cumsum(lengths)[:-1]]
        cuts = np.mod(cuts, self.length)
        order = np.argsort(cuts)
        cuts = cuts[order]
        first = int(rng.integers(0, 2))
        self.surface = np.empty(self.N, dtype=np.int8)
        self.segments = []  # (s_start, s_end, type); s_end may exceed length (wraps)
        for i in range(n_seg):
            a, b = cuts[i], (cuts[(i + 1) % n_seg] if i + 1 < n_seg else cuts[0] + self.length)
            typ = (first + i) % 2
            self.segments.append((float(a), float(b), typ))
            idx = (np.arange(int(np.ceil(a / self.ds)), int(np.ceil(b / self.ds)))) % self.N
            self.surface[idx] = typ

    @classmethod
    def from_centerline(cls, xy, seed, name, width=0.5, surface=None, meta=None):
        """OPEN track (start -> end) through a dense, already-smooth centreline xy (N, 2) in arena metres."""
        from scipy.interpolate import splev, splprep
        self = cls.__new__(cls)
        self.seed, self.name, self.periodic, self.meta, self.attempts = int(seed), name, False, meta or {}, 1
        xy = np.asarray(xy, float)
        keep = np.r_[True, np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1e-6]
        tck, u = splprep(xy[keep].T, s=0, k=3)
        uu = np.linspace(0, 1, 20001)
        d1 = np.array(splev(uu, tck, der=1)).T
        sd = np.r_[0.0, np.cumsum(0.5 * (np.linalg.norm(d1[1:], axis=1) + np.linalg.norm(d1[:-1], axis=1)) * np.diff(uu))]
        length = sd[-1]
        N = int(round(length / C.TRACK_DS)) + 1
        s = np.linspace(0, length, N)
        uq = np.interp(s, sd, uu)
        P, D1, D2 = (np.array(splev(uq, tck, der=k)).T for k in (0, 1, 2))
        self.length, self.N, self.ds = length, N, length / (N - 1)
        self.s, self.xy = s, P
        self.psi = np.arctan2(D1[:, 1], D1[:, 0])
        self.kappa = (D1[:, 0] * D2[:, 1] - D1[:, 1] * D2[:, 0]) / np.linalg.norm(D1, axis=1) ** 3
        self.width = np.broadcast_to(np.asarray(width, float), (N,)).copy() if np.ndim(width) == 0 else \
            np.interp(s, np.linspace(0, length, len(width)), width)
        self.surface = np.zeros(N, np.int8) if surface is None else np.asarray(surface, np.int8)
        self.segments, start = [], 0
        for i in range(1, N + 1):
            if i == N or self.surface[i] != self.surface[start]:
                self.segments.append((float(s[start]), float(s[i - 1]), int(self.surface[start])))
                start = i
        self._lane_geometry()
        self.tree = cKDTree(self.xy)
        return self

    def _lane_geometry(self):
        """Two-lane LEFT-hand road: the robot drives the centre of the left lane (+width/2 along the left normal).
        width = one lane; half_road = width (2 lanes) or width/2 (single lane). lane_kappa = curvature of the driving line."""
        side = 1.0 if C.TRAFFIC_SIDE == "left" else -1.0
        self.half_road = self.width if C.TWO_LANE else self.width / 2
        self.lane_offset = side * self.width / 2 if C.TWO_LANE else np.zeros_like(self.width)
        self.lane_kappa = self.kappa / (1.0 - self.lane_offset * self.kappa)

    # ------------------------------------------------------------------ lookup
    def wrap_s(self, s):
        return np.mod(s, self.length) if self.periodic else np.clip(s, 0.0, self.length)

    def _idx(self, s):
        """Fractional sample index -> (i0, i1, w)."""
        if self.periodic:
            f = np.mod(np.asarray(s, dtype=float), self.length) / self.ds
            i0 = np.floor(f).astype(int) % self.N
            return i0, (i0 + 1) % self.N, f - np.floor(f)
        f = np.clip(np.asarray(s, dtype=float), 0.0, self.length) / self.ds
        i0 = np.minimum(np.floor(f).astype(int), self.N - 2)
        return i0, i0 + 1, f - i0

    def _interp(self, arr, s):
        i0, i1, w = self._idx(s)
        return arr[i0] * (1 - w) + arr[i1] * w

    def point(self, s):
        return np.stack([self._interp(self.xy[:, 0], s), self._interp(self.xy[:, 1], s)], axis=-1)

    def heading(self, s):
        i0, i1, w = self._idx(s)
        d = wrap_angle(self.psi[i1] - self.psi[i0])
        return wrap_angle(self.psi[i0] + w * d)

    def curvature(self, s):
        return self._interp(self.kappa, s)

    def lane_curvature(self, s):
        """Curvature of the driving line (left-lane centre)."""
        return self._interp(self.lane_kappa, s)

    def drive_point(self, s):
        """Point on the driving line (left-lane centre) at centreline arc length s."""
        psi = self.heading(s)
        off = self._interp(self.lane_offset, s)
        p = self.point(s)
        return p + np.stack([-np.sin(psi), np.cos(psi)], axis=-1) * np.asarray(off)[..., None]

    def width_at(self, s):
        return self._interp(self.width, s)

    def surface_at(self, s):
        return self.surface[np.round(np.asarray(self.wrap_s(s)) / self.ds).astype(int) % self.N]

    def nearest(self, x, y, hint=None, window=80):
        """Return (s, idx) of the closest centreline point. With hint (a sample index) only a local window is
        searched, so the result can't jump to a nearby, unrelated part of the track."""
        p = np.array([x, y])
        if hint is None:
            _, idx = self.tree.query(p)
        else:
            cand = hint + np.arange(-window, window + 1)
            cand = cand % self.N if self.periodic else np.unique(np.clip(cand, 0, self.N - 1))
            idx = cand[np.argmin(((self.xy[cand] - p) ** 2).sum(1))]
        idx = int(idx)
        t = np.array([np.cos(self.psi[idx]), np.sin(self.psi[idx])])
        along = float(np.clip((p - self.xy[idx]) @ t, -self.ds, self.ds))
        return float(self.wrap_s(self.s[idx] + along)), idx

    def errors(self, x, y, theta, hint=None):
        """Return (s, idx, cross_track_error, heading_error) relative to the DRIVING LINE (left-lane centre on a two-lane
        road; the centreline on a single-lane road). e_ct > 0 when left of it."""
        s, idx = self.nearest(x, y, hint)
        c = self.point(s)
        psi = self.heading(s)
        e_ct = (x - c[0]) * -np.sin(psi) + (y - c[1]) * np.cos(psi) - float(self._interp(self.lane_offset, s))
        return s, idx, float(e_ct), float(wrap_angle(theta - psi))

    def edges(self):
        n = np.c_[-np.sin(self.psi), np.cos(self.psi)]
        h = self.half_road[:, None]
        return self.xy + n * h, self.xy - n * h

    # ------------------------------------------------------------------ texture
    def world_to_tex(self, x, y, res=C.TEX_RES):
        return np.asarray(x) / res - 0.5, (C.ARENA - np.asarray(y)) / res - 0.5

    def render_texture(self, res=C.TEX_RES):
        """Top-down BGR texture of the arena, ARENA x ARENA metres at `res` m/px. Pixel (u, v) centre is
        world (x, y) = ((u + .5) res, ARENA - (v + .5) res). Grass all round, a dirt verge, a two-lane asphalt (smooth) or
        broken (rough) road, white edge lines and an Indian-style white dashed centre line (single-lane roads: yellow)."""
        import cv2
        rng = np.random.default_rng([self.seed, 7])
        n = int(round(C.ARENA / res))
        tex = grass_texture(n, rng).astype(np.float32)

        def noise(cell_px, sigma):  # smooth noise with features of ~cell_px pixels
            m = max(2, n // cell_px)
            z = rng.normal(0, 1, (m, m)).astype(np.float32)
            z = cv2.resize(z, (n, n), interpolation=cv2.INTER_CUBIC)
            return z * (sigma / (z.std() + 1e-6))

        verge = 0.08
        xs = (np.arange(n) + 0.5) * res
        X, Y = np.meshgrid(xs, C.ARENA - xs)
        pts = np.c_[X.ravel(), Y.ravel()]
        hr_max = float(self.half_road.max())
        dist, idx = self.tree.query(pts, distance_upper_bound=hr_max + verge + 0.05, workers=-1)
        near = np.isfinite(dist)
        idx_n = idx[near]
        dp = pts[near] - self.xy[idx_n]
        psi = self.psi[idx_n]
        lat = -dp[:, 0] * np.sin(psi) + dp[:, 1] * np.cos(psi)
        s_px = (self.s[idx_n] + dp[:, 0] * np.cos(psi) + dp[:, 1] * np.sin(psi)) % self.length
        half = self.half_road[idx_n]
        surf = self.surface[idx_n]
        flat = tex.reshape(-1, 3)
        lin = np.flatnonzero(near)
        alat = np.abs(lat)

        def cov(d):  # anti-aliased coverage from a signed distance to an edge (m), positive = inside
            return np.clip(d / res + 0.5, 0.0, 1.0)[:, None].astype(np.float32)

        # dirt verge (shoulder) blended into the grass
        dirt = np.array((70, 105, 135), np.float32) + noise(6, 14).ravel()[lin, None] + rng.normal(0, 8, (lin.size, 1)).astype(np.float32)
        a_verge = cov(half + verge - alat) * 0.9
        flat[lin] = flat[lin] * (1 - a_verge) + dirt * a_verge

        smooth_col = np.array((62, 62, 64), np.float32) + noise(40, 3).ravel()[lin, None] + rng.normal(0, 4, (lin.size, 1)).astype(np.float32)
        rough_base = np.array((92, 108, 122), np.float32)
        rough_n = (noise(4, 22) + noise(12, 10)).ravel()[lin, None] + rng.normal(0, 10, (lin.size, 1)).astype(np.float32)
        rough_col = rough_base + rough_n
        speck = rng.random(lin.size) < 0.03
        rough_col[speck] *= 0.45
        col = np.where((surf == ROUGH)[:, None], rough_col, smooth_col)

        a_edge = cov(np.minimum(half - 0.01 - alat, alat - (half - 0.03)))          # 2 cm white edge line, 1 cm in
        col = col * (1 - a_edge) + np.float32(235) * a_edge
        ph = np.mod(s_px, 0.30)                                                     # 15 cm dash, 15 cm gap
        d_along = np.where(ph < 0.15, np.minimum(ph, 0.15 - ph), -np.minimum(ph - 0.15, 0.30 - ph))
        a_ctr = cov(0.01 - alat) * cov(d_along)
        ctr_col = np.array((235, 235, 235) if C.TWO_LANE else (30, 200, 230), np.float32)
        col = col * (1 - a_ctr) + ctr_col * a_ctr
        a_road = cov(half - alat)
        flat[lin] = flat[lin] * (1 - a_road) + col * a_road
        return np.clip(tex, 0, 255).astype(np.uint8)


def grass_texture(n, rng, tile_m=None):
    """n x n px grass (BGR float): green base, darker/lighter patches, fine blades noise, a few dry patches and tufts."""
    import cv2

    def noise(cell_px, sigma):
        m = max(2, n // cell_px)
        z = rng.normal(0, 1, (m, m)).astype(np.float32)
        z = cv2.resize(z, (n, n), interpolation=cv2.INTER_CUBIC)
        return z * (sigma / (z.std() + 1e-6))

    base = np.empty((n, n, 3), np.float32)
    base[:] = (60, 128, 92)                                   # BGR grass green
    patch = noise(120, 1.0)[..., None]
    base += patch * np.array((6, 18, 10), np.float32)         # lighter / darker patches
    dry = np.clip(noise(200, 1.0) - 1.2, 0, None)[..., None]  # occasional dry (yellow-brown) areas
    base += dry * np.array((-10, 25, 55), np.float32)
    base += noise(3, 9)[..., None] + rng.normal(0, 7, (n, n, 1)).astype(np.float32)
    tuft = rng.random((n, n)) < 0.004
    base[tuft] *= 0.6
    return np.clip(base, 0, 255)
