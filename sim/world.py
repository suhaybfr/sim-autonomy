"""Road furniture: speed-limit signs, stop signs and traffic lights placed along a Track.

Every object stands on the right-hand side of the road (driving direction = increasing s), faces oncoming
traffic and carries the YOLO class name it should be rendered and labelled as. Stop signs and traffic lights
have a stop line painted across the road just before them.
"""
from dataclasses import dataclass, field

import numpy as np

import config as C
from sim.track import Track


@dataclass
class RoadObject:
    oid: int
    kind: str              # "speed" | "stop" | "light"
    s: float               # arc length of the post along the centreline
    pos: np.ndarray        # (x, y) of the post, m
    face_yaw: float        # direction the sign face points (towards oncoming traffic), rad
    value: int = 0         # speed-limit value (speed signs only)
    s_line: float = None   # stop line arc length (stop / light)
    light_period: float = 0.0
    light_phase: float = 0.0
    reason: str = ""       # why it was placed here (curve / straight / random)
    face_h: float = C.SIGN_FACE_H
    post_h: float = C.SIGN_POST_H

    def class_name(self, t: float = 0.0) -> str:
        if self.kind == "speed":
            return f"Speed Limit {self.value}"
        if self.kind == "stop":
            return "Stop"
        return "Red Light" if self.light_state(t) == "red" else "Green Light"

    def class_id(self, t: float = 0.0) -> int:
        return C.NAME_TO_ID[self.class_name(t)]

    def light_state(self, t: float) -> str:
        assert self.kind == "light"
        return "red" if (t + self.light_phase) % self.light_period < C.LIGHT_RED_S else "green"


class World:
    MIN_GAP = 1.2           # m between objects along s
    LIGHT_BEYOND_LINE = 1.0 # m: lights stand past their stop line (far-side signal) so they stay in view while waiting.
                            # 1.5 m (before) made size-ranging of the line wrong by ~0.5 m on left bends (light on the inner verge)
    START_CLEAR = (-0.3, 1.0)  # no objects this close to the start line (s = 0)

    def __init__(self, track: Track, seed: int | None = None):
        self.track = track
        self.seed = track.seed if seed is None else seed
        rng = np.random.default_rng([self.seed, 1])
        self.objects: list[RoadObject] = []
        self._place(rng)
        self.objects.sort(key=lambda o: o.s)
        for i, o in enumerate(self.objects):
            o.oid = i
        self.trees = place_trees(track, self.objects, np.random.default_rng([self.seed, 21]))

    @classmethod
    def from_objects(cls, track, objects, seed=0):
        """World with given objects (e.g. OSM signs/signals) instead of random placement."""
        self = cls.__new__(cls)
        self.track, self.seed, self.objects, self.reserved = track, seed, sorted(objects, key=lambda o: o.s), []
        for i, o in enumerate(self.objects):
            o.oid = i
        self.trees = place_trees(track, self.objects, np.random.default_rng([seed, 21]))
        return self

    def make_object(self, kind, s, **kw):
        return self._make(kind, s, **kw)

    # ------------------------------------------------------------------ placement
    def _free(self, s, taken, gap=None):
        L = self.track.length
        gap = self.MIN_GAP if gap is None else gap
        d0 = (s - 0.0 + L / 2) % L - L / 2
        if self.START_CLEAR[0] <= d0 <= self.START_CLEAR[1]:
            return False
        if any((s - a) % L <= (b - a) % L for a, b in self.reserved):
            return False
        return all(min(abs(s - t) % L, L - abs(s - t) % L) >= gap for t in taken)

    def _line_offset(self, kind):
        return self.LIGHT_BEYOND_LINE if kind == "light" else 0.10

    def _ok_stop_object(self, kind, s, taken):
        """Light/stop at s with its stop line before it: the approach must be straight-ish and nothing may sit
        between the stop line and the object."""
        off = self._line_offset(kind)
        if not (self._free(s, taken) and self._free(s - off, taken, gap=0.6)):
            return False
        L = self.track.length
        if any(0 < (s - t) % L < off + 0.3 for t in taken):
            return False
        return self._straightish(s, before=off + 1.2, after=0.3)

    def _make(self, kind, s, **kw):
        tr = self.track
        s = float(tr.wrap_s(s))
        psi = float(tr.heading(s))
        n = np.array([-np.sin(psi), np.cos(psi)])
        side = 1.0 if (C.TWO_LANE and C.TRAFFIC_SIDE == "left") else -1.0      # India: signs on the LEFT verge
        half = float(tr._interp(tr.half_road, s))
        pos = tr.point(s) + side * n * (half + C.SIGN_LATERAL_GAP)
        return RoadObject(oid=-1, kind=kind, s=s, pos=pos, face_yaw=float(psi + np.pi), **kw)

    def _straightish(self, s, before=1.2, after=0.3, kmax=0.4):
        ss = np.arange(s - before, s + after, 0.05)
        return np.abs(self.track.curvature(ss)).max() < kmax

    def _place(self, rng):
        tr = self.track
        L, ds = tr.length, tr.ds
        ak = np.abs(tr.kappa)
        taken = []
        self.reserved = []  # (a, b): arc-length windows (stop line .. light) kept free of other objects
        cand = []  # (priority, kind, s, kwargs)

        # 1) low limits before tight curves (|kappa| > 0.9 m^-1, i.e. R < 1.1 m)
        tight = ak > 0.9
        for e in np.flatnonzero(tight & ~np.roll(tight, 1)):
            j = e
            while tight[j % tr.N] and j - e < tr.N:
                j += 1
            peak = ak[np.arange(e, j) % tr.N].max()
            if peak > 1.8:
                value = int(rng.choice([10, 20, 30], p=[0.1, 0.45, 0.45]))
            else:
                value = int(rng.choice([30, 40, 50]))
            cand.append((1, "speed", tr.s[e] - rng.uniform(0.7, 1.0),
                         dict(value=value, reason=f"curve (peak |k|={peak:.2f})")))
            # ... and a higher limit after the curve exit, so the low limit applies to the curve only
            cand.append((2.5, "speed", tr.s[j % tr.N] + rng.uniform(0.2, 0.5),
                         dict(value=int(rng.choice([60, 70, 80, 90, 100, 110, 120])), reason="curve exit")))

        # 2) traffic lights (1-2) and one stop sign on straight-ish approaches
        idx = rng.permutation(tr.N)
        n_lights = int(rng.integers(1, 3))
        for i in idx:
            if n_lights == 0:
                break
            s = tr.s[i]
            if self._straightish(s, before=self.LIGHT_BEYOND_LINE + 1.2):
                cand.append((0, "light", s, dict(light_period=C.LIGHT_RED_S + C.LIGHT_GREEN_S,
                                                 light_phase=float(rng.uniform(0, 15)), reason="random")))
                n_lights -= 1
        for i in rng.permutation(tr.N):
            if self._straightish(tr.s[i] - 0.1):
                cand.append((0.5, "stop", tr.s[i], dict(reason="random")))
                break

        # 3) higher limits at the start of straights (|kappa| < 0.25 for >= 2 m)
        straight = ak < 0.25
        for e in np.flatnonzero(straight & ~np.roll(straight, 1)):
            j = e
            while straight[j % tr.N] and j - e < tr.N:
                j += 1
            if (j - e) * ds >= 2.0:
                cand.append((3, "speed", tr.s[e] + 0.3,
                             dict(value=int(rng.choice([60, 70, 80, 90, 100, 110, 120])),
                                  reason=f"straight ({(j - e) * ds:.1f} m)")))

        # greedy by priority; lights/stop candidates are retried at other positions if blocked
        for pri, kind, s, kw in sorted(cand, key=lambda c: c[0]):
            s = s % L
            if kind in ("light", "stop"):
                tries = [s] + [tr.s[i] for i in rng.permutation(tr.N)[:400]]
                for s2 in tries:
                    if self._ok_stop_object(kind, s2, taken):
                        o = self._make(kind, s2, s_line=float((s2 - self._line_offset(kind)) % L), **kw)
                        if kind == "light":
                            self.reserved.append(((o.s_line - 0.3) % L, (o.s + 0.3) % L))
                        break
                else:
                    continue
            else:
                # curve-exit signs may slide up to 2 m further along if their spot is taken
                tries = s + np.arange(0, 2.01, 0.1) if kw.get("reason") == "curve exit" else [s]
                s2 = next((x % L for x in tries if self._free(x % L, taken)), None)
                if s2 is None:
                    continue
                o = self._make(kind, s2, **kw)
            self.objects.append(o)
            taken.append(o.s)

    # ------------------------------------------------------------------ queries
    def assign_speed_values(self, values):
        """Overwrite the speed-limit values in placement order (used for class-balanced data tracks)."""
        for o, v in zip(self.of_kind("speed"), values):
            o.value = int(v)
            o.reason += " [balanced]"

    def of_kind(self, kind):
        return [o for o in self.objects if o.kind == kind]

    def paint_stop_lines(self, tex, res=C.TEX_RES):
        """Draw a 4 cm white bar across the road at each stop line (in place)."""
        import cv2
        tr = self.track
        for o in self.objects:
            if o.s_line is None:
                continue
            corners = []
            # across the driving lane only on a two-lane road (centre line -> left edge); full width on a single lane
            lat_a, lat_b = ((0.0, 1.0) if C.TRAFFIC_SIDE == "left" else (-1.0, 0.0)) if C.TWO_LANE else (-0.5, 0.5)
            for ds_, f in ((-0.02, lat_b), (0.02, lat_b), (0.02, lat_a), (-0.02, lat_a)):
                s = o.s_line + ds_
                p = tr.point(s)
                psi = tr.heading(s)
                n = np.array([-np.sin(psi), np.cos(psi)])
                q = p + f * n * float(tr._interp(tr.half_road, s)) * (1 if C.TWO_LANE else 2)
                corners.append(tr.world_to_tex(q[0], q[1], res))
            cv2.fillConvexPoly(tex, np.round(np.array(corners)).astype(np.int32), (240, 240, 240))
        return tex


def place_trees(track, objects, rng, n_try=400, n_max=90):
    """Scenery: trees/shrubs off the road (>= 0.45 m beyond the road edge, >= 0.6 m from any sign). Not labelled; they
    only occlude and add clutter. Returns a list of dicts (x, y, height m, sprite index)."""
    trees = []
    signs = np.array([o.pos for o in objects]).reshape(-1, 2)
    for _ in range(n_try):
        q = rng.uniform(0.2, C.ARENA - 0.2, 2)
        d, i = track.tree.query(q)
        if d < float(track.half_road[i]) + 0.45:
            continue
        if len(signs) and np.min(np.linalg.norm(signs - q, axis=1)) < 0.6:
            continue
        if any(np.hypot(*(q - np.array([t["x"], t["y"]]))) < 0.35 for t in trees):
            continue
        trees.append(dict(x=float(q[0]), y=float(q[1]), h=float(rng.uniform(0.35, 1.1)), sprite=int(rng.integers(0, 12))))
        if len(trees) >= n_max:
            break
    return trees
