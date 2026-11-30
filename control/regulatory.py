"""Regulatory speed state from YOLO detections: the Pi's parsing + debounce + latch (paper Eq. 1, user rules).

Parsing reuses the Pi server's logic (server.py): a class name starting with "Speed Limit" -> int(re.search(r"\\d+")).
Added on top, per the brief and the user:
  * only detections with conf >= tau count;
  * a regulatory event must be seen for N_c consecutive frames before it is latched (debounce);
  * Speed Limit X -> limit = X (and remembered as the "previous" limit);
  * Red Light -> v_sign = 0 until a Green Light is latched, which restores the previous limit;
  * Stop -> v_sign = 0; once the robot has been at rest (|v| < V_REST) for STOP_SIGN_WAIT_S, resume the previous limit and
    IGNORE Stop detections until no Stop has been seen for N_GONE consecutive frames (the sign has left the frame);
  * no detection -> keep the latched state.
When several regulatory objects are seen in one frame, only the nearest traffic light (largest box) counts, and the
candidate is chosen by priority Red > Stop > Green > speed limit, ties broken by the larger (closer) box.

latch_mode:
  "immediate" (brief / paper Eq. 1 literally): a latched event takes effect at once. Found in testing: the robot stops
              wherever it first sees red (so far back that a small green light may never be detected), and a higher limit
              seen 2-4 m ahead is applied before the robot reaches its sign (speeding inside the old, lower zone).
  "range"     (proposed): monocular range from the known printed size (SIGN_FACE_H): z = fy * H / box_h, dead-reckoned with
              the COMMANDED speed between detections (no wheel encoders).
                * red / stop: v_sign = min(sqrt(2 A_REG d), STOP_TAPER d) to stop smoothly at the stop line (z - LINE_BEFORE - margin); if red is first latched
                  too close to stop before the line (dilemma zone) the robot proceeds.
                * speed limits take effect AT the sign: a higher limit is held as pending until the sign is reached; for a
                  lower one the robot brakes so that it is down to the new limit when it reaches the sign
                  (v_sign = min(current, sqrt(v_new^2 + 2 A_REG d))), comfortable braking that starts well before it.
"""
import math
import re
from dataclasses import dataclass, field

import config as C

V_REST = 0.02      # m/s, "stopped" for the stop-sign wait
V_CREEP = 0.15     # m/s, the most a robot that latched a stop/red while (nearly) at rest may creep up to the line at
FY = (C.CAM_W / 2) / math.tan(math.radians(C.CAM_HFOV_DEG) / 2)   # focal length in px
LINE_BEFORE = {"red": 1.0, "stop": 0.10}   # stop line is this far before the object (world convention: far-side signals)
STOP_MARGIN = 0.12 + C.CAM_X_OFFSET        # robot centre stops 0.12 m before the line; camera is 0.08 m ahead of it
LIGHT_MIN_H = 30                           # px: traffic lights smaller than this (> ~3.8 m away) are ignored
SPEED_MIN_H = 32                           # px: speed signs smaller than this (> ~3.6 m away) are not read (Phase 3: unreliable)
V_CREEP_LIGHT = 0.1                        # m/s: inch forward when stopped for red but no light is visible
GREEN_RELEASE_FRAC = 0.7                   # a green must be >= 70 % of the red box height to release a red stop
RANGE_SLACK = 0.5                          # m: allowance for size-ranging error in the red-light dilemma decision
LIMIT_LEAD = 0.2                           # m: be down to a lower limit this far before its sign (smooth-braking lag)
N_GONE = 10        # frames without any Stop detection before a served stop sign may trigger again
PRIORITY = {"red": 0, "stop": 1, "green": 2, "speed": 3}


def _cut(box, margin=1):
    x0, y0, x1, y1 = box
    return x0 <= margin or y0 <= margin or x1 >= C.CAM_W - 1 - margin or y1 >= C.CAM_H - 1 - margin


def parse_label(name: str):
    """('speed', X) | ('red', None) | ('green', None) | ('stop', None) | (None, None). Speed parsing = the Pi's."""
    if name.startswith("Speed Limit"):
        m = re.search(r"\d+", name)
        if m:
            return "speed", int(m.group())
    if name == "Red Light":
        return "red", None
    if name == "Green Light":
        return "green", None
    if name == "Stop":
        return "stop", None
    return None, None


@dataclass
class SignLatch:
    latch_mode: str = "immediate"
    tau: float = C.YOLO_CONF
    n_c: int = C.DEBOUNCE_N
    wait_s: float = C.STOP_SIGN_WAIT_S
    limit: float = C.NO_LIMIT          # latched speed-limit value (units); the Pi starts at 120
    mode: str = "normal"              # normal | red | stop
    cand: tuple = None                # (kind, value) being debounced
    count: int = 0
    rest_since: float = None
    ignore_stop: bool = False
    no_stop_frames: int = 0
    events: list = field(default_factory=list)  # (t, text) whenever the latched state changes
    d_line: float = None              # estimated distance to the stop line ("range" mode), m
    creep: bool = False
    red_h: int = 0
    v_cap: float = None               # ("range" mode) no speeding up while approaching a stop: max(v at latch, V_CREEP)
    pending: list = field(default_factory=list)  # ("range" mode) [[value, distance to sign m], ...] nearest first
    _t_last: float = None

    def _present(self, dets):
        """All regulatory classes confidently seen this frame (only the nearest traffic light counts). Speed-limit boxes cut
        by the image border are not read: a partly visible sign (e.g. the one being passed, cut by the top of the frame)
        is easily misread (found: a cut-off 50 read as 10 at 0.67), and it was readable earlier anyway."""
        out, light = set(), None
        for d in dets:
            if d["conf"] < self.tau:
                continue
            kind, val = parse_label(d["name"])
            if kind is None or (kind == "stop" and self.ignore_stop):
                continue
            if kind == "speed" and (_cut(d["box"]) or d["box"][3] - d["box"][1] < SPEED_MIN_H):
                continue
            h = d["box"][3] - d["box"][1]
            if kind in ("red", "green"):
                if h >= LIGHT_MIN_H and (light is None or h > light[0]):
                    light = (h, kind, d["box"])
                continue
            out.add((kind, val))
        self._light = light            # (box height, kind, box) of the nearest light this frame, for the release check
        if light is not None:
            out.add((light[1], None))
        return out

    def _candidate(self, dets):
        """Only the NEAREST traffic light (largest box) counts, whatever its colour (a far red light must not stop the
        robot at a near green one); then priority Red > Stop > Green > speed limit, ties by the larger box."""
        best, light = None, None
        for d in dets:
            if d["conf"] < self.tau:
                continue
            kind, val = parse_label(d["name"])
            if kind is None or (kind == "stop" and self.ignore_stop) or (
                    kind == "speed" and (_cut(d["box"]) or d["box"][3] - d["box"][1] < SPEED_MIN_H)):
                continue
            h = d["box"][3] - d["box"][1]
            if kind in ("red", "green"):
                if h < LIGHT_MIN_H:      # too far to act on (and avoids lights seen across a loop / around a bend)
                    continue
                if light is None or h > light[0]:
                    light = (h, kind)
                continue
            key = (PRIORITY[kind], -h)
            if best is None or key < best[0]:
                best = (key, (kind, val))
        if light is not None:
            key = (PRIORITY[light[1]], -light[0])
            if best is None or key < best[0]:
                best = (key, (light[1], None))
        return None if best is None else best[1]

    def _range(self, dets, kind, value=None):
        """Distance (m) to the stop line of the largest confident red light / stop sign, or (kind='speed') from the camera to
        the largest confident 'Speed Limit <value>' sign. None if not detected in this frame."""
        name = {"red": "Red Light", "stop": "Stop", "speed": f"Speed Limit {value}"}[kind]
        # boxes cut by the image border under-measure the height (-> over-estimate the range): not used for ranging
        hs = [d["box"][3] - d["box"][1] for d in dets if d["conf"] >= self.tau and d["name"] == name
              and d["box"][0] > 1 and d["box"][1] > 1 and d["box"][2] < C.CAM_W - 1 and d["box"][3] < C.CAM_H - 1]
        if not hs:
            return None
        z = FY * C.SIGN_FACE_H / max(hs)
        return z if kind == "speed" else z - LINE_BEFORE[kind] - STOP_MARGIN

    @staticmethod
    def _initial_range(d, v):
        """Range at latch time; if the box could not be used for ranging (e.g. cut by the image border), assume a
        comfortable stop from the current speed and refine with later measurements."""
        return d if d is not None else v * v / (2 * C.A_REG)

    @staticmethod
    def _fuse(d_dead_reckoned, d_measured, jump=0.5, creep=0.02):
        """Fuse a fresh range measurement with dead reckoning. A measurement more than `jump` beyond the dead-reckoned
        distance belongs to a different, farther object (e.g. the next sign of the same value) and is ignored; otherwise
        the distance may grow by at most `creep` per frame (we have been driving towards it)."""
        if d_measured is None or d_measured > d_dead_reckoned + jump:
            return d_dead_reckoned
        return min(d_measured, d_dead_reckoned + creep)

    def update(self, dets, t, v_act, v_cmd=None):
        """dets: list of dict(name, conf, box); v_cmd: last commanded speed (for dead reckoning in "line" mode)."""
        dt = 0.0 if self._t_last is None else t - self._t_last
        self._t_last = t
        stop_seen = any(d["conf"] >= self.tau and d["name"] == "Stop" for d in dets)
        if self.ignore_stop:
            self.no_stop_frames = 0 if stop_seen else self.no_stop_frames + 1
            if self.no_stop_frames >= N_GONE:
                self.ignore_stop = False
                self.events.append((t, "stop sign left the frame: re-armed"))

        self._last_dets, self._last_v = dets, v_act
        present = None
        # debounce EVERY regulatory class seen this frame independently (a far sign must not be starved by a near one)
        present = self._present(dets)
        lt = self._light
        if self.mode == "red" and lt is not None and lt[1] == "red":
            self.red_h = lt[0]         # size of the (nearest) red light we are stopped for
        self.counts = {k: self.counts.get(k, 0) + 1 for k in present} if hasattr(self, "counts") else {k: 1 for k in present}
        for k in sorted(present, key=lambda k: PRIORITY[k[0]]):
            if self.counts[k] >= self.n_c:   # keep trying while confirmed (latch actions are idempotent); "== n_c" made a
                self._latch(k, t)            # rejected attempt (e.g. a far green) permanent -> the near green never released
        c = self._candidate(dets)
        self.cand, self.count = c, (self.counts.get(c, 0) if c else 0)

        v_odo = v_act if v_cmd is None else v_cmd
        if self.latch_mode == "range" and self.mode in ("red", "stop") and self.d_line is not None:
            self.d_line = self._fuse(self.d_line - v_odo * dt, self._range(dets, self.mode))
        for pnd in self.pending:
            pnd[1] = self._fuse(pnd[1] - v_odo * dt, self._range(dets, "speed", pnd[0]))
        while self.pending and self.pending[0][1] <= 0:
            val = self.pending.pop(0)[0]
            self.limit = float(val)
            self.events.append((t, f"LIMIT {val} (sign reached)"))

        # a red light whose stop line is well behind us and that has not been seen for 2 s is behind the camera:
        # we are already through the junction (NOT applied at the line, where a missed red would run the light)
        if self.mode == "red" and self.latch_mode == "range" and self.d_line is not None and self.d_line < -0.3:
            seen = any(d["conf"] >= self.tau and d["name"] in ("Red Light", "Green Light") for d in dets)
            self.light_unseen = 0 if seen else getattr(self, "light_unseen", 0) + 1
            if self.light_unseen >= int(2.0 / C.DT):
                self.mode, self.light_unseen = "normal", 0
                self.events.append((t, f"light behind us (line {self.d_line:.2f} m, unseen 2 s): resume LIMIT {self.limit:.0f}"))

        # stopped for red but no light visible at all (e.g. around a bend): inch forward until it is seen again
        if self.mode == "red" and self.latch_mode == "range":
            any_light = any(d["conf"] >= self.tau and d["name"] in ("Red Light", "Green Light") for d in dets)
            self.no_light_frames = 0 if any_light else getattr(self, "no_light_frames", 0) + 1
            if not self.creep and abs(v_act) < V_REST and self.no_light_frames >= int(2.0 / C.DT):
                self.creep = True
                self.events.append((t, "stopped for red but no light visible: creeping forward"))
            elif self.creep and any_light:
                self.creep, self.d_line = False, self._range(dets, "red") if self._range(dets, "red") is not None else 0.0
        else:
            self.creep = False

        if self.mode == "stop":
            if abs(v_act) < V_REST:
                self.rest_since = t if self.rest_since is None else self.rest_since
                if t - self.rest_since >= self.wait_s:
                    self.mode, self.rest_since = "normal", None
                    self.ignore_stop, self.no_stop_frames = True, 0
                    self.events.append((t, f"STOP served ({self.wait_s:.0f} s): resume LIMIT {self.limit:.0f}"))
            else:
                self.rest_since = None
        return self.state()

    def _latch(self, cand, t):
        kind, val = cand
        if kind == "speed":
            if self.latch_mode == "range":
                if any(p[0] == val for p in self.pending) or (val == self.limit and not self.pending):
                    return
                d = self._range(self._last_dets, "speed", val)
                if d is None:  # box unusable for ranging: lower limit -> comfortable braking distance; higher -> wait ~2 m
                    v_now, v_new = self._last_v, val * C.ALPHA_SCALE
                    d = max(0.0, (v_now ** 2 - v_new ** 2) / (2 * C.A_REG)) + LIMIT_LEAD if val < self.limit else 2.0
                self.pending.append([val, d])
                self.pending.sort(key=lambda p: p[1])
                self.events.append((t, f"SIGN {val} seen {d:.1f} m ahead: applies at the sign"))
                return
            if val != self.limit:
                self.events.append((t, f"LIMIT {val}" + (" (kept: red/stop active)" if self.mode != "normal" else "")))
            self.limit = float(val)
        elif kind == "red" and self.mode != "red":
            if self.latch_mode == "range":
                d = self._range(self._last_dets, "red")
                v = self._last_v
                if d is None and any(x["conf"] >= self.tau and x["name"] == "Red Light" and x["box"][1] <= 1
                                     for x in self._last_dets):
                    d = -1.0   # box cut by the TOP of the image: the light is < ~0.75 m away, its stop line is behind us
                # dilemma zone: proceed only if even full braking (+ ~0.1 s onset) could not stop within RANGE_SLACK of the
                # estimated stopping point (size-ranging can be ~0.3-0.5 m off near bends: err towards stopping; a stop
                # slightly past the line still leaves the light in view). A red box cut by the TOP = truly past the line.
                if d is not None and v * v / (2 * C.A_DEC) + 0.1 * v > d + RANGE_SLACK:
                    if not self.events or "too late" not in self.events[-1][1]:
                        self.events.append((t, f"RED seen too late to stop (line {d:.2f} m): proceeding"))
                    return
                self.d_line = self._initial_range(d, v)
                self.v_cap = max(v, V_CREEP)
            self.mode = "red"
            lt = getattr(self, "_light", None)
            self.red_h = lt[0] if lt is not None and lt[1] == "red" else 0
            self.events.append((t, "RED LIGHT: STOP" + (f" at line ({self.d_line:.2f} m)" if self.d_line is not None else "")))
        elif kind == "green" and self.mode == "red":
            # only the light we stopped for may release us: a green box clearly smaller than the red box we latched on is a
            # FARTHER light (bug found in Phase 7: the near red was briefly missed, a far green released the robot)
            lt = getattr(self, "_light", None)
            if lt is not None and self.red_h and lt[0] < GREEN_RELEASE_FRAC * self.red_h and lt[2][1] > 1:
                if not self.events or "far green" not in self.events[-1][1]:
                    self.events.append((t, f"far green ignored ({lt[0]} px < {GREEN_RELEASE_FRAC:.0%} of red {self.red_h} px)"))
                return
            self.mode, self.red_h = "normal", 0
            self.events.append((t, f"GREEN: resume LIMIT {self.limit:.0f}"))
        elif kind == "stop" and self.mode != "stop":
            self.mode, self.rest_since = "stop", None
            self.d_line = (self._initial_range(self._range(self._last_dets, "stop"), self._last_v)
                           if self.latch_mode == "range" else None)
            self.v_cap = max(self._last_v, V_CREEP)
            self.events.append((t, "STOP SIGN: stop for 2 s" + (f" at line ({self.d_line:.2f} m)" if self.d_line is not None else "")))

    @property
    def v_sign(self):
        v = self.limit * C.ALPHA_SCALE
        for val, d in self.pending:  # brake so as to be down to each lower limit by the time its sign is reached
            if val < self.limit:
                v = min(v, math.sqrt((val * C.ALPHA_SCALE) ** 2 + 2 * C.A_REG * max(0.0, d - LIMIT_LEAD)))
        if self.mode == "red" and self.creep:
            return min(v, V_CREEP_LIGHT)
        if self.mode in ("red", "stop"):
            if self.latch_mode == "range" and self.d_line is not None:
                d = max(0.0, self.d_line)
                # no hard accelerate-then-brake near a stop: cap at max(speed at latch, creep, half the braking profile)
                cap = max(self.v_cap or 0.0, 0.5 * math.sqrt(2 * C.A_REG * d))
                return min(v, cap, math.sqrt(2 * C.A_REG * d), C.STOP_TAPER * d)
            return 0.0
        return v

    def state(self):
        if self.mode == "red":
            text = "RED LIGHT - STOP"
        elif self.mode == "stop":
            text = "STOP SIGN - " + ("waiting" if self.rest_since is not None else "stopping")
        else:
            text = f"LIMIT {self.limit:.0f} (latched)" if self.limit != C.NO_LIMIT else "NO LIMIT (none seen yet)"
        return dict(v_sign=self.v_sign, limit=self.limit, mode=self.mode, text=text, ignore_stop=self.ignore_stop,
                    cand=self.cand, count=self.count, d_line=self.d_line, pending=[tuple(p) for p in self.pending])
