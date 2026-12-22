"""The sign latch: turns flickering YOLO boxes into calm driving rules.

Every frame, update() does five things in order:
  1. debounce      a sign must be seen N_c frames in a row before it counts
  2. latch         remember what it means (new limit / stop for red / stop sign / green releases red)
  3. track range   how far away it is: known sign size -> distance, then dead reckoning between detections
  4. lost light    creep forward if we are stopped at a red we can no longer see; move on if it is behind us
  5. serve stop    wait 2 s at a stop sign, then ignore that sign until it has left the view

v_sign is the speed those rules allow right now. In "range" mode (the default everywhere) limits apply AT the sign and
the robot stops AT the line. "immediate" mode (paper Eq. 1 taken literally) reacts at first sight; it is kept for
comparison only, because it stops so far from a red light that the green is too small to see.
"""
import math
import re
from dataclasses import dataclass, field

import config as C

FY = (C.CAM_W / 2) / math.tan(math.radians(C.CAM_HFOV_DEG) / 2)   # focal length, px
PRIORITY = {"red": 0, "stop": 1, "green": 2, "speed": 3}

# where to stop
LINE_BEFORE = {"red": 1.0, "stop": 0.10}   # m: the stop line is this far before the light / stop sign
STOP_MARGIN = 0.12 + C.CAM_X_OFFSET        # m: robot centre stops 0.12 m before the line (camera is ahead of the centre)
LIMIT_LEAD = 0.2                           # m: be down to a lower limit this far before its sign
RANGE_SLACK = 0.5                          # m: distance-from-size error allowed for when a light turns red late

# what to trust
LIGHT_MIN_H = 30                           # px: smaller lights are too far away (> ~3.8 m) to act on
SPEED_MIN_H = 32                           # px: smaller speed signs (> ~3.6 m) are often misread
GREEN_RELEASE_FRAC = 0.7                   # a green this much smaller than our red is a different, farther light

# stopping behaviour
V_REST = 0.02                              # m/s: counts as standing still
V_CREEP = 0.15                             # m/s: speed allowed up to the line if we latched a stop while nearly at rest
V_CREEP_LIGHT = 0.1                        # m/s: inching forward to find a light we lost sight of
N_GONE = 10                                # frames without a stop sign before the served one is forgotten
LIGHT_LOST_FRAMES = int(2.0 / C.DT)        # 2 s without seeing any light


def parse_label(name):
    """YOLO class name -> (kind, value). The speed rule is the Pi server's own: 'Speed Limit 30' -> ('speed', 30)."""
    if name.startswith("Speed Limit"):
        number = re.search(r"\d+", name)
        if number:
            return "speed", int(number.group())
    return {"Red Light": "red", "Green Light": "green", "Stop": "stop"}.get(name), None


def height(box):
    return box[3] - box[1]


def touches_border(box, far=2):
    """A box cut by the image edge: its size and its digits cannot be trusted (a cut-off 50 was once read as 10)."""
    return box[0] <= 1 or box[1] <= 1 or box[2] >= C.CAM_W - far or box[3] >= C.CAM_H - far


@dataclass
class SignLatch:
    latch_mode: str = "immediate"              # "range" | "immediate"
    tau: float = C.YOLO_CONF
    n_c: int = C.DEBOUNCE_N
    wait_s: float = C.STOP_SIGN_WAIT_S

    limit: float = C.NO_LIMIT                  # speed limit in force (the Pi also starts at 120 = no limit)
    mode: str = "normal"                       # "normal" | "red" | "stop"
    pending: list = field(default_factory=list)   # [[limit, metres to its sign], ...] nearest first
    d_line: float = None                       # metres to the stop line
    events: list = field(default_factory=list)    # (t, text), one per decision

    v_cap: float = None                        # no speeding up while approaching a stop
    red_h: float = 0                           # box height of the red light we are stopped for
    creep: bool = False
    rest_since: float = None
    ignore_stop: bool = False

    counts: dict = field(default_factory=dict)    # consecutive frames each sign has been seen
    no_stop_frames: int = 0
    no_light_frames: int = 0
    light_unseen: int = 0
    seen: list = field(default_factory=list)      # this frame's confident detections: (kind, value, box)
    light: tuple = None                        # nearest traffic light this frame: (height, kind, box)
    v: float = 0.0
    t_last: float = None

    @property
    def ranging(self):
        return self.latch_mode == "range"

    def log(self, t, text):
        self.events.append((t, text))

    # ---------------------------------------------------------------- one frame
    def update(self, dets, t, v_act, v_cmd=None):
        """dets: [{name, conf, box}]; v_cmd: last commanded speed (used for dead reckoning: there are no wheel encoders)."""
        dt = 0.0 if self.t_last is None else t - self.t_last
        self.t_last, self.v = t, v_act
        self.seen = [(*parse_label(d["name"]), d["box"]) for d in dets if d["conf"] >= self.tau]
        self.forget_served_stop(t)
        self.debounce(t)
        self.track_range(t, moved=(v_act if v_cmd is None else v_cmd) * dt)
        self.handle_lost_light(t)
        self.serve_stop(t)
        return self.state()

    def sees(self, *kinds):
        return any(kind in kinds for kind, _, _ in self.seen)

    # ---------------------------------------------------------------- 1. debounce
    def readable(self):
        """The signs worth acting on in this frame. Only the nearest (largest) traffic light counts."""
        lights = [(height(box), kind, box) for kind, _, box in self.seen
                  if kind in ("red", "green") and height(box) >= LIGHT_MIN_H]
        self.light = max(lights, key=lambda light: light[0], default=None)
        signs = {(self.light[1], None)} if self.light else set()
        for kind, value, box in self.seen:
            if kind == "stop" and not self.ignore_stop:
                signs.add((kind, None))
            elif kind == "speed" and height(box) >= SPEED_MIN_H and not touches_border(box):
                signs.add((kind, value))
        return signs

    def debounce(self, t):
        signs = self.readable()
        if self.mode == "red" and self.light and self.light[1] == "red":
            self.red_h = self.light[0]
        self.counts = {s: self.counts.get(s, 0) + 1 for s in signs}     # anything not seen this frame starts again at 0
        # two limits readable at once: the lower one is handled last, so it wins
        for kind, value in sorted(signs, key=lambda s: (PRIORITY[s[0]], -(s[1] or 0))):
            if self.counts[kind, value] >= self.n_c:
                {"speed": self.latch_speed, "red": self.latch_red, "green": self.latch_green,
                 "stop": self.latch_stop}[kind](value, t)

    # ---------------------------------------------------------------- 2. latch
    def latch_speed(self, value, t):
        if not self.ranging:
            if value != self.limit:
                self.log(t, f"LIMIT {value}" + (" (kept: red/stop active)" if self.mode != "normal" else ""))
            self.limit = float(value)
            return
        if any(limit == value for limit, _ in self.pending) or (value == self.limit and not self.pending):
            return                                                      # already known
        d = self.distance("speed", value)
        if d is None:                                                   # cannot range it: assume a comfortable braking distance
            braking = (self.v ** 2 - (value * C.ALPHA_SCALE) ** 2) / (2 * C.A_REG)
            d = max(0.0, braking) + LIMIT_LEAD if value < self.limit else 2.0
        self.pending.append([value, d])
        self.pending.sort(key=lambda p: p[1])
        self.log(t, f"SIGN {value} seen {d:.1f} m ahead: applies at the sign")

    def latch_red(self, _, t):
        if self.mode == "red":
            return
        if self.ranging:
            d = self.distance("red")
            if d is None and any(kind == "red" and box[1] <= 1 for kind, _, box in self.seen):
                d = -1.0                                                # cut by the TOP of the image: its line is behind us
            if d is not None and self.v ** 2 / (2 * C.A_DEC) + 0.1 * self.v > d + RANGE_SLACK:
                if not self.last_event_has("too late"):                 # dilemma zone: cannot stop any more, so go through
                    self.log(t, f"RED seen too late to stop (line {d:.2f} m): proceeding")
                return
            self.approach_line(d)
        self.mode = "red"
        self.red_h = self.light[0]
        self.log(t, "RED LIGHT: STOP" + self.line_text())

    def latch_green(self, _, t):
        if self.mode != "red":
            return
        h, _, box = self.light
        if self.red_h and h < GREEN_RELEASE_FRAC * self.red_h and box[1] > 1:
            if not self.last_event_has("far green"):
                self.log(t, f"far green ignored ({h} px < {GREEN_RELEASE_FRAC:.0%} of red {self.red_h} px)")
            return
        self.mode, self.red_h = "normal", 0
        self.log(t, f"GREEN: resume LIMIT {self.limit:.0f}")

    def latch_stop(self, _, t):
        if self.mode == "stop":
            return
        self.mode, self.rest_since, self.d_line = "stop", None, None
        self.approach_line(self.distance("stop"))
        if not self.ranging:
            self.d_line = None
        self.log(t, "STOP SIGN: stop for 2 s" + self.line_text())

    def approach_line(self, d):
        self.d_line = d if d is not None else self.v ** 2 / (2 * C.A_REG)   # unknown range: assume a comfortable stop
        self.v_cap = max(self.v, V_CREEP)

    def line_text(self):
        return f" at line ({self.d_line:.2f} m)" if self.d_line is not None else ""

    def last_event_has(self, text):
        return bool(self.events) and text in self.events[-1][1]

    # ---------------------------------------------------------------- 3. range
    def distance(self, kind, value=None):
        """Metres to the sign (speed limits) or to its stop line (red, stop), from its known printed size. None if unusable."""
        heights = [height(box) for k, v, box in self.seen if (k, v) == (kind, value) and not touches_border(box, far=1)]
        if not heights:
            return None
        z = FY * C.SIGN_FACE_H / max(heights)
        return z if kind == "speed" else z - LINE_BEFORE[kind] - STOP_MARGIN

    @staticmethod
    def fuse(expected, measured, jump=0.5, creep=0.02):
        """Combine dead reckoning with a new measurement. Much farther than expected = another sign, so ignore it."""
        if measured is None or measured > expected + jump:
            return expected
        return min(measured, expected + creep)

    def track_range(self, t, moved):
        if self.ranging and self.mode in ("red", "stop") and self.d_line is not None:
            self.d_line = self.fuse(self.d_line - moved, self.distance(self.mode))
        for sign in self.pending:
            sign[1] = self.fuse(sign[1] - moved, self.distance("speed", sign[0]))
        while self.pending and self.pending[0][1] <= 0:
            value, _ = self.pending.pop(0)
            self.limit = float(value)
            self.log(t, f"LIMIT {value} (sign reached)")

    # ---------------------------------------------------------------- 4. lost light
    def handle_lost_light(self, t):
        if self.mode != "red" or not self.ranging:
            self.creep = False
            return
        light_visible = self.sees("red", "green")
        if self.d_line is not None and self.d_line < -0.3:              # well past the line: is the light behind the camera?
            self.light_unseen = 0 if light_visible else self.light_unseen + 1
            if self.light_unseen >= LIGHT_LOST_FRAMES:
                self.mode, self.light_unseen, self.creep = "normal", 0, False
                self.log(t, f"light behind us (line {self.d_line:.2f} m, unseen 2 s): resume LIMIT {self.limit:.0f}")
                return
        self.no_light_frames = 0 if light_visible else self.no_light_frames + 1
        if not self.creep and abs(self.v) < V_REST and self.no_light_frames >= LIGHT_LOST_FRAMES:
            self.creep = True
            self.log(t, "stopped for red but no light visible: creeping forward")
        elif self.creep and light_visible:
            self.creep, self.d_line = False, self.distance("red") or 0.0

    # ---------------------------------------------------------------- 5. stop sign
    def serve_stop(self, t):
        if self.mode != "stop":
            return
        if abs(self.v) >= V_REST:
            self.rest_since = None
            return
        self.rest_since = t if self.rest_since is None else self.rest_since
        if t - self.rest_since >= self.wait_s:
            self.mode, self.rest_since = "normal", None
            self.ignore_stop, self.no_stop_frames = True, 0
            self.log(t, f"STOP served ({self.wait_s:.0f} s): resume LIMIT {self.limit:.0f}")

    def forget_served_stop(self, t):
        if self.ignore_stop:
            self.no_stop_frames = 0 if self.sees("stop") else self.no_stop_frames + 1
            if self.no_stop_frames >= N_GONE:
                self.ignore_stop = False
                self.log(t, "stop sign left the frame: re-armed")

    # ---------------------------------------------------------------- the result
    @property
    def v_sign(self):
        """The speed (m/s) the rules allow right now."""
        v = self.limit * C.ALPHA_SCALE
        for value, d in self.pending:                                   # brake early enough for each lower limit ahead
            if value < self.limit:
                v = min(v, math.sqrt((value * C.ALPHA_SCALE) ** 2 + 2 * C.A_REG * max(0.0, d - LIMIT_LEAD)))
        if self.mode == "normal":
            return v
        if self.creep:
            return min(v, V_CREEP_LIGHT)
        if not self.ranging or self.d_line is None:
            return 0.0
        d = max(0.0, self.d_line)
        braking = math.sqrt(2 * C.A_REG * d)                            # comfortable braking curve ending at the line
        return min(v, max(self.v_cap or 0.0, 0.5 * braking), braking, C.STOP_TAPER * d)

    def state(self):
        if self.mode == "red":
            text = "RED LIGHT - STOP"
        elif self.mode == "stop":
            text = "STOP SIGN - " + ("waiting" if self.rest_since is not None else "stopping")
        else:
            text = f"LIMIT {self.limit:.0f} (latched)" if self.limit != C.NO_LIMIT else "NO LIMIT (none seen yet)"
        return dict(v_sign=self.v_sign, limit=self.limit, mode=self.mode, text=text, ignore_stop=self.ignore_stop,
                    d_line=self.d_line, pending=[tuple(p) for p in self.pending])
