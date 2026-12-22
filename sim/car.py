"""The simulated robot on its road: pose, motors, and the ground truth used to grade it (never to control it)."""
import math

import numpy as np

import config as C
from sim.metrics import posted_limit
from sim.motor import DriveTrain
from sim.robot import DiffDriveRobot

START_BEFORE_LINE = 2.5   # m: closed tracks start here, so a sign just after the start line can be seen in time
LOST_MARGIN = 0.25        # m beyond the lane edge = lost
OPEN_END_MARGIN = 1.0     # m: open roads end this far before the last point


class Car:
    def __init__(self, road, world, battery_sag=False, seed=0):
        self.road, self.world = road, world
        self.motors = DriveTrain(battery_sag=battery_sag)
        s0 = road.length - START_BEFORE_LINE if road.periodic else 0.0
        (x, y), heading = road.drive_point(s0), float(road.heading(s0))
        self.body = DiffDriveRobot(x, y, heading)
        if seed:
            self._vary_start(seed, x, y, heading)
        self.s, self.idx = road.nearest(self.body.x, self.body.y)
        self.start = float(self.s - road.length) if road.periodic else float(self.s)
        self.progress = self.start                      # metres along the road, not wrapped at the start line
        self.lap_length = road.length if road.periodic else road.length - OPEN_END_MARGIN - self.start
        self.speed_signs, self.lights = world.of_kind("speed"), world.of_kind("light")
        self.lost = False
        self.moved = 0.0                                # metres since the last step

    def _vary_start(self, seed, x, y, heading):
        """Run-to-run variety: light timing, and a start offset of up to 5 cm / 5 degrees."""
        rng = np.random.default_rng([seed, 77])
        for light in self.world.of_kind("light"):
            light.light_phase = float((light.light_phase + rng.uniform(0, light.light_period)) % light.light_period)
        side = rng.uniform(-0.05, 0.05)
        self.body.x, self.body.y = x - math.sin(heading) * side, y + math.cos(heading) * side
        self.body.theta = heading + math.radians(rng.uniform(-5, 5))

    @property
    def laps(self):
        done = (self.progress - self.start) / self.lap_length
        return done if self.road.periodic else min(1.0, done)

    def locate(self):
        """Find the car on its road again after it has moved."""
        s, self.idx, self.e_ct, self.e_psi = self.road.errors(self.body.x, self.body.y, self.body.theta, hint=self.idx)
        moved = s - self.s
        if self.road.periodic:
            moved = (moved + self.road.length / 2) % self.road.length - self.road.length / 2
        self.s, self.progress, self.moved = s, self.progress + moved, moved

    def crossed_red(self, t):
        """Did the car pass a stop line in this step while its light was red?"""
        past = lambda light: (self.s - light.s_line) % self.road.length if self.road.periodic else self.s - light.s_line
        return any(0 <= past(light) < self.moved and light.light_state(t) == "red" for light in self.lights)

    def drive(self, t, duty_l, dir_l, duty_r, dir_r):
        """One control period of motor and body physics (at 200 Hz). Returns wheel speeds and battery voltage."""
        h = C.DT / C.PHYSICS_SUBSTEPS
        for i in range(C.PHYSICS_SUBSTEPS):
            v_l, v_r, volts = self.motors.step(t + i * h, duty_l, dir_l, duty_r, dir_r, h)
            self.body.step(v_l, v_r, h)
        return v_l, v_r, volts

    def truth(self, t):
        """What really happened this step, for the log."""
        body, road, width = self.body, self.road, float(self.road.width_at(self.s))
        self.lost = abs(self.e_ct) > width / 2 + LOST_MARGIN
        limit = posted_limit(road, self.speed_signs, self.progress, self.start)
        return dict(
            x=body.x, y=body.y, theta=body.theta, s=self.s, S_abs=self.progress, laps=self.laps,
            e_ct=self.e_ct, e_psi=self.e_psi, width=width, lost=self.lost, crossed_red=self.crossed_red(t),
            kappa_true=float(road.lane_curvature(self.s + C.KAPPA_LABEL_LOOKAHEAD)),
            kappa_true_win=float(np.mean([road.lane_curvature(self.s + d) for d in np.linspace(0.3, 1.3, 11)])),
            v_act=body.v, omega_act=body.omega, a_lat=body.v * body.omega,
            true_limit_units=limit, true_limit=limit * C.ALPHA_SCALE,
            lights=" ".join(f"TL{o.oid}:{o.light_state(t)[0].upper()}" for o in self.lights))
