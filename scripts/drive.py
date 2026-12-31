"""Driver mode: YOU set the speed, the car steers itself and refuses to break the rules.

    python scripts/drive.py --seed 4 --web           # W faster, S slower, Space stop (web page or window)
    python scripts/drive.py --road osm:b500_black_forest
    python scripts/drive.py --headless --throttle "0:120,20:40" --csv out.csv      # scripted: 120 at 0 s, 40 at 20 s

It is the same loop as run.py; your throttle simply takes the place of the CNN's speed. Units are the Pi's: 0-120.
Window keys: W/S/Space throttle, P pause, G show ground truth, Q quit.

With the real motor (pi/hil_server.py running on the Pi), the left wheel's PWM also goes to the Pi:
    python scripts/drive.py --hil left --pi_url http://192.168.1.22:5000 --motor_calib results/hil/calib_left.json
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config as C
from control.hil import DEFAULT_URL, HilStream
from run import Options, common_options, run_and_show

STEP_UNITS = 5   # one key press, as on the Pi


class Throttle:
    """The driver's requested speed (0-120), from key presses or from a script like "0:60,20:120"."""

    def __init__(self, script=None, units=0.0):
        self.units, self.steps = units, 0
        self.script = sorted(tuple(map(float, part.split(":"))) for part in script.split(",")) if script else None

    def __call__(self):
        if self.script:
            now = self.steps * C.DT
            self.units = [units for start, units in self.script if start <= now + 1e-9][-1]
            self.steps += 1
        return self.units

    def set(self, units):
        self.units = min(C.X_MAX, max(0.0, float(units)))

    def key(self, key):
        if key in ("w", "s", " ") and not self.script:
            self.set({"w": self.units + STEP_UNITS, "s": self.units - STEP_UNITS, " ": 0.0}[key])


def main():
    ap = common_options(__doc__)
    ap.set_defaults(laps=3, max_time=600)
    ap.add_argument("--seed", dest="track_seed", type=int, default=7, help="which random track")
    ap.add_argument("--throttle", help="scripted throttle 'seconds:units,...' instead of the keyboard")
    ap.add_argument("--hil", choices=["left"], help="also drive the real left motor on the Pi")
    ap.add_argument("--pi_url", default=DEFAULT_URL)
    ap.add_argument("--motor_calib", help="measured motor data from scripts/calibrate_motor.py")
    a = ap.parse_args(namespace=Options(seed=0))
    if a.headless and not (a.throttle or a.web):
        ap.error("--headless needs --throttle or --web, or there is no way to drive")
    if a.motor_calib:
        from control.motor_calib import load_calibration
        print("motor calibration:", load_calibration(a.motor_calib)["left"])
    hil = HilStream(a.pi_url) if a.hil else None
    if hil:
        try:
            print("Pi:", hil.status())
        except OSError:                                        # every `requests` connection error is an OSError
            raise SystemExit(f"The motor program is not answering at {a.pi_url}.\n"
                             "Start it on the Pi first (python3 hil_server.py), leave it open, then run this again.")
    try:
        run_and_show(a, "DRIVER", Throttle(a.throttle), hil)
    finally:
        if hil:
            hil.stop()
            print(f"HIL: {hil.ok}/{hil.sent} commands answered, {hil.miss} missed")


if __name__ == "__main__":
    main()
