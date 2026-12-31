"""Runs on the Raspberry Pi. You set a speed (W/S/Space or the knob); the signs the laptop sees cap it.

    python3 main.py                 # with the webcam
    python3 main.py --no_camera     # no webcam on the Pi: keyboard, plus limits from the laptop's own camera
"""
import math
import os
import shutil
import signal
import subprocess
import sys
import termios
import threading
import time
import tty

from gpiozero import Device, OutputDevice, RotaryEncoder

import config

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hard_pwm  # noqa: E402  (in the folder above this one)

ENA, IN1, IN2 = 12, 17, 27                     # L298N channel A
CLK, DT = 5, 6                                 # rotary knob
KEY_STEP, KNOB_STEP = 5, 2
LOST_S = 1.0                                   # the laptop's page was driving and went silent this long: stop


def switch_off_when_we_end(*pins):
    """Start a tiny helper that drives the motor pins LOW once this program has ended, even if it crashed.
    Seen on the real Pi: after a crash the pins stay as they were (motor running), and after a normal exit the L298N
    pulls them HIGH. The helper waits on a pipe that closes by itself when this program is gone."""
    if "Mock" in type(Device.pin_factory).__name__:
        return
    if not shutil.which("pinctrl"):
        print("\rWARNING: pinctrl not found. Disconnect the motor battery before closing this program")
        return
    subprocess.Popen(["sh", "-c", f"cat >/dev/null; sleep 0.2; pinctrl set {','.join(map(str, pins))} op dl"],
                     stdin=subprocess.PIPE, start_new_session=True)


class SpeedControl:
    """Motor power = min(what you ask for, the last speed limit) / 120. Safe to call from any thread."""

    def __init__(self):
        self.pwm, self.in1, self.in2 = hard_pwm.motor_pwm(ENA), OutputDevice(IN1), OutputDevice(IN2)
        switch_off_when_we_end(ENA, IN1, IN2)
        self.asked, self.limit = 0.0, config.MAX_SPEED
        self.last_sync = None
        self.lock = threading.RLock()                          # re-entrant: a signal may stop() while we hold it

    def change(self, delta):
        with self.lock:
            self.asked = min(config.MAX_SPEED, max(0.0, self.asked + delta))
            self._apply()

    @staticmethod
    def _checked(name, value):
        number = float(value)
        if not math.isfinite(number) or not 0 <= number <= config.MAX_SPEED:
            raise ValueError(f"{name} must be 0-{config.MAX_SPEED:.0f}, got {value}")
        return number

    def set_limit(self, value):
        limit = self._checked("limit", value)
        with self.lock:
            self.limit = limit
            self._apply()

    def sync(self, asked, limit):
        """The laptop's page takes over: it repeats both numbers all the time, and silence stops the motor."""
        asked, limit = self._checked("asked", asked), self._checked("limit", limit)
        with self.lock:
            if self.last_sync is None:
                threading.Thread(target=self._stop_when_silent, daemon=True).start()
            self.last_sync = time.monotonic()
            if (asked, limit) != (self.asked, self.limit):
                self.asked, self.limit = asked, limit
                self._apply()
            return dict(asked=asked, limit=limit, speed=min(asked, limit), power=self.pwm.value)

    def _stop_when_silent(self):
        while True:
            time.sleep(0.1)
            with self.lock:
                if time.monotonic() - self.last_sync > LOST_S:
                    self.last_sync = None
                    self.stop()
                    print("\rThe laptop's page went away: motor stopped")
                    return

    def stop(self):
        with self.lock:
            self.asked = 0.0
            self.pwm.value = 0
            self.in1.off()
            self.in2.off()

    def _apply(self):
        speed = min(self.asked, self.limit)
        self.in2.off()
        self.in1.value = speed > 0                             # at 0 the driver is off even if the PWM pin misbehaves
        self.pwm.value = speed / config.MAX_SPEED
        print(f"\rasked {self.asked:.0f}, limit {self.limit:.0f} -> speed {speed:.0f}   ")


def main():
    control = SpeedControl()
    signals = (signal.SIGTERM, signal.SIGHUP)                  # `kill`, or the SSH connection dropping

    def leave(*_):
        for s in signals:
            signal.signal(s, signal.SIG_IGN)
        control.stop()                                         # here too: this can interrupt the stop in `finally`
        sys.exit(0)

    for s in signals:
        signal.signal(s, leave)
    knob = RotaryEncoder(CLK, DT, max_steps=0)

    def turned():
        steps, knob.steps = knob.steps, 0
        control.change(steps * KNOB_STEP)

    knob.when_rotated = turned
    terminal = sys.stdin.fileno()
    old_settings = termios.tcgetattr(terminal)
    try:
        tty.setcbreak(terminal)                                # single keys without Enter, and Ctrl+C still works
        from camera import stream
        stream(control.set_limit, use_camera="--no_camera" not in sys.argv, sync_callback=control.sync)
        print("\rW faster, S slower, Space stop, Q quit")
        while True:
            key = sys.stdin.read(1).lower()
            if key == "w":
                control.change(+KEY_STEP)
            elif key == "s":
                control.change(-KEY_STEP)
            elif key == " ":
                control.stop()
            elif key in ("q", ""):
                break
    except KeyboardInterrupt:
        pass
    finally:
        control.stop()                                         # first: the terminal may already be gone
        try:
            termios.tcsetattr(terminal, termios.TCSADRAIN, old_settings)
            print("\rStopped.")
        except (OSError, termios.error):
            pass


if __name__ == "__main__":
    main()
