"""Runs on the Raspberry Pi. You set a speed (W/S/Space or the knob); the signs the laptop sees cap it."""
import math
import signal
import sys
import termios
import threading
import tty

from gpiozero import OutputDevice, PWMOutputDevice, RotaryEncoder

import config

ENA, IN1, IN2 = 12, 17, 27                     # L298N channel A
CLK, DT = 5, 6                                 # rotary knob
KEY_STEP, KNOB_STEP = 5, 2


class SpeedControl:
    """Motor power = min(what you ask for, the last speed limit) / 120. Safe to call from any thread."""

    def __init__(self):
        self.pwm, self.in1, self.in2 = PWMOutputDevice(ENA), OutputDevice(IN1), OutputDevice(IN2)
        self.asked, self.limit = 0.0, config.MAX_SPEED
        self.lock = threading.Lock()

    def change(self, delta):
        with self.lock:
            self.asked = min(config.MAX_SPEED, max(0.0, self.asked + delta))
            self._apply()

    def set_limit(self, value):
        limit = float(value)
        if not math.isfinite(limit) or not 0 <= limit <= config.MAX_SPEED:
            raise ValueError(f"limit must be 0-{config.MAX_SPEED:.0f}, got {value}")
        with self.lock:
            self.limit = limit
            self._apply()

    def stop(self):
        with self.lock:
            self.asked = 0.0
            self.pwm.value = 0
            self.in1.off()
            self.in2.off()

    def _apply(self):
        speed = min(self.asked, self.limit)
        self.in1.on()
        self.in2.off()
        self.pwm.value = speed / config.MAX_SPEED
        print(f"\rasked {self.asked:.0f}, limit {self.limit:.0f} -> speed {speed:.0f}   ")


def main():
    from camera import stream
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))      # `kill` must also stop the motor (see `finally`)
    control = SpeedControl()
    knob = RotaryEncoder(CLK, DT, max_steps=0)

    def turned():
        steps, knob.steps = knob.steps, 0
        control.change(steps * KNOB_STEP)

    knob.when_rotated = turned
    terminal = sys.stdin.fileno()
    old_settings = termios.tcgetattr(terminal)
    try:
        tty.setcbreak(terminal)                                # single keys without Enter, and Ctrl+C still works
        stream(control.set_limit)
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
        control.stop()
        termios.tcsetattr(terminal, termios.TCSADRAIN, old_settings)
        print("\rStopped.")


if __name__ == "__main__":
    main()
