"""Motor and servo pulses from the Pi's own PWM hardware (GPIO 12 = channel 0, GPIO 13 = channel 1).

Why not gpiozero's PWM: on Debian 13 it uses lgpio's software PWM, and on 29 Dec 2026 its thread froze on the real Pi after a
few minutes. The servo went dead and the motor's ENA pin stayed HIGH (full power, whatever speed was asked for).

Until this is switched on, gpiozero's PWM is still used. To switch it on, move the servo to GPIO 13 (Pi pin 33), add this line to /boot/firmware/config.txt and restart the Pi:
    dtoverlay=pwm-2chan,pin=12,func=4,pin2=13,func2=4
"""
import os
import subprocess
import time

from gpiozero import AngularServo, Device, PWMOutputDevice

CHIP = "/sys/class/pwm/pwmchip0"
CHANNEL = {12: 0, 13: 1}


def available(pin):
    return pin in CHANNEL and os.path.isdir(CHIP) and "Mock" not in type(Device.pin_factory).__name__


class HardPWM:
    def __init__(self, pin, hz):
        self.path, self.period = f"{CHIP}/pwm{CHANNEL[pin]}", round(1e9 / hz)
        if not os.path.isdir(self.path):
            with open(f"{CHIP}/export", "w") as f:
                f.write(str(CHANNEL[pin]))
        self._write("duty_cycle", 0, wait=2.0)                     # a new channel takes a moment to become writable
        self._write("period", self.period)
        self._write("enable", 1)
        subprocess.run(["pinctrl", "set", str(pin), "a0"], check=True)   # connect the pin to the PWM hardware
        self._value = 0.0

    def _write(self, name, number, wait=0.0):
        end = time.monotonic() + wait
        while True:
            try:
                with open(f"{self.path}/{name}", "w") as f:
                    f.write(str(number))
                return
            except PermissionError:
                if time.monotonic() > end:
                    raise
                time.sleep(0.05)

    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, fraction):
        self._write("duty_cycle", round(self.period * min(1.0, max(0.0, fraction))))
        self._value = fraction

    def close(self):
        self.value = 0.0


class HardServo:
    """The parts of gpiozero's AngularServo that we use, for an SG90: -90..90 degrees = 0.5..2.4 ms."""

    def __init__(self, pin):
        self.pwm = HardPWM(pin, 50)
        self.angle = 0

    @property
    def angle(self):
        return self._angle

    @angle.setter
    def angle(self, degrees):
        ms = 0.0 if degrees is None else 0.5 + (min(90, max(-90, degrees)) + 90) / 180 * 1.9
        self.pwm.value = ms / 20
        self._angle = degrees

    def detach(self):
        self.angle = None                                         # no pulses: the servo rests

    def close(self):
        self.pwm.close()


def motor_pwm(pin):
    return HardPWM(pin, 100) if available(pin) else PWMOutputDevice(pin, frequency=100)


def servo(pin):
    if available(pin):
        return HardServo(pin)
    return AngularServo(pin, initial_angle=0, min_angle=-90, max_angle=90, min_pulse_width=0.0005, max_pulse_width=0.0024)
