"""Actuation through gpiozero on MOCK pins (brief Phase 5), on the same pins as the Pi code (+ the right-motor pins the
user chose): PWMOutputDevice on ENA/ENB, OutputDevice on IN1..IN4. The simulator reads the duties and directions back
FROM THE PINS, so the motor model only ever sees what gpiozero actually set.
"""
from gpiozero import Device, OutputDevice, PWMOutputDevice
from gpiozero.pins.mock import MockFactory, MockPWMPin

import config as C
from control.actuation import direction_to_pins
from sim.motor import pins_to_direction


class MockGpioActuator:
    def __init__(self):
        if not isinstance(Device.pin_factory, MockFactory):
            Device.pin_factory = MockFactory(pin_class=MockPWMPin)
        f = C.PWM_FREQ_HZ
        self.ena, self.enb = PWMOutputDevice(C.PIN_ENA, frequency=f), PWMOutputDevice(C.PIN_ENB, frequency=f)
        self.in1, self.in2 = OutputDevice(C.PIN_IN1), OutputDevice(C.PIN_IN2)
        self.in3, self.in4 = OutputDevice(C.PIN_IN3), OutputDevice(C.PIN_IN4)

    def apply(self, duty_l, dir_l, duty_r, dir_r):
        for pwm, a, b, duty, d in ((self.ena, self.in1, self.in2, duty_l, dir_l), (self.enb, self.in3, self.in4, duty_r, dir_r)):
            pa, pb = direction_to_pins(d)
            a.value, b.value = pa, pb
            pwm.value = duty if d != 0 else 0.0

    def stop(self):
        self.apply(0.0, 0, 0.0, 0)

    def read(self):
        """Read the pins back (what the L298N would see): (duty_L, dir_L, duty_R, dir_R)."""
        pin = Device.pin_factory.pin
        return (float(pin(C.PIN_ENA).state), pins_to_direction(int(pin(C.PIN_IN1).state), int(pin(C.PIN_IN2).state)),
                float(pin(C.PIN_ENB).state), pins_to_direction(int(pin(C.PIN_IN3).state), int(pin(C.PIN_IN4).state)))

    def close(self):
        for dev in (self.ena, self.enb, self.in1, self.in2, self.in3, self.in4):
            dev.close()
