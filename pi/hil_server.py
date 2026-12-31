"""Hardware-in-the-loop server for the Raspberry Pi: the laptop sim sends the LEFT wheel's PWM duty + direction every
control step; this drives a real motor on L298N channel A with the same gpiozero devices and pins as
raspberry-pi/main.py, and (optionally) measures the wheel speed with an LM393 slot sensor.

Copy this file and hard_pwm.py to the Pi and run it INSTEAD of main.py (both would claim GPIO 12/17/27):

    python hil_server.py                         # Flask on 0.0.0.0:5000, /wheel endpoint, no speed sensor
    python hil_server.py --servo_pin 25          # plus an SG90 servo whose arrow shows the steering direction
    python hil_server.py --servo_pin 25 --servo_test   # centre the servo (to fit the arrow), sweep it, and exit
    python hil_server.py --enc_pin 24 --slots 20 # with an LM393 speed sensor on GPIO 24, 20-slot encoder disc
    python hil_server.py --with_camera           # reuse the existing Flask app in camera.py (video stream +
                                                 #   /set_speed keep working; /wheel is added to the same app)
On a PC, for testing without hardware (gpiozero mock pins; --emulate adds a SIMULATED motor + encoder test double whose
pulses are fake and only meant to test this code path):
    python hil_server.py --mock --enc_pin 24 --emulate --host 127.0.0.1 --port 5055

Endpoints
  GET /wheel?duty=<0..1>&dir=<1|-1|0>&seq=<n>  apply the command; JSON reply with measured rpm (if a sensor is fitted)
             &turn=<-1..1>                      optional: steering arrow, +1 = full left, -1 = full right
  GET /pulses?since=<t_pi>                      raw encoder pulse timestamps (Pi clock, s) for calibration
  GET /status                                   configuration and state
  GET /stop                                     duty 0, both direction pins low
Watchdog: if no /wheel command arrives for --watchdog_s (default 0.3 s) the motor is stopped (duty 0, pins low).

Written for Python 3.9+ and gpiozero 2.0 (the Pi's versions in raspberry-pi/requirements.txt).
"""
import argparse
import collections
import math
import shutil
import signal
import subprocess
import threading
import time

from flask import Flask, jsonify, request
from gpiozero import Device

import hard_pwm

ENA, IN1, IN2 = 12, 17, 27   # raspberry-pi/main.py: left motor = L298N channel A
PWM_FREQ_HZ = 100            # main.py does not set it -> gpiozero PWMOutputDevice default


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


class SteeringArrow:
    """SG90 servo with an arrow on it. It shows which way the robot is turning; the robot itself has no steering wheel.
    Pulses are switched off once the arrow has arrived, so an idle SG90 does not buzz."""
    MAX_DEG = 60.0
    SPEED = 240.0          # deg/s, slower than the servo itself, so it glides
    MIN_STEP = 2.0         # deg, ignore smaller changes
    LOST_S = 1.0           # no command for this long -> back to the centre
    REST_S = 0.4           # keep the pulses on this long after the last movement

    def __init__(self, pin, flip=False):
        self.sign = -1 if flip else 1
        self.target = self.angle = 0.0
        self.last_cmd = self.last_tick = self.moved = time.monotonic()
        self.servo = hard_pwm.servo(pin)

    def point(self, turn):
        turn = float(turn)
        if not math.isfinite(turn):
            raise ValueError("turn must be a number from -1 to 1")
        self.target = self.MAX_DEG * min(1.0, max(-1.0, turn))
        self.last_cmd = time.monotonic()

    def tick(self):
        """Called every 10 ms by the watchdog thread; the only place that moves the servo."""
        now = time.monotonic()
        dt, self.last_tick = now - self.last_tick, now
        if now - self.last_cmd > self.LOST_S:
            self.target = 0.0
        gap = self.target - self.angle
        moving = now - self.moved < 0.05
        if abs(gap) >= self.MIN_STEP or (gap and (moving or self.target == 0)):
            limit = self.SPEED * min(dt, 0.05)
            self.angle += min(limit, max(-limit, gap))
            self.servo.angle = self.sign * self.angle
            self.moved = now
        elif now - self.moved > self.REST_S and self.servo.angle is not None:
            self.servo.detach()

    def close(self):
        self.servo.angle = 0                             # leave it straight ahead for the next start
        time.sleep(self.REST_S)
        self.servo.close()


class HilWheel:
    def __init__(self, enc_pin=None, slots=20, window_s=0.25, watchdog_s=0.3, min_pulse_dt=0.0005, enc_pull_up=False,
                 servo_pin=None, servo_flip=False):
        from gpiozero import DigitalInputDevice, OutputDevice
        self.pwm = hard_pwm.motor_pwm(ENA)
        self.in1, self.in2 = OutputDevice(IN1), OutputDevice(IN2)
        switch_off_when_we_end(ENA, IN1, IN2, *([] if servo_pin is None else [servo_pin]))
        self.arrow = None if servo_pin is None else SteeringArrow(servo_pin, servo_flip)
        self.slots, self.window_s, self.watchdog_s, self.min_pulse_dt = slots, window_s, watchdog_s, min_pulse_dt
        self.lock = threading.Lock()
        self.duty, self.direction = 0.0, 0
        self.last_cmd = None
        self.watchdog_trips = 0
        self.pulses = collections.deque(maxlen=50000)   # time.monotonic() of each counted pulse
        self.pulses_total = 0
        self.enc = None
        if enc_pin is not None:
            self.enc = DigitalInputDevice(enc_pin, pull_up=enc_pull_up)
            self.enc.when_activated = self._pulse
        self._stop_evt = threading.Event()
        self._wd = threading.Thread(target=self._watchdog, daemon=True)
        self._wd.start()

    # ---------------------------------------------------------------- encoder
    def _pulse(self, *_):
        t = time.monotonic()
        with self.lock:
            if self.pulses and t - self.pulses[-1] < self.min_pulse_dt:   # LM393 edge chatter
                return
            self.pulses.append(t)
            self.pulses_total += 1

    def rpm(self, now=None):
        """Wheel rpm from the pulses in the last window (period-based when >= 2 pulses), 0 if none. Unsigned."""
        if self.enc is None:
            return None
        now = time.monotonic() if now is None else now
        recent = []
        with self.lock:                                  # newest first, so we stop early: scanning all 50000 stored pulses
            for p in reversed(self.pulses):              # every step would hold the lock and make the encoder miss pulses
                if now - p > self.window_s:
                    break
                recent.append(p)
        recent.reverse()
        if len(recent) >= 2 and recent[-1] > recent[0]:
            return 60.0 * (len(recent) - 1) / self.slots / (recent[-1] - recent[0])
        if len(recent) == 1:
            return 60.0 / self.slots / self.window_s
        return 0.0

    # ---------------------------------------------------------------- motor
    def apply(self, duty, direction):
        duty = min(1.0, max(0.0, float(duty)))
        direction = int(direction)
        if direction not in (-1, 0, 1):
            raise ValueError("dir must be -1, 0 or 1")
        with self.lock:
            if direction == 0:
                duty = 0.0
            if direction != self.direction:
                self.pwm.value = 0.0                     # never flip direction with the old power still applied
            if direction == 1:
                self.in1.on(); self.in2.off()           # forward, as main.py
            elif direction == -1:
                self.in1.off(); self.in2.on()
            else:
                self.in1.off(); self.in2.off()
            self.pwm.value = duty
            self.duty, self.direction = duty, direction
            self.last_cmd = time.monotonic()

    def stop(self):
        with self.lock:
            self._stop_locked()

    def _stop_locked(self):
        self.pwm.value = 0.0
        self.in1.off(); self.in2.off()
        self.duty, self.direction = 0.0, 0

    def _watchdog(self):
        while not self._stop_evt.wait(0.01):
            with self.lock:                              # check and stop together, or a command arriving between is cancelled
                late = self.last_cmd is not None and time.monotonic() - self.last_cmd > self.watchdog_s
                tripped = late and self.direction != 0
                if tripped:
                    self._stop_locked()
                    self.watchdog_trips += 1
            if tripped:
                print(f"[hil] watchdog: no command for {self.watchdog_s * 1000:.0f} ms -> motor stopped", flush=True)
            if self.arrow:
                self.arrow.tick()

    def close(self):
        self._stop_evt.set()
        self.stop()
        if self.arrow:
            self._wd.join(1.0)                           # the watchdog thread moves the arrow: let it finish first
            self.arrow.close()
        for dev in (self.pwm, self.in1, self.in2, self.enc):
            if dev is not None:
                dev.close()


class MotorEmulator(threading.Thread):
    """TEST DOUBLE for running without a Pi: a first-order motor with a duty deadzone whose shaft drives the MOCK encoder
    pin. Its pulses are simulated, not measured. Used only with --mock --emulate and in tests/test_hil.py."""

    def __init__(self, wheel, enc_pin, u_min=0.2, tau=0.1, rpm_max=180.0, dt=0.0005):
        super().__init__(daemon=True)
        from gpiozero import Device
        self.wheel, self.pin = wheel, Device.pin_factory.pin(enc_pin)
        self.u_min, self.tau, self.rpm_max, self.dt = u_min, tau, rpm_max, dt
        self.rpm_true, self._phase, self._run = 0.0, 0.0, True

    def run(self):
        t_prev = time.monotonic()
        while self._run:
            time.sleep(self.dt)
            t = time.monotonic()
            dt, t_prev = t - t_prev, t
            d, dr = self.wheel.duty, self.wheel.direction
            ss = 0.0 if dr == 0 or d <= self.u_min else self.rpm_max * (d - self.u_min) / (1 - self.u_min)
            self.rpm_true += (ss - self.rpm_true) * (1 - math.exp(-dt / self.tau))
            self._phase += self.rpm_true / 60.0 * self.wheel.slots * dt
            while self._phase >= 1.0:
                self._phase -= 1.0
                self.pin.drive_high()
                self.pin.drive_low()

    def stop(self):
        self._run = False


def register_routes(app, wheel):
    @app.route("/wheel")
    def wheel_cmd():
        try:
            duty = float(request.args.get("duty", 0.0))
            direction = int(request.args.get("dir", 0))
            wheel.apply(duty, direction)
            if wheel.arrow and "turn" in request.args:
                wheel.arrow.point(request.args["turn"])
        except (TypeError, ValueError) as e:
            return jsonify(ok=False, error=str(e)), 400
        return jsonify(ok=True, seq=request.args.get("seq"), duty=wheel.duty, dir=wheel.direction, rpm=wheel.rpm(),
                       pulses_total=wheel.pulses_total, t_pi=time.monotonic(), watchdog_trips=wheel.watchdog_trips,
                       encoder=wheel.enc is not None, arrow_deg=wheel.arrow and wheel.arrow.angle)

    @app.route("/pulses")
    def pulses():
        try:
            since = float(request.args.get("since", 0.0))
        except ValueError as e:
            return jsonify(ok=False, error=str(e)), 400
        with wheel.lock:
            ts = [p for p in wheel.pulses if p > since]
        return jsonify(ok=True, t_pi=time.monotonic(), slots=wheel.slots, pulses=ts)

    @app.route("/status")
    def status():
        return jsonify(ok=True, pins=dict(ENA=ENA, IN1=IN1, IN2=IN2), pwm_hz=PWM_FREQ_HZ, duty=wheel.duty,
                       dir=wheel.direction, encoder=wheel.enc is not None, slots=wheel.slots,
                       watchdog_s=wheel.watchdog_s, watchdog_trips=wheel.watchdog_trips, rpm=wheel.rpm(),
                       t_pi=time.monotonic(), servo=wheel.arrow is not None)

    @app.route("/stop")
    def stop():
        wheel.stop()
        return jsonify(ok=True)


def create_app(enc_pin=None, slots=20, watchdog_s=0.3, mock=False, emulate=False, emu_kwargs=None, app=None,
               servo_pin=None, servo_flip=False):
    if mock:
        from gpiozero import Device
        from gpiozero.pins.mock import MockFactory, MockPWMPin
        Device.pin_factory = MockFactory(pin_class=MockPWMPin)
    wheel = HilWheel(enc_pin=enc_pin, slots=slots, watchdog_s=watchdog_s, servo_pin=servo_pin, servo_flip=servo_flip)
    app = app or Flask(__name__)
    register_routes(app, wheel)
    emu = None
    if emulate:
        if not (mock and enc_pin is not None):
            raise SystemExit("--emulate needs --mock and --enc_pin")
        emu = MotorEmulator(wheel, enc_pin, **(emu_kwargs or {}))
        emu.start()
    return app, wheel, emu


def servo_test(arrow):
    arrow.LOST_S = math.inf
    arrow.REST_S, rest = math.inf, arrow.REST_S          # keep holding while the arrow is pushed on
    input("The servo is centred. Push the arrow on so it points STRAIGHT AHEAD, then press Enter. ")
    arrow.REST_S = rest
    for name, turn in (("LEFT", 1), ("straight", 0), ("RIGHT", -1), ("straight", 0)):
        print("Now pointing", name, flush=True)
        arrow.point(turn)
        time.sleep(1.5)
    print("If left and right were swapped, add --servo_flip.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="0.0.0.0", help="0.0.0.0 on the Pi; 127.0.0.1 for local tests")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--enc_pin", type=int, default=None, help="LM393 speed-sensor output GPIO (BCM), e.g. 24")
    ap.add_argument("--slots", type=int, default=20, help="slots per encoder disc")
    ap.add_argument("--watchdog_s", type=float, default=0.3)
    ap.add_argument("--servo_pin", type=int, help="SG90 signal GPIO (BCM), 25 = Pi pin 22: an arrow shows the steering direction")
    ap.add_argument("--servo_flip", action="store_true", help="swap left and right on the arrow")
    ap.add_argument("--servo_test", action="store_true", help="centre the servo, sweep it left and right, and exit")
    ap.add_argument("--with_camera", action="store_true", help="add /wheel to the existing camera.py Flask app")
    ap.add_argument("--mock", action="store_true", help="gpiozero mock pins (PC testing)")
    ap.add_argument("--emulate", action="store_true", help="with --mock: simulated motor+encoder test double")
    a = ap.parse_args()
    if a.servo_test and a.servo_pin is None:
        ap.error("--servo_test needs --servo_pin")
    # `kill` or a service stop must also reach the `finally` blocks below, or the PWM pin can stay on with the motor running
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(0)))
    if a.with_camera:
        import camera  # the existing raspberry-pi/camera.py (opens the webcam on import)
        app, wheel, _ = create_app(a.enc_pin, a.slots, a.watchdog_s, a.mock, a.emulate, app=camera.app,
                                   servo_pin=a.servo_pin, servo_flip=a.servo_flip)
        camera.stream(lambda speed: print(f"/set_speed {speed} (ignored in HIL mode)", flush=True))
        print(f"[hil] /wheel added to camera.py's app on port 5000; video stream unchanged", flush=True)
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
        finally:
            wheel.close()
        return
    app, wheel, emu = create_app(a.enc_pin, a.slots, a.watchdog_s, a.mock, a.emulate, servo_pin=a.servo_pin, servo_flip=a.servo_flip)
    if a.servo_test:
        try:
            servo_test(wheel.arrow)
        finally:
            wheel.close()
        return
    print(f"[hil] ENA={ENA} IN1={IN1} IN2={IN2} pwm={PWM_FREQ_HZ} Hz encoder={'GPIO %d, %d slots' % (a.enc_pin, a.slots) if a.enc_pin is not None else 'none'} "
          f"servo={'none' if a.servo_pin is None else f'GPIO {a.servo_pin}'} "
          f"watchdog={a.watchdog_s * 1000:.0f} ms{' [MOCK PINS]' if a.mock else ''}{' [EMULATED MOTOR - test double]' if a.emulate else ''}",
          flush=True)
    from werkzeug.serving import WSGIRequestHandler
    WSGIRequestHandler.protocol_version = "HTTP/1.1"      # keep the connection open: half the delay per command
    try:
        app.run(host=a.host, port=a.port, debug=False, use_reloader=False, threaded=True)
    finally:
        wheel.close()
        if emu:
            emu.stop()


if __name__ == "__main__":
    main()
