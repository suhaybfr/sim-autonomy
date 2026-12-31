"""The Raspberry Pi code, on mock pins and with a fake camera."""
import importlib
import os
import subprocess
import sys
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FOLDER = os.path.join(ROOT, "pi", "speed_control")


@pytest.fixture
def pi(monkeypatch):
    """Import the Pi modules by their plain names (config, camera, ...) without disturbing the project's own config."""
    from gpiozero import Device
    from gpiozero.pins.mock import MockFactory, MockPWMPin
    monkeypatch.setattr(Device, "pin_factory", MockFactory(pin_class=MockPWMPin))
    names = ("config", "camera", "main", "server")
    saved = {n: sys.modules.pop(n, None) for n in names}
    monkeypatch.syspath_prepend(FOLDER)
    yield importlib.import_module
    for n in names:
        sys.modules.pop(n, None)
        if saved[n] is not None:
            sys.modules[n] = saved[n]


def test_limit_caps_the_motor(pi):
    control = pi("main").SpeedControl()
    for _ in range(20):
        control.change(+5)
    assert control.pwm.value == pytest.approx(100 / 120)
    control.set_limit("30")
    assert control.pwm.value == pytest.approx(30 / 120)
    control.stop()
    assert control.pwm.value == 0 and not control.in1.value


@pytest.mark.parametrize("bad", ["-5", "nan", "inf", "999", "abc"])
def test_bad_limits_are_rejected_and_change_nothing(pi, bad):
    control, camera = pi("main").SpeedControl(), pi("camera")
    control.change(+60)
    camera.on_speed_received = control.set_limit
    assert camera.app.test_client().get(f"/set_speed?value={bad}").status_code == 400
    assert control.limit == 120 and control.pwm.value == pytest.approx(0.5)
    assert camera.app.test_client().get("/set_speed?value=40").status_code == 200
    assert control.limit == 40


def test_laptop_confirms_then_retries_until_the_pi_answers(pi):
    server = pi("server")
    answers, sent = iter([False, False, True]), []
    sender = server.LimitSender(lambda limit: sent.append(limit) or next(answers))
    sender.update(50)
    sender.update(80)                          # a one-frame misread
    for _ in range(2):
        sender.update(50)
    assert sent == []
    for _ in range(6):
        sender.update(50)
    assert sent == [50, 50, 50]                # two failures, one success, then silence


def test_laptop_uses_the_nearest_confident_sign(pi):
    nearest = pi("server").nearest_limit
    assert nearest([("Speed Limit 30", 0.9, 80), ("Speed Limit 90", 0.9, 40), ("Speed Limit 10", 0.3, 200)]) == 30
    assert nearest([("Stop", 0.9, 80)]) is None


def test_camera_survives_a_dropped_frame(pi, monkeypatch):
    import numpy as np
    camera = pi("camera")
    reads = iter([(True, np.zeros((8, 8, 3), np.uint8)), (False, None), (True, np.full((8, 8, 3), 255, np.uint8))])

    class FakeCapture:
        def set(self, *_): pass
        def release(self): pass
        def read(self):
            try:
                return next(reads)
            except StopIteration:
                raise SystemExit                # ends the capture loop
    monkeypatch.setattr(camera.cv2, "VideoCapture", lambda _: FakeCapture())
    monkeypatch.setattr(camera.time, "sleep", lambda _: None)
    with pytest.raises(SystemExit):
        camera.capture()
    assert camera.cv2.imdecode(np.frombuffer(camera.newest, np.uint8), 1).mean() > 250     # the frame AFTER the failure


def test_hil_server_stops_the_motor_when_killed():
    code = ("import sys, atexit; sys.argv = ['hil_server.py', '--mock', '--host', '127.0.0.1', '--port', '5077'];"
            "sys.path.insert(0, 'pi'); import hil_server as h; real = h.HilWheel.close;"
            "h.HilWheel.close = lambda self: (real(self), print('MOTOR STOPPED', flush=True)); h.main()")
    p = subprocess.Popen([sys.executable, "-c", code], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    assert "[hil]" in p.stdout.readline()
    time.sleep(0.5)
    p.terminate()
    assert "MOTOR STOPPED" in p.communicate(timeout=5)[0]



KEYBOARD_RUN = """
import sys
sys.path.insert(0, "pi/speed_control")
sys.argv = ["main.py", "--no_camera"]
from gpiozero import Device
from gpiozero.pins.mock import MockFactory, MockPWMPin
Device.pin_factory = MockFactory(pin_class=MockPWMPin)
import main
real_stop = main.SpeedControl.stop
def stop(control):
    before = control.pwm.value
    real_stop(control)
    with open(LOG, "a") as f:
        f.write(f"{before:.2f} {control.pwm.value:.2f}")
main.SpeedControl.stop = stop
main.main()
"""


@pytest.mark.parametrize("ending", ["q", "hangup"])
def test_keyboard_motor_test_always_stops_the_motor(ending, tmp_path):
    """main.py --no_camera in a real terminal: W drives the motor; Q or a lost SSH connection stops it."""
    import pty
    log = tmp_path / "pwm.txt"
    pid, terminal = pty.fork()
    if pid == 0:
        os.chdir(ROOT)
        os.execv(sys.executable, [sys.executable, "-c", f"LOG = {str(log)!r}\n" + KEYBOARD_RUN])
    seen = b""

    def wait_for(text):
        nonlocal seen
        while text not in seen:
            seen += os.read(terminal, 1024)
    wait_for(b"Q quit")
    os.write(terminal, b"w" * 12)               # 12 x 5 = 60 of 120
    wait_for(b"asked 60")
    if ending == "q":
        os.write(terminal, b"q")
        wait_for(b"Stopped.")
    os.close(terminal)
    os.waitpid(pid, 0)
    assert log.exists(), "stop() never finished: the motor would still be running"
    assert log.read_text().startswith("0.50 0.00")


def test_laptop_page_drives_the_motor_and_silence_stops_it(pi):
    import time
    control, camera = pi("main").SpeedControl(), pi("camera")
    camera.on_sync = control.sync
    client = camera.app.test_client()
    assert client.get("/sync?asked=120&limit=60").get_json() == dict(asked=120, limit=60, speed=60, power=0.5)
    assert control.in1.value == 1
    assert client.get("/sync?asked=nan&limit=60").status_code == 400 and client.get("/sync").status_code == 400
    client.get("/sync?asked=0&limit=60")
    assert control.in1.value == 0 and control.pwm.value == 0                # speed 0 switches the driver off as well
    client.get("/sync?asked=120&limit=120")
    time.sleep(1.4)
    assert control.pwm.value == 0 and control.in1.value == 0 and control.asked == 0
    assert client.get("/sync?asked=60&limit=120").get_json()["speed"] == 60    # and it can take over again
