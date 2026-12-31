"""The live speed-sign page's link to the Pi (a fake Pi, no camera)."""
import subprocess
import sys
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = """
import signs_demo as m
sent, status = [], [404]
class Reply:
    def __init__(self, asked): self.asked, self.status_code = asked, status[0]
    def raise_for_status(self):
        if self.status_code != 200: raise m.requests.HTTPError()
    def json(self): return dict(speed=self.asked)
class Session:
    def get(self, url, params, timeout): sent.append(params["asked"]); return Reply(params["asked"])
m.requests.Session = Session
demo = m.Demo("http://pi")
steps = iter(range(100))
def sleep(_):
    n = next(steps)
    if n == 3:
        assert demo.wrong_program and not demo.pi_ok
        demo.ask(95); status[0] = 200                  # the driver asks while there is no Pi, then it connects
    if n == 4:
        assert demo.pi_ok and demo.asked == 0 and max(sent) == 0
        demo.ask(60)
    if n == 5:
        assert sent[-1] == 60
        raise SystemExit(0)
m.time.sleep = sleep
demo.talk_to_pi()
"""


def test_motor_never_starts_by_surprise_when_the_pi_connects():
    subprocess.run([sys.executable, "-c", CODE], cwd=ROOT, check=True)      # own process: `config` differs from the simulator's
