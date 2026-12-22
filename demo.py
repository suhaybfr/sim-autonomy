"""The demo. Start this, open the page, press a scenario.

    python demo.py            then open http://127.0.0.1:8050      (--port to change it)

Each scenario is the normal control loop (run.py) with different settings; nothing is pre-recorded.
"""
import argparse

from run import Switches, parse, run
from scripts.drive import Throttle
from sim.viewer import Viewer, settings
from webdash import WebDash

SCENARIOS = [
    dict(id="town", title="Drive through town", options="--track_seed 4",
         text="Drives itself past a red light, a stop sign and a speed limit."),
    dict(id="speeding", title="Stop a speeding driver", options="--track_seed 4 --laps 3", throttle=120,
         text="You hold the accelerator. The car overrules you when a sign, light or bend demands it."),
    dict(id="real_road", title="A real road in Germany", options="--road osm:b500_black_forest",
         text="The shape, limits and signal of the B 500, from OpenStreetMap. Never seen in training."),
    dict(id="failure", title="Where it still fails", options="--track_seed 16",
         text="At about 39 seconds it misses a red light. This is why it is not ready for a real road."),
]


class Interrupted(Exception):
    """Another scenario was chosen while this one was running."""


def play(scenario, web):
    a = parse(["--headless", "--web", *scenario["options"].split()])
    throttle = Throttle(units=scenario["throttle"]) if "throttle" in scenario else None
    switches = Switches()
    web.begin(dict(settings(a), title=scenario["title"], id=scenario["id"]), throttle, switches)
    viewer = Viewer(a, "DEMO", throttle, web=web)

    def show(*step):
        viewer.show(*step)
        if web.chosen:
            raise Interrupted

    print(f"playing: {scenario['title']}")
    try:
        run(a, show, throttle, switches)
    except Interrupted:
        return
    web.finish()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8050)
    web = WebDash(port=ap.parse_args().port, scenarios=[{k: s[k] for k in ("id", "title", "text")} for s in SCENARIOS])
    by_id = {s["id"]: s for s in SCENARIOS}
    try:
        while True:
            play(by_id[web.wait_for_choice()], web)
    except KeyboardInterrupt:
        print("bye")


if __name__ == "__main__":
    main()
