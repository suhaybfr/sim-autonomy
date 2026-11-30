"""Calibrate the real LEFT motor through pi/hil_server.py (needs the LM393 speed sensor).

1. Static sweep: duty 0 -> 1 -> 0 in steps, holding each level (commands are re-sent every 50 ms so the Pi watchdog never
   trips); the mean measured rpm over the second half of each hold gives the steady-state curve -> u_min, rpm at full duty.
2. Step responses: from rest to each duty in --steps, --repeats times; the encoder pulse timestamps (Pi clock) are fitted
   with a first-order response -> time constant tau (+ dead time).
Writes a calibration JSON (load it into the simulator with --motor_calib) and a plot.

    python scripts/calibrate_motor.py --pi_url http://192.168.1.22:5000 --battery_v 6.2
    # test against the mock server (simulated motor test double):
    python pi/hil_server.py --mock --enc_pin 24 --emulate --host 127.0.0.1 --port 5055 &
    python scripts/calibrate_motor.py --pi_url http://127.0.0.1:5055 --hold 0.6 --duty_step 0.05
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np

import config as C
from control.hil import HilClient
from control.motor_calib import fit_static, fit_step, pulses_to_rpm, rpm_to_v


def hold(cli, duty, direction, seconds, period=0.05):
    """Keep commanding (duty, direction) for `seconds`; returns the replies."""
    out, t_end = [], time.perf_counter() + seconds
    while time.perf_counter() < t_end:
        t0 = time.perf_counter()
        r = cli.send(duty, direction)
        if r.get("ok"):
            out.append(r)
        time.sleep(max(0.0, period - (time.perf_counter() - t0)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pi_url", default="http://192.168.1.22:5000")
    ap.add_argument("--duty_step", type=float, default=0.02)
    ap.add_argument("--hold", type=float, default=1.0, help="seconds per duty level")
    ap.add_argument("--steps", default="0.5,0.8", help="duty levels for step responses")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--battery_v", type=float, default=C.BATTERY_V_FRESH, help="battery voltage during calibration")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "hil", "calib_left.json"))
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    cli = HilClient(a.pi_url, timeout=0.5)
    st = cli.status()
    if not st.get("encoder"):
        sys.exit("the Pi reports no speed sensor: start hil_server.py with --enc_pin")
    slots = st["slots"]
    print(f"Pi: {st}")

    # ---- 1. static sweep up and down
    levels = np.round(np.arange(0, 1 + 1e-9, a.duty_step), 4)
    sweep = []
    try:
        for direction_label, seq in (("up", levels), ("down", levels[::-1])):
            for d in seq:
                rep = hold(cli, float(d), 1, a.hold)
                rpms = [r["rpm"] for r in rep[len(rep) // 2:] if r.get("rpm") is not None]
                sweep.append(dict(sweep=direction_label, duty=float(d), rpm=float(np.mean(rpms)) if rpms else float("nan")))
                print(f"  {direction_label:4s} duty {d:.2f}: {sweep[-1]['rpm']:6.1f} rpm")
        hold(cli, 0.0, 0, 1.5)
        up = [s for s in sweep if s["sweep"] == "up"]
        static = fit_static([s["duty"] for s in up], [s["rpm"] for s in up])
        down = [s for s in sweep if s["sweep"] == "down" and s["rpm"] > 0.05 * static["rpm_full"]]
        static["stall_duty_down"] = float(min(s["duty"] for s in down)) if down else None

        # ---- 2. step responses
        steps = []
        for target in [float(x) for x in a.steps.split(",")]:
            for k in range(a.repeats):
                hold(cli, 0.0, 0, 1.5)
                r0 = cli.send(target, 1)
                t_cmd = r0["t_pi"]
                hold(cli, target, 1, 1.5)
                ts = cli.s.get(cli.url + "/pulses", params=dict(since=t_cmd - 0.05), timeout=2.0).json()["pulses"]
                fit = fit_step(ts, t_cmd, slots)
                steps.append(dict(target=target, rep=k, t_cmd=t_cmd, pulses=ts, **fit))
                print(f"  step 0 -> {target:.2f} #{k}: tau {fit['tau'] * 1000:.0f} ms, dead time {fit['dead_time'] * 1000:.0f} ms, "
                      f"rpm_ss {fit['rpm_ss']:.0f}, rmse {fit['rmse_rpm']:.1f} rpm")
    finally:
        cli.stop()

    tau = float(np.median([s["tau"] for s in steps]))
    cal = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), pi_url=a.pi_url, slots=slots, battery_v=a.battery_v,
               wheel_radius=C.WHEEL_RADIUS,
               left=dict(u_min=static["u_min"], tau=tau, rpm_full=static["rpm_full"], v_full=rpm_to_v(static["rpm_full"]),
                         r2_static=static["r2"], breakaway_duty=static["breakaway_duty"],
                         stall_duty_down=static["stall_duty_down"],
                         tau_all=[s["tau"] for s in steps], dead_time_median=float(np.median([s["dead_time"] for s in steps]))),
               sweep=sweep, steps=[{k: v for k, v in s.items()} for s in steps])
    json.dump(cal, open(a.out, "w"), indent=1)
    L = cal["left"]
    print(f"\nleft motor: u_min {L['u_min']:.3f} (brief assumed {C.U_MIN['L']}), tau {L['tau'] * 1000:.0f} ms (brief {C.MOTOR_TAU * 1000:.0f}), "
          f"full speed {L['rpm_full']:.0f} rpm = {L['v_full']:.2f} m/s at {a.battery_v} V (sim assumes {C.V_WHEEL_FULL} m/s at {C.BATTERY_V_FRESH} V); "
          f"static fit R² {L['r2_static']:.3f}")
    print(f"written {a.out}; use it with: python scripts/drive.py --motor_calib {a.out}")
    plot(cal, a.out[:-5] + ".png")


def plot(cal, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink2 = "#666666"
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    ax = axes[0]
    for lab, c in (("up", "#257de0"), ("down", "#f47230")):
        pts = [s for s in cal["sweep"] if s["sweep"] == lab]
        ax.plot([p["duty"] for p in pts], [p["rpm"] for p in pts], "o", ms=4, color=c, label=f"measured, sweep {lab}")
    L = cal["left"]
    d = np.linspace(L["u_min"], 1, 50)
    ax.plot(d, (d - L["u_min"]) / (1 - L["u_min"]) * L["rpm_full"], color="#191919", lw=1.2,
            label=f"fit: u_min {L['u_min']:.3f}, {L['rpm_full']:.0f} rpm at duty 1")
    ax.set_xlabel("PWM duty"), ax.set_ylabel("wheel rpm"), ax.legend(frameon=False, fontsize=8)
    ax.set_title("Static sweep (left motor)", loc="left")
    ax = axes[1]
    for s in cal["steps"]:
        tm, rpm = pulses_to_rpm(s["pulses"], cal["slots"])
        m = tm > s["t_cmd"]
        line, = ax.plot(tm[m] - s["t_cmd"], rpm[m], ".", ms=3, alpha=0.6)
        t = np.linspace(0, 1.5, 200)
        ax.plot(t, np.where(t > s["dead_time"], s["rpm_ss"] * (1 - np.exp(-(t - s["dead_time"]) / s["tau"])), 0),
                color=line.get_color(), lw=1)
    ax.set_xlabel("time after the duty step (s)"), ax.set_ylabel("wheel rpm (from pulse intervals)")
    ax.set_title(f"Step responses: tau median {L['tau'] * 1000:.0f} ms", loc="left")
    for a_ in axes:
        a_.spines["top"].set_visible(False), a_.spines["right"].set_visible(False)
    fig.savefig(out, bbox_inches="tight", dpi=110)
    plt.close(fig)
    print("plot", out)


if __name__ == "__main__":
    main()
