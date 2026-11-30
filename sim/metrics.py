"""Per-run metrics from a closed-loop log (run.py) - shared by Phase 5 evidence and Phase 7 experiments.

Ground truth used here comes from the simulator (true pose/track/light state/posted limits), never from the robot's
perception.
"""
import math

import numpy as np

import config as C

AMBER_EQ_S = 1.0   # the sim's lights have no amber: crossing within 1 s of red onset counts as a dilemma-zone crossing


def posted_limit(track, speed_signs, S_abs, S0):
    """Limit in force at absolute progress S_abs: the most recent speed sign the CAMERA has passed since the start."""
    L = track.length
    best, value = -math.inf, C.NO_LIMIT
    for o in speed_signs:
        k = math.floor((S_abs + C.CAM_X_OFFSET - o.s) / L) if track.periodic else (0 if S_abs + C.CAM_X_OFFSET >= o.s else -1)
        Sk = o.s + k * L
        if k >= 0 or track.periodic:
            if Sk >= S0 - 1e-9 and Sk <= S_abs + C.CAM_X_OFFSET + 1e-9 and Sk > best:
                best, value = Sk, o.value
    return value


def red_light_events(df, track, world):
    """For each stop-line crossing: was the light red? For each red-light stop: distance of the robot centre to the line."""
    L = track.length
    events = []
    S = df.S_abs.to_numpy()
    for o in world.of_kind("light"):
        lines = [o.s_line + k * L for k in range(-1, int(S.max() / L) + 2)] if track.periodic else [o.s_line]
        for Sl in lines:
            if not (S[0] < Sl <= S[-1]):
                continue
            i = int(np.argmax(S >= Sl))
            t = df.t.iloc[i]
            # did it stop for this line (at rest within 3 m before it, light red)?
            before = df[(df.S_abs > Sl - 3.0) & (df.S_abs < Sl) & (df.v_act.abs() < 0.02)]
            red_stops = before[[o.light_state(tt) == "red" for tt in before.t]]
            red_age = (t + o.light_phase) % o.light_period if o.light_state(t) == "red" else None
            # dilemma ONLY if the robot saw the red and decided it could not stop ("too late" latch event since red onset);
            # a red light that was missed counts as a violation however recently it turned red
            decided = False
            if red_age is not None and "latch_event" in df:
                win = df[(df.t >= t - red_age - 0.2) & (df.t <= t)]
                decided = bool(win.latch_event.fillna("").str.contains("too late").any())
            # crossed on red but came to rest within 0.6 m past the line while it was still red = an OVERRUN (stopped late,
            # before the light), reported separately from driving through
            after = df[(df.S_abs >= Sl) & (df.S_abs <= Sl + 0.6) & (df.t >= t)]
            overrun = bool(red_age is not None and len(after) and
                           np.any((after.v_act.abs() < 0.02).to_numpy() &
                                  np.array([o.light_state(tt) == "red" for tt in after.t], dtype=bool)))
            events.append(dict(light=o.oid, crossed_t=float(t), crossed_on=o.light_state(t), overrun=overrun,
                               red_age_s=None if red_age is None else float(red_age),
                               dilemma=bool(red_age is not None and (decided if "latch_event" in df else red_age < AMBER_EQ_S)),
                               missed=bool(red_age is not None and "latch_event" in df and not decided
                                           and not (df[(df.t >= t - red_age) & (df.t <= t)].reg_mode == "red").any()),
                               stopped=bool(len(red_stops)),
                               stop_dist_m=float(Sl - red_stops.S_abs.max()) if len(red_stops) else None))
    return events


def summarise(df, track, world, laps_target):
    w = df.width.to_numpy()
    off = (df.e_ct.abs() > w / 2).to_numpy()
    over = (df.v_act > df.true_limit * 1.05 + 1e-9).to_numpy()
    reds = red_light_events(df, track, world)
    slow_curve = ((df.active == "sign") & (df.v_sign < df.v_nom_hat - 0.05) & (df.kappa_true.abs() > 0.5)
                  & (df.v_act > 0.05)).to_numpy()   # moving, slowed by a sign, on a curve
    k_abs = df.kappa_true.abs().to_numpy()
    tight = k_abs >= max(np.percentile(k_abs, 90), 0.5)
    a = np.abs(df.a_lat.to_numpy())
    return dict(
        laps_done=float(df.laps.iloc[-1]), completed=bool(df.laps.iloc[-1] >= laps_target - 1e-6), lost=bool(df.lost.iloc[-1]),
        sim_time_s=float(df.t.iloc[-1] + C.DT),
        mean_abs_ect_cm=100 * float(df.e_ct.abs().mean()), max_abs_ect_cm=100 * float(df.e_ct.abs().max()),
        lane_departures=int(np.sum(off[1:] & ~off[:-1]) + off[0]),
        max_abs_alat=float(a.max()), pct_alat_over=100 * float(np.mean(a > C.AY_MAX)),
        tight_bend_max_alat=float(a[tight].max()) if tight.any() else None,
        tight_bend_pct_alat_over=100 * float(np.mean(a[tight] > C.AY_MAX)) if tight.any() else None,
        sign_compliance_pct=100 * float(1 - over.mean()), over_limit_s=float(over.sum() * C.DT),
        red_crossings=len(reds),
        ran_red=int(sum(e["crossed_on"] == "red" and not e["dilemma"] and not e["overrun"] for e in reds)),   # drove through (incl. misses)
        red_overrun=int(sum(e["crossed_on"] == "red" and not e["dilemma"] and e["overrun"] for e in reds)),
        dilemma_crossings=int(sum(e["dilemma"] for e in reds)),
        missed_red=int(sum(e.get("missed", False) for e in reds)),
        red_stops=int(sum(e["stopped"] for e in reds)),
        red_stop_dist_m=[e["stop_dist_m"] for e in reds if e["stopped"]],
        speed_rmse_cmd_vs_act=float(np.sqrt(np.mean((df.v_ref - df.v_act) ** 2))),
        loop_hz=float(1000.0 / df.loop_ms.mean()), watchdog_steps=int(df.watchdog.sum()),
        slow_curve_s=float(slow_curve.sum() * C.DT),
        slow_curve_mean_abs_ect_cm=100 * float(df.e_ct.abs()[slow_curve].mean()) if slow_curve.any() else None,
        slow_curve_max_abs_ect_cm=100 * float(df.e_ct.abs()[slow_curve].max()) if slow_curve.any() else None,
    )
