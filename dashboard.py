"""Phase 6: live research dashboard in Rerun. Every step of run.py is logged on the `sim_time` timeline and a blueprint
lays out the tabs: Perception, Multi-task CNN, Supervisor, Vehicle telemetry, Map, Run info.

    python run.py --track_seed 7 --yaw scaled --record demo.rrd        # record, then:  rerun demo.rrd
    python run.py --track_seed 7 --yaw scaled --rerun_live             # stream to a live viewer (optionally also --record)

All logged values come from the run (simulator truth, real model outputs, controller/pin values).
"""
import math

import cv2
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

import config as C
from models.mtcnn import roi_from_frame
from sim.overlay import kmh, pwm_text, speed_text

MAP_PX = 1000                        # map background resolution (px for the 10 m arena)
K = MAP_PX / C.ARENA                 # px per metre


def blueprint():
    ts = lambda origin, name: rrb.TimeSeriesView(origin=origin, name=name)
    return rrb.Blueprint(
        rrb.Tabs(
            rrb.Horizontal(
                rrb.Vertical(rrb.Spatial2DView(origin="perception/camera", name="Camera + YOLO"),
                             rrb.Horizontal(rrb.Spatial2DView(origin="perception/roi", name="CNN road ROI"),
                                            rrb.TextDocumentView(origin="perception/state", name="Regulatory state"),
                                            column_shares=[1.2, 1]),
                             row_shares=[3, 1.2]),
                rrb.Vertical(rrb.Spatial2DView(origin="map", name="Map"), rrb.TextDocumentView(origin="run", name="Run info"),
                             row_shares=[3, 1]),
                column_shares=[1.4, 1], name="Perception"),
            rrb.Grid(ts("cnn/omega_modes", "ω LIVE: raw ω̂ vs scaled ω̂·v_ref/v̂_nom vs commanded vs actual (rad/s)"),
                     ts("cnn/omega", "ω̂ vs commanded ω (rad/s)"), ts("cnn/v_nom", "v̂_nom (m/s)"),
                     ts("cnn/kappa", "κ̂ ± σ vs true κ (1/m)"), ts("cnn/latency_ms", "inference latency (ms)"),
                     ts("cnn/consistency", "consistency residual |ω̂ − v̂_nom·κ̂|"), name="Multi-task CNN"),
            rrb.Vertical(ts("supervisor/speeds", "v̂_nom, v_sign, v_curv, v_cmd, v_ref (m/s)"),
                         rrb.TextLogView(origin="supervisor/events", name="Active constraint changes"),
                         row_shares=[2, 1], name="Supervisor"),
            rrb.Grid(ts("vehicle/speed", "actual speed vs v_ref (m/s)"), ts("vehicle/yaw", "actual ω vs ω_cmd (rad/s)"),
                     ts("vehicle/wheels", "wheel speeds cmd vs actual (m/s)"), ts("vehicle/pwm", "PWM duty (ENA / ENB)"),
                     ts("vehicle/dir", "direction pins (+1 fwd, −1 rev, 0 brake)"), ts("vehicle/battery", "battery (V)"),
                     ts("vehicle/e_ct", "cross-track error (cm)"), ts("vehicle/a_lat", "lateral acceleration (m/s²)"),
                     ts("vehicle/hil", "HIL left wheel: sim model vs measured (m/s)"), ts("vehicle/hil_rtt", "HIL round trip (ms)"),
                     name="Vehicle telemetry"),
            rrb.Spatial2DView(origin="map", name="Map"),
            rrb.TextDocumentView(origin="run", name="Run info"),
            active_tab=0),
        collapse_panels=True)


class Recorder:
    SERIES = {
        "cnn/omega_modes": (("omega_raw", "raw: ω̂ (learned at v̂_nom)", (244, 114, 48)), ("omega_scaled", "scaled: ω̂·v_ref/v̂_nom", (37, 125, 224)),
                            ("omega_cmd", "commanded (active mode)", (25, 25, 25)), ("omega_act", "actual", (106, 76, 226))),
        "cnn/omega": (("omega_hat", "ω̂ (CNN)", (37, 125, 224)), ("omega_cmd", "ω_cmd", (25, 25, 25))),
        "cnn/v_nom": (("v_nom_hat", "v̂_nom", (37, 125, 224)),),
        "cnn/kappa": (("kappa_hat", "κ̂", (0, 184, 148)), ("kappa_hi", "κ̂ + σ", (150, 220, 200)), ("kappa_lo", "κ̂ − σ", (150, 220, 200)),
                      ("kappa_true_win", "true κ (window)", (25, 25, 25)), ("kappa_true", "true κ (0.3 m ahead)", (140, 140, 140))),
        "cnn/latency_ms": (("yolo_ms", "YOLO", (244, 114, 48)), ("cnn_ms", "CNN", (37, 125, 224)), ("loop_ms", "whole step", (140, 140, 140))),
        "cnn/consistency": (("consistency_resid", "|ω̂ − v̂_nom·κ̂|", (238, 127, 172)),),
        "supervisor/speeds": (("v_user", "driver request", (106, 76, 226)), ("v_nom_hat", "v̂_nom", (37, 125, 224)), ("v_sign_c", "v_sign", (244, 114, 48)),
                              ("v_curv_c", "v_curv", (0, 184, 148)), ("v_cmd", "v_cmd", (242, 166, 0)), ("v_ref", "v_ref", (25, 25, 25))),
        "vehicle/speed": (("v_act", "actual", (106, 76, 226)), ("v_ref", "v_ref", (25, 25, 25)), ("true_limit_c", "posted limit (truth)", (160, 160, 160))),
        "vehicle/yaw": (("omega_act", "actual ω", (106, 76, 226)), ("omega_cmd", "ω_cmd", (25, 25, 25))),
        "vehicle/wheels": (("vL_cmd", "left cmd", (37, 125, 224)), ("vL_act", "left actual", (150, 190, 240)),
                           ("vR_cmd", "right cmd", (244, 114, 48)), ("vR_act", "right actual", (250, 190, 160))),
        "vehicle/pwm": (("duty_L", "ENA (left)", (37, 125, 224)), ("duty_R", "ENB (right)", (244, 114, 48))),
        "vehicle/dir": (("dir_L", "IN1/IN2 (left)", (37, 125, 224)), ("dir_R", "IN3/IN4 (right)", (244, 114, 48))),
        "vehicle/battery": (("v_batt", "battery", (0, 138, 23)),),
        "vehicle/e_ct": (("e_ct_cm", "cross-track error", (37, 125, 224)),),
        "vehicle/a_lat": (("a_lat", "a_lat", (37, 125, 224)), ("ay_max", "a_y,max", (220, 60, 61))),
        "vehicle/hil": (("v_sim_L", "sim motor model", (37, 125, 224)), ("v_meas_L", "measured (LM393 via Pi)", (244, 114, 48))),
        "vehicle/hil_rtt": (("hil_rtt_ms", "round trip", (37, 125, 224)),),
    }

    def __init__(self, record_path=None, args=None, live=False):
        rr.init("sim-autonomy", spawn=False)
        bp = blueprint()
        sinks = []
        if live:
            rr.spawn(connect=False)
            sinks.append(rr.GrpcSink())
        if record_path:
            sinks.append(rr.FileSink(record_path))
        rr.set_sinks(*sinks, default_blueprint=bp)
        for base, series in self.SERIES.items():
            for key, name, col in series:
                rr.log(f"{base}/{key}", rr.SeriesLines(colors=[col], names=[name], widths=[1.5]), static=True)
        self.args, self.static_done, self.prev_label, self.trail, self.step = args or {}, False, None, [], 0

    def _static(self, row, tr, world, frame_shape):
        tex = world.paint_stop_lines(tr.render_texture())
        bg = cv2.resize(tex, (MAP_PX, MAP_PX), interpolation=cv2.INTER_AREA)
        rr.log("map/background", rr.EncodedImage(contents=cv2.imencode(".jpg", bg, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes(),
                                                 media_type="image/jpeg"), static=True)
        px = lambda xy: np.c_[xy[:, 0] * K, (C.ARENA - xy[:, 1]) * K]
        speed = [o for o in world.objects if o.kind == "speed"]
        if speed:
            rr.log("map/signs", rr.Points2D(px(np.array([o.pos for o in speed])), radii=9, colors=[(255, 255, 255)],
                                            labels=[str(o.value) for o in speed], show_labels=True), static=True)
        stops = world.of_kind("stop")
        if stops:
            rr.log("map/stop_signs", rr.Points2D(px(np.array([o.pos for o in stops])), radii=9, colors=[(220, 40, 40)],
                                                 labels=["STOP"] * len(stops), show_labels=True), static=True)
        info = "\n".join(f"- **{k}**: `{v}`" for k, v in self.args.items())
        road = tr.name or f"random track seed {tr.seed}"
        extra = f"\n\nRoad geometry © OpenStreetMap contributors (ODbL)" if tr.name else ""
        rr.log("run/config", rr.TextDocument(f"# Run info\n**Road:** {road} ({tr.length:.1f} m, "
                                             f"{'closed loop' if tr.periodic else 'open road'}, left-hand traffic)\n\n"
                                             f"**Speed units:** v = units × {C.ALPHA_SCALE:.5f} m/s (120 → {C.V_MAX} m/s, the Pi's /120)\n\n"
                                             f"## Flags\n{info}{extra}", media_type=rr.MediaType.MARKDOWN), static=True)
        self.static_done = True

    def log_step(self, frame, dets, row, tr, world):
        if not self.static_done:
            self._static(row, tr, world, frame.shape)
        rr.set_time("sim_time", duration=row["t"])
        # ---- perception
        from sim.cnn_viz import draw_cnn          # the CNN's predicted path / road curvature drawn on the road
        ok, jpg = cv2.imencode(".jpg", draw_cnn(frame, row), [cv2.IMWRITE_JPEG_QUALITY, 75])
        rr.log("perception/camera", rr.EncodedImage(contents=jpg.tobytes(), media_type="image/jpeg"))
        if dets:
            rr.log("perception/camera/yolo", rr.Boxes2D(array=[d["box"] for d in dets], array_format=rr.Box2DFormat.XYXY,
                                                        labels=[f"{d['name']} {d['conf']:.2f}" for d in dets],
                                                        colors=[(255, 160, 0)] * len(dets), show_labels=True))
        else:
            rr.log("perception/camera/yolo", rr.Clear(recursive=False))
        rr.log("perception/roi", rr.EncodedImage(contents=cv2.imencode(".jpg", roi_from_frame(frame), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes(),
                                                 media_type="image/jpeg"))
        state = (f"### {row['reg_text']}\n\n"
                 + (f"**driver asks** {speed_text(row['v_user'])}  \n" if "v_user" in row else "") +
                 f"**actual** {speed_text(row['v_act'])}  \n**v_ref** {speed_text(row['v_ref'])}  \n"
                 f"**v_sign** {speed_text(min(row['v_sign'], 9.99))}  \n**active:** {row['active']}  \n\n"
                 f"{pwm_text(row)}  \n\nlights: {row['lights']}")
        rr.log("perception/state", rr.TextDocument(state, media_type=rr.MediaType.MARKDOWN))
        # ---- scalars
        v = dict(row)
        g = row.get
        if g("kappa_hat") is not None:
            v.update(kappa_hi=g("kappa_hat") + g("sigma_kappa"), kappa_lo=g("kappa_hat") - g("sigma_kappa"),
                     omega_raw=g("omega_hat"), omega_scaled=g("omega_hat") * g("v_ref") / max(g("v_nom_hat"), 0.05))
        vc = g("v_curv", math.nan)
        v.update(v_sign_c=min(g("v_sign"), 1.2), v_curv_c=min(vc, 1.2) if not math.isnan(vc) else math.nan,
                 true_limit_c=min(g("true_limit", math.nan), 1.2), e_ct_cm=100 * g("e_ct"), ay_max=C.AY_MAX,
                 a_lat=abs(g("a_lat", g("v_act") * g("omega_act"))))
        for base, series in self.SERIES.items():
            for key, _, _ in series:
                val = v.get(key)
                if val is not None and not (isinstance(val, float) and math.isnan(val)):
                    rr.log(f"{base}/{key}", rr.Scalars(float(val)))
        # ---- constraint change log
        label = {"cnn_nominal": "CNN NOMINAL", "curvature": "CURVATURE", "vmax": "V_MAX", "watchdog": "WATCHDOG (stale perception)",
                 "driver": "DRIVER (within limits)"}.get(row["active"])
        if row["active"] == "sign":
            label = {"red": "RED LIGHT", "stop": "STOP SIGN"}.get(row["reg_mode"], f"SIGN {row['latched_limit']:.0f}")
        if label != self.prev_label:
            lvl = "WARN" if label in ("RED LIGHT", "STOP SIGN") or label.startswith("WATCHDOG") else "INFO"
            rr.log("supervisor/events", rr.TextLog(f"{label}  (v_cmd {speed_text(row['v_cmd'])})", level=lvl))
            self.prev_label = label
        # ---- map
        x, y, th = row["x"], row["y"], row["theta"]
        p = np.array([[x * K, (C.ARENA - y) * K]])
        rr.log("map/robot", rr.Arrows2D(origins=p, vectors=[[0.45 * K * math.cos(th), -0.45 * K * math.sin(th)]],
                                        colors=[(255, 200, 0)], radii=4))
        lights = world.of_kind("light")
        if lights:
            rr.log("map/lights", rr.Points2D([[o.pos[0] * K, (C.ARENA - o.pos[1]) * K] for o in lights], radii=8,
                                             colors=[(230, 40, 40) if o.light_state(row["t"]) == "red" else (40, 200, 60) for o in lights]))
        self.trail.append((p[0, 0], p[0, 1], row["v_act"]))
        if self.step % 10 == 0:
            tr_ = np.array(self.trail)
            c = np.clip(tr_[:, 2] / C.V_MAX, 0, 1)
            cols = np.c_[40 + 0 * c, 120 + 100 * c, 255 - 120 * c].astype(np.uint8)
            rr.log("map/trail", rr.Points2D(tr_[:, :2], radii=2.5, colors=cols))
        self.step += 1

    def close(self):
        rr.disconnect()
