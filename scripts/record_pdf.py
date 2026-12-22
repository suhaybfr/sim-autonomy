"""Project record: a 9-page A4 PDF (one page per rubric section) with diagrams, built with matplotlib only.

    python scripts/record_pdf.py        -> ../record/project_record.pdf
All numbers are the final results (results/metrics.csv, results/phase3, results/phase4/metrics.json).
"""
import os
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANN = os.path.dirname(ROOT)
OUT = os.path.join(ANN, "record")
W, H = 8.27, 11.69                       # A4 inches
ML, MR, MT, MB = 0.6, 0.6, 0.55, 0.5     # margins
TW = W - ML - MR
INK, INK2, ACC, ACC2, LIGHT = "black", "#444444", "black", "black", "white"
TITLE = "Vision-Based Speed and Lateral-Motion Control for a Low-Cost Differential-Drive Robot"
plt.rcParams["font.family"] = "DejaVu Serif"


class Page:
    def __init__(self, pdf, num, title):
        self.pdf, self.fig = pdf, plt.figure(figsize=(W, H))
        self.y = H - MT
        f = self.fig
        f.text(ML / W, (H - 0.45) / H, TITLE, color=INK2, fontsize=7.5, va="center", style="italic")
        self.y = H - 0.45 - 0.3
        f.text(ML / W, self.y / H, f"{num}. {title}", color="black", fontsize=17, weight="bold", va="top")
        self.y -= 0.42
        f.add_artist(plt.Line2D([ML / W, 1 - MR / W], [self.y / H] * 2, color="black", lw=0.8, transform=f.transFigure))
        self.y -= 0.18
        f.text(0.5, 0.25 / H, f"{num} / 9", ha="center", fontsize=8, color=INK2)

    def _lines(self, text, fs, indent=0.0):
        cpl = int((TW - indent) * 72 / (0.53 * fs))
        return textwrap.wrap(text, cpl) or [""]

    def h(self, text, fs=11.5, color="black"):
        self.y -= 0.06
        self.fig.text(ML / W, self.y / H, text, fontsize=fs, weight="bold", color=color, va="top")
        self.y -= fs * 1.55 / 72

    def p(self, text, fs=9.6, gap=0.09, color=INK, style="normal"):
        for ln in self._lines(text, fs):
            self.fig.text(ML / W, self.y / H, ln, fontsize=fs, color=color, va="top", style=style)
            self.y -= fs * 1.42 / 72
        self.y -= gap

    def bullets(self, items, fs=9.4, gap=0.07):
        r = self.fig.canvas.get_renderer()
        lh = fs * 1.42 / 72
        cw = 0.53 * fs / 72                      # approx. inches per character (for wrapping only)
        x0 = ML + 0.22
        for it in items:
            bold, _, rest = it.partition("::")
            self.fig.text((ML + 0.05) / W, self.y / H, "•", fontsize=fs, color="black", va="top")
            if rest:
                t = self.fig.text(x0 / W, self.y / H, bold + ": ", fontsize=fs, weight="bold", color=INK, va="top")
                bw = t.get_window_extent(renderer=r).width / self.fig.dpi + 0.03
                first = int((TW - 0.22 - bw) / cw)
                words, line, lines = rest.split(), "", []
                limit = first
                for w in words:
                    if len(line) + len(w) + 1 > limit and line:
                        lines.append(line); line, limit = w, int((TW - 0.22) / cw)
                    else:
                        line = (line + " " + w).strip()
                lines.append(line)
                for i, ln in enumerate(lines):
                    self.fig.text((x0 + (bw if i == 0 else 0)) / W, self.y / H, ln, fontsize=fs, color=INK, va="top")
                    self.y -= lh
            else:
                for ln in self._lines(bold, fs, indent=0.22):
                    self.fig.text(x0 / W, self.y / H, ln, fontsize=fs, color=INK, va="top")
                    self.y -= lh
            self.y -= 0.03
        self.y -= gap

    def axes(self, height, left=ML, width=TW):
        ax = self.fig.add_axes([left / W, (self.y - height) / H, width / W, height / H])
        self.y -= height + 0.12
        return ax

    def image(self, path, height, caption=None, width=None):
        img = mpimg.imread(path)
        if img.ndim == 3:
            img = (img[..., :3] * [0.299, 0.587, 0.114]).sum(-1)
        ih, iw = img.shape[:2]
        w = min(width or TW, height * iw / ih)
        hh = w * ih / iw
        ax = self.fig.add_axes([(ML + (TW - w) / 2) / W, (self.y - hh) / H, w / W, hh / H])
        ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        ax.axis("off")
        self.y -= hh + 0.05
        if caption:
            self.p(caption, fs=7.8, color=INK2, style="italic", gap=0.08)

    def table(self, rows, col_w, fs=8.2, row_h=0.22, header_fill=None, bold_rows=()):
        x0, tw = ML, sum(col_w)
        ln_ = lambda: self.fig.add_artist(plt.Line2D([x0 / W, (x0 + tw) / W], [self.y / H] * 2, color="black", lw=0.8, transform=self.fig.transFigure))
        ln_()
        for r, row in enumerate(rows):
            x = x0
            nl = max(len(textwrap.wrap(str(c), max(4, int(cw * 72 / (0.58 * fs))))) for c, cw in zip(row, col_w))
            hh = row_h + (nl - 1) * fs * 1.3 / 72
            for c, cw in zip(row, col_w):
                for i, ln in enumerate(textwrap.wrap(str(c), max(4, int(cw * 72 / (0.58 * fs)))) or [""]):
                    self.fig.text((x + 0.04) / W, (self.y - 0.05 - i * fs * 1.3 / 72) / H, ln, fontsize=fs, va="top",
                                  color="black", weight="bold" if (r == 0 or r in bold_rows) else "normal")
                x += cw
            self.y -= hh
            if r == 0:
                ln_()
        ln_()
        self.y -= 0.16

    def bw_scatter(self, height):
        import numpy as np
        z = np.load(os.path.join(ROOT, "results", "phase4", "preds_lc0.0_window.npz"), allow_pickle=True)
        for i, (key, tkey, lab, lim) in enumerate((("omega", "omega", "yaw rate ω (rad/s)", (-3, 3)),
                                                   ("v_nom", "v", "nominal speed v (m/s)", (0.4, 1.0)),
                                                   ("kappa", "kappa", "curvature κ (1/m)", (-2.5, 2.5)))):
            ax = self.fig.add_axes([(ML + 0.45 + i * (TW / 3) - 0.35) / W, (self.y - height + 0.38) / H, (TW / 3 - 0.6) / W, (height - 0.55) / H])
            ax.scatter(z["random_test_tracks_true_" + tkey], z["random_test_tracks_" + key], s=2, c="#999999", label="random test tracks")
            ax.scatter(z["osm_real_roads_true_" + tkey], z["osm_real_roads_" + key], s=2, c="black", label="real roads")
            ax.plot(lim, lim, "k:", lw=0.7); ax.set_xlim(*lim); ax.set_ylim(*lim)
            ax.set_xlabel("true", fontsize=7); ax.set_ylabel("predicted", fontsize=7); ax.set_title(lab, fontsize=7.5)
            ax.tick_params(labelsize=6.5)
            for sp in ("top", "right"): ax.spines[sp].set_visible(False)
            if i == 0: ax.legend(fontsize=6, frameon=False, loc="upper left", markerscale=3)
        self.y -= height + 0.05

    def bw_yaw(self, height):
        import numpy as np
        import pandas as pd
        m = pd.read_csv(os.path.join(ROOT, "results", "metrics.csv")); b = m[m.condition == "base"]
        tr = sorted(b.track.astype(str).unique())
        modes = [("raw", "C3 full (raw)", "white"), ("scaled (default)", "C4 full (scaled)", "#888888"), ("curv", "C5 full (curv)", "black")]
        for k, (col, agg, title) in enumerate((("slow_curve_mean_abs_ect_cm", "mean", "mean |lateral error| (cm)"),
                                               ("slow_curve_max_abs_ect_cm", "max", "worst |lateral error| (cm)"))):
            ax = self.fig.add_axes([(ML + 0.5 + k * TW / 2 - 0.4) / W, (self.y - height + 0.4) / H, (TW / 2 - 0.65) / W, (height - 0.6) / H])
            for j, (lab, cfg, fc) in enumerate(modes):
                vals = [getattr(b[(b.config == cfg) & (b.track.astype(str) == t)][col], agg)() for t in tr]
                ax.bar(np.arange(len(tr)) + (j - 1) * 0.26, vals, 0.24, color=fc, edgecolor="black", linewidth=0.7, label=lab)
            ax.set_xticks(range(len(tr))); ax.set_xticklabels(tr, fontsize=7); ax.tick_params(labelsize=7)
            ax.set_title(title, fontsize=8); ax.set_xlabel("held-out track", fontsize=7)
            for sp in ("top", "right"): ax.spines[sp].set_visible(False)
            if k == 0: ax.legend(fontsize=6.5, frameon=False, loc="upper left")
        self.y -= height + 0.05

    def done(self):
        if self.y < MB:
            print(f"  WARNING: page overflows by {MB - self.y:.2f} in")
        self.pdf.savefig(self.fig)
        plt.close(self.fig)


# ------------------------------------------------------------------ diagram helpers
def box(ax, x, y, w, h, text, fc="white", ec="black", fs=8, bold=False, color="black"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.02", fc="white", ec="black", lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal",
            color=color, wrap=True)


def arrow(ax, p, q, color="black", style="-|>", lw=0.9, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=10, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}"))


def canvas(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")


def block_diagram(ax):
    canvas(ax)
    box(ax, 0.01, 0.78, 0.16, 0.16, "Camera\n640×480 @ 20 Hz")
    box(ax, 0.24, 0.84, 0.2, 0.12, "YOLOv11n detector\nsigns + lights", bold=True)
    box(ax, 0.24, 0.62, 0.2, 0.14, "Multi-task CNN\nω̂ · v̂_nom · κ̂ ± σ", bold=True)
    box(ax, 0.5, 0.84, 0.2, 0.12, "Sign latch\ndebounce · range ·\nstop line · lights")
    box(ax, 0.76, 0.66, 0.22, 0.26, "Supervisor\nv = min(v̂_nom, v_sign,\n v_curv, v_max)\n+ slew / jerk limit\n+ scaled yaw ω", bold=True)
    box(ax, 0.76, 0.36, 0.22, 0.16, "Inverse kinematics\n+ saturation\n+ PWM (Eq. 9)")
    box(ax, 0.5, 0.36, 0.2, 0.16, "GPIO / L298N\nENA 12 · ENB 13\nIN1–IN4")
    box(ax, 0.24, 0.36, 0.2, 0.16, "Motors + battery\n(deadzone, sag,\nmismatch, lag)")
    box(ax, 0.01, 0.36, 0.16, 0.16, "Robot motion\n(diff. drive)")
    arrow(ax, (0.17, 0.88), (0.24, 0.9)); arrow(ax, (0.17, 0.83), (0.24, 0.69))
    arrow(ax, (0.44, 0.9), (0.5, 0.9)); arrow(ax, (0.7, 0.9), (0.76, 0.86))
    arrow(ax, (0.44, 0.69), (0.76, 0.74))
    arrow(ax, (0.87, 0.66), (0.87, 0.52)); arrow(ax, (0.76, 0.44), (0.7, 0.44))
    arrow(ax, (0.5, 0.44), (0.44, 0.44)); arrow(ax, (0.24, 0.44), (0.17, 0.44))
    arrow(ax, (0.09, 0.52), (0.09, 0.78), color="black")
    ax.text(0.105, 0.64, "new view", fontsize=7, color="black", rotation=90, va="center")
    ax.add_patch(Rectangle((0.005, 0.03), 0.99, 0.24, fc="white", ec="white", lw=0))
    ax.text(0.02, 0.22, "Software-in-the-loop simulator provides", fontsize=8, weight="bold", color=INK2)
    for i, t in enumerate(["procedural + real OpenStreetMap two-lane roads", "rendered camera image + automatic labels",
                           "Wi-Fi latency + 300 ms watchdog", "exact ground truth for grading every run"]):
        ax.text(0.02 + 0.49 * (i % 2), 0.135 - 0.075 * (i // 2), "• " + t, fontsize=7.4, color=INK2)
    ax.text(0.5, 0.57, "top rows: control software (same code as on the Pi)      bottom row: simulated physical world",
            fontsize=7.2, ha="center", color=INK2, style="italic")


def phases_diagram(ax):
    canvas(ax)
    ph = ["0  Inspect\nPi code + model", "1  Simulator\ntrack · motor · robot", "2  Camera\nrenderer + signs",
          "3  Data + YOLO\ncheck / fine-tune", "4  Multi-task\nCNN training", "5  Closed loop\nsupervisor + GPIO",
          "6  Dashboards\nRerun + web", "7  297-run\nexperiments"]
    for i, t in enumerate(ph):
        row, col = divmod(i, 4)
        x, y = 0.005 + col * 0.25, 0.58 - row * 0.42
        box(ax, x, y, 0.21, 0.34, t, fs=8, bold=False)
        if col < 3:
            arrow(ax, (x + 0.21, y + 0.17), (x + 0.25, y + 0.17))
    ax.text(0.5, -0.02, "Each phase ended with evidence (plots, videos, numbers) and a review before the next began.",
            ha="center", fontsize=7.5, color=INK2, style="italic")


def cnn_diagram(ax):
    canvas(ax)
    layers = [("Road ROI\n200×66×3", 0.11), ("Conv 5×5\n24, s2", 0.10), ("Conv 5×5\n36, s2", 0.10), ("Conv 5×5\n48, s2", 0.10),
              ("Conv 3×3\n64", 0.10), ("Conv 3×3\n64", 0.10), ("FC 100\nFC 50", 0.1)]
    x = 0.0
    for i, (t, w) in enumerate(layers):
        box(ax, x, 0.3, w - 0.015, 0.4, t, fs=7)
        if i < len(layers) - 1:
            arrow(ax, (x + w - 0.015, 0.5), (x + w, 0.5))
        x += w
    heads = [("ω̂ yaw rate (tanh·3)", 0.78), ("v̂_nom speed (sigmoid·1)", 0.5), ("κ̂ curvature + log σ²", 0.22)]
    for t, y in heads:
        box(ax, 0.76, y - 0.09, 0.235, 0.18, t, fs=7.2, bold=True)
        arrow(ax, (x - 0.015, 0.5), (0.76, y))
    ax.text(0.36, 0.1, "BatchNorm + ELU after every conv · 252k parameters · ≈2 ms per frame on GPU",
            ha="center", fontsize=7.5, color=INK2, style="italic")


def yaw_diagram(ax):
    import numpy as np
    ax.set_aspect("equal")
    ax.axis("off")
    k = 1.0
    th = np.linspace(0, 1.3, 60)
    ax.plot(np.sin(th) / k, (1 - np.cos(th)) / k, color="#cccccc", lw=9, solid_capstyle="round", label="road bend (R = 1 m)")
    for kk, c, lab in ((1.0, "black", "scaled: ω̂·v/v̂ → same path at any speed"), (4.0, "black", "raw at ¼ speed: path 4× too tight")):
        tt = np.linspace(0, 1.3 if kk == 1 else 1.6, 60)
        ax.plot(np.sin(tt) / kk, (1 - np.cos(tt)) / kk, color=c, lw=1.6, ls="-" if kk == 1 else "--", label=lab)
    ax.plot(0, 0, "k^", ms=8)
    ax.legend(fontsize=7, loc="upper left", frameon=False)
    ax.set_xlim(-0.08, 1.05)
    ax.set_ylim(-0.08, 0.95)


def roadmap(ax):
    canvas(ax)
    items = ["Run HIL on the real\nPi + motor; calibrate", "Peak-curvature\nCNN output", "Sharper-bend +\nreal-camera training",
             "Wheel encoders +\nIMU (closed loop)", "On-board edge\ninference", "Physical closed-\ncourse trials"]
    for i, t in enumerate(items):
        x = 0.01 + i * 0.165
        box(ax, x, 0.3, 0.15, 0.45, t, fs=7.2)
        if i < len(items) - 1:
            arrow(ax, (x + 0.15, 0.52), (x + 0.165, 0.52))
    ax.text(0.01, 0.1, "short term", fontsize=7.5, color=INK2)
    ax.text(0.99, 0.1, "longer term", fontsize=7.5, color=INK2, ha="right")
    arrow(ax, (0.1, 0.12), (0.9, 0.12), color="#bbbbbb")


# ------------------------------------------------------------------ pages
def main():
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, "project_record.pdf")
    P = lambda *a: os.path.join(*a)
    with PdfPages(out) as pdf:
        # 1 -------------------------------------------------------------- abstract
        pg = Page(pdf, 1, "Abstract")
        pg.h("Introduction")
        pg.p("Our Raspberry Pi robot car could already slow down for speed-limit signs while a person drove it, using a YOLO "
             "sign detector on a laptop. This project takes the idea to a robot that drives itself: it must follow the lane, obey "
             "speed limits, stop signs and traffic lights, and slow down for bends, on cheap hardware with no wheel-speed sensors. "
             "Instead of one end-to-end network, the system is modular: networks perceive, and plain, checkable code enforces the rules.")
        pg.h("Methodology")
        pg.p("A YOLOv11n detector reads signs and lights; a multi-task CNN looks at the road and predicts how much to turn, how fast "
             "to go and how curved the road is (with an uncertainty). A supervisor takes the minimum of all speed limits, smooths it, "
             "and converts speed and turn rate into wheel PWM for the L298N driver. Because hundreds of controlled trials were not "
             "possible on the real robot, we built a software-in-the-loop simulator that renders the camera view of procedural and real "
             "OpenStreetMap roads and runs the robot's own control, PWM and GPIO code against a motor model with battery sag, "
             "deadzone and motor mismatch.")
        pg.h("Results and analysis overview")
        pg.p("Across 297 closed-loop runs on tracks never used for training, the default system kept the lateral error under 2.55 cm "
             "while signs slowed it on bends, with 0 lane departures and 0 red lights run (against 18 run without the sign detector). "
             "Three design findings came out of the experiments: the CNN's turn rate must be scaled to the actual speed; a curvature "
             "label averaged over the visible road generalises to real roads (error 0.25 → 0.058 /m); and the sign detector must be "
             "fine-tuned on mixed simulated + real images, or it forgets real signs (0.913 → 0.514 mAP). The remaining failures are all "
             "in perception and are documented.")
        pg.p("Key results:  2.55 cm worst lane error in sign slowdowns on bends  |  0 lane departures  |  0 red lights run with "
             "the sign detector vs 18 without  |  YOLO 0.961 mAP@0.5 on real images  |  297 closed-loop runs.", fs=9.2, gap=0.12)
        pg.h("Who this work is useful to")
        pg.p("Students and educators building low-cost autonomous robots get a complete, open, testable pipeline from camera to "
             "motor pins. Researchers in modular and safety-constrained driving get measured evidence on yaw-command design, curvature "
             "labels and sim-to-real fine-tuning. Teams with limited hardware time can use the simulator to test control code before "
             "touching the robot.")
        pg.done()

        # 2 -------------------------------------------------------------- intro
        pg = Page(pdf, 2, "Introduction")
        pg.p("Vision-based driving is often taught end to end: one network maps camera pixels to steering. That is simple but hard "
             "to trust, because nothing guarantees it will stop at a red light or respect a speed limit. Our approach splits the job: "
             "two networks perceive, and a deterministic supervisor decides. The block diagram shows one control step, repeated 20 "
             "times a second.")
        ax = pg.axes(4.1)
        block_diagram(ax)
        pg.h("How the blocks work")
        pg.bullets([
            "Camera::the robot's 640×480 webcam view at 20 frames per second (rendered by the simulator).",
            "YOLOv11n::finds speed-limit signs, stop signs and red/green lights. The sign latch turns flickering detections into "
            "rules: a sign must be seen 3 frames in a row, its distance comes from its known printed size, limits apply at the sign, "
            "and the robot stops at the stop line.",
            "Multi-task CNN::reads only the road strip and outputs the turn rate ω̂, a normal speed v̂_nom and the road curvature κ̂ "
            "with an uncertainty σ.",
            "Supervisor::speed = min(CNN speed, sign limit, safe cornering speed √(0.8/|κ̂|), 1 m/s), smoothed so stops are gentle. "
            "The turn rate is scaled to the actual speed.",
            "Actuation::wheel speeds from differential-drive kinematics, then the PWM duty with deadzone compensation, written to the "
            "same GPIO pins as the real Pi (ENA 12, ENB 13, IN1–IN4).",
            "Simulated world::motors with deadzone, battery sag and mismatch move the robot; the camera renders the new view.",
        ])
        pg.done()

        # 3 -------------------------------------------------------------- literature
        pg = Page(pdf, 3, "Literature Review and Background Study")
        pg.p("We reviewed work on learned driving policies, traffic-sign detection, curvature-aware speed control, simulation and "
             "low-cost embedded actuation. The table summarises what each contributes and the gap our project addresses.")
        pg.table([
            ["Work", "What it does", "Gap / what we take"],
            ["Bojarski et al. 2016 (PilotNet)", "CNN maps camera images to steering angle", "No speed control; we reuse its CNN shape"],
            ["Yang et al. 2018; Xu et al. 2017", "Multi-task networks predict steering and speed", "End to end: rules not guaranteed"],
            ["Stallkamp et al. 2012 (GTSRB)", "Benchmark for sign classification", "Classification only, no localisation"],
            ["Khanam & Hussain 2024 (YOLOv11)", "Fast single-stage detector, nano variant", "We use YOLOv11n for signs + lights"],
            ["Serna & Ruichek 2017", "Speed from curvature + speed limits", "Needs maps/GPS; we estimate κ from vision"],
            ["Herrmann et al. 2021", "Velocity optimisation at handling limits", "Full-size cars, rich sensors"],
            ["Keerthi et al. 2023; Bilgin 2016", "Raspberry Pi sign recognition + PWM", "No steering, PWM treated as speed"],
            ["Dosovitskiy et al. 2017 (CARLA)", "Closed-loop driving simulator", "Heavy; not our robot's code path"],
            ["Tobin et al. 2017", "Domain randomisation for sim-to-real", "We randomise lighting in training data"],
            ["Kendall & Gal 2017; Guo et al. 2017", "Predicted uncertainty and its calibration", "We predict σ for curvature"],
            ["Kirkpatrick et al. 2017", "Catastrophic forgetting in fine-tuning", "Explains our sim-only YOLO result"],
            ["Siegwart et al. 2011; Coulter 1992", "Differential-drive kinematics; pure pursuit", "Our kinematics and expert driver"],
        ], col_w=[2.05, 2.75, 2.27], fs=7.9)
        pg.h("Background concepts")
        pg.bullets([
            "Differential drive::the robot turns by running its two wheels at different speeds, so the control output is a turn "
            "rate ω, not a steering angle.",
            "Curvature κ::1 / bend radius. Safe cornering keeps sideways acceleration v²κ below a limit (0.8 m/s² here).",
            "PWM and deadzone::motor power is a duty cycle; below about 20 % the motor does not move at all.",
            "Software-in-the-loop::the real control software drives a simulated world, so it can be tested hundreds of times "
            "with exact ground truth.",
        ])
        pg.done()

        # 4 -------------------------------------------------------------- problem
        pg = Page(pdf, 4, "Problem Definition and Relevance")
        pg.h("Problem statement")
        pg.p("Design and validate a vision-only control system that lets a low-cost differential-drive robot follow its lane, obey "
             "speed limits, stop signs and traffic lights, and limit its speed on bends, using a single webcam, a Raspberry Pi, an "
             "L298N driver and AA batteries, with no wheel encoders, and show with measured evidence that it works and where it fails.")
        pg.h("Starting point vs target")
        ax = pg.axes(1.7)
        canvas(ax)
        ax.text(0.0, 0.9, "Original Pi project", fontsize=9.5, weight="bold", color="black"); ax.plot([0, 0.44], [0.84, 0.84], color="black", lw=0.6)
        for i, t in enumerate(["human drives (knob / keyboard)", "YOLO caps speed at speed signs", "ignores stop signs and lights",
                               "one motor, duty = speed / 120", "no steering, no curve awareness"]):
            ax.text(0.0, 0.7 - i * 0.12, "• " + t, fontsize=8, color=INK)
        arrow(ax, (0.46, 0.5), (0.54, 0.5), color="black", lw=2)
        ax.text(0.56, 0.9, "This project", fontsize=9.5, weight="bold", color="black"); ax.plot([0.56, 1.0], [0.84, 0.84], color="black", lw=0.6)
        for i, t in enumerate(["robot steers itself (multi-task CNN)", "speed limits applied at the sign",
                               "stops at stop lines, red/green lights", "two motors, deadzone-compensated PWM",
                               "slows for bends; tested in 297 runs"]):
            ax.text(0.56, 0.7 - i * 0.12, "• " + t, fontsize=8, color=INK)
        pg.h("Objectives")
        pg.bullets([
            "Lateral control::keep the robot in the left lane of a two-lane road (Indian left-hand traffic).",
            "Regulatory compliance::never run a red light; obey speed limits and stop signs, and stop smoothly at the line.",
            "Curve safety::keep sideways acceleration below 0.8 m/s².",
            "Robustness::tolerate battery sag, lighting changes and Wi-Fi delay; fail safe when commands stop arriving.",
            "Evidence::quantify everything against ground truth and report failures honestly.",
        ])
        pg.h("Constraints")
        pg.bullets([
            "Hardware::Raspberry Pi 3B+ (inference runs on a laptop over Wi-Fi), one webcam, L298N with a ~2 V drop, 4×AA battery.",
            "No feedback::no wheel encoders or IMU, so speed is open loop: PWM duty is not measured speed.",
            "Time::hundreds of physical trials were not possible, hence the simulator.",
        ])
        pg.h("Relevance")
        pg.p("Low-cost autonomy is how most students first meet self-driving systems, and safety rules are exactly where "
             "end-to-end networks are weakest. Showing that a modular design can guarantee rule compliance on cheap hardware, and "
             "measuring precisely where perception still fails, is relevant to education, to small-scale robotics and to the wider "
             "question of how to combine learned perception with verifiable control.")
        pg.done()

        # 5 -------------------------------------------------------------- methodology + tools
        pg = Page(pdf, 5, "Design Methodology and Tools")
        pg.h("Development phases")
        ax = pg.axes(1.9)
        phases_diagram(ax)
        pg.h("Design principles")
        pg.bullets([
            "Modularity::perception (YOLO, CNN) is separate from decision (latch, supervisor) and actuation (kinematics, PWM, GPIO).",
            "Same code as the robot::the simulator calls the real gpiozero pin code through mock pins and reads the pins back.",
            "Nothing faked::training labels come from exact road geometry; every result is graded against simulator ground truth.",
            "Strict data splits::training, validation, test and experiment tracks are disjoint; real roads are test-only; sign "
            "images for testing come from the dataset's held-out images.",
            "Evidence per phase::each phase produced plots, videos and numbers before moving on.",
        ])
        pg.h("Tools and technologies")
        pg.table([
            ["Area", "Tools", "Used for"],
            ["Language / maths", "Python 3.12, NumPy, SciPy, pandas", "simulator, control, analysis"],
            ["Deep learning", "PyTorch 2.11 (CUDA), Ultralytics 8.4", "CNN training, YOLOv11n fine-tuning"],
            ["Vision / rendering", "OpenCV", "camera renderer, overlays, videos"],
            ["Hardware interface", "gpiozero (mock pins), Flask", "L298N pin control, Pi ↔ laptop link, HIL"],
            ["Data", "Roboflow 'Self-Driving Cars' (CC BY 4.0), OpenStreetMap (ODbL)", "sign images, real road shapes"],
            ["Visualisation", "Rerun, web dashboard (Flask + SSE), matplotlib", "live telemetry, results, figures"],
            ["Quality", "pytest (55 tests), git / GitHub", "kinematics, PWM, latch, GPIO round-trip"],
            ["Hardware (target)", "Raspberry Pi 3B+, L298N, DC motors, webcam, 4×AA", "the physical robot"],
        ], col_w=[1.55, 2.95, 2.57], fs=8)
        pg.h("Process")
        pg.p("1) Inspect the existing Pi code and model.  2) Build the simulator (roads, robot, motors) and camera.  3) Generate "
             "labelled data and check YOLO on it.  4) Train the CNN.  5) Close the loop with the supervisor and GPIO code.  6) Build "
             "dashboards.  7) Run the experiment matrix, analyse it and fix the bugs it exposes.", fs=9.3)
        pg.done()

        # 6 -------------------------------------------------------------- implementation + accuracy
        pg = Page(pdf, 6, "Model Implementation and Technical Accuracy")
        pg.h("Multi-task CNN architecture")
        ax = pg.axes(1.6)
        cnn_diagram(ax)
        pg.p("Trained on 22,500 simulated road images from 30 tracks (3,000 validation, 4,500 test), with labels from a pure-pursuit "
             "expert that knows the exact road. Segments start off-centre and crooked, and 40 % add random wobble, so the network "
             "learns to recover. Loss: Huber for ω and v, Gaussian negative log-likelihood for κ; 20 epochs, AdamW, batch 256; "
             "mirror flips negate ω and κ.", fs=9.2)
        pg.h("Accuracy on held-out data")
        pg.table([
            ["Model", "Sim mAP@0.5", "Real mAP@0.5", "Note"],
            ["YOLOv11n original", "0.531", "0.913", "domain shift to simulated images"],
            ["YOLO fine-tuned, sim only", "0.672", "0.514", "catastrophic forgetting"],
            ["YOLO fine-tuned, sim + real", "0.716", "0.961", "used in all runs"],
        ], col_w=[2.2, 1.25, 1.25, 2.37], fs=8.1, bold_rows=(3,))
        pg.table([
            ["CNN (κ label, λc)", "ω RMSE (rad/s)", "v RMSE (m/s)", "κ MAE (1/m)", "test set"],
            ["point, 0.5", "0.297 / 0.262", "0.053 / 0.055", "0.103 / 0.254", "random / real roads"],
            ["point, 0", "0.255 / 0.217", "0.050 / 0.057", "0.103 / 0.248", "random / real roads"],
            ["window, 0 (used)", "0.255 / 0.221", "0.054 / 0.057", "0.050 / 0.058", "random / real roads"],
        ], col_w=[1.6, 1.35, 1.3, 1.3, 1.52], fs=8.1, bold_rows=(3,))
        pg.bw_scatter(2.3)
        pg.p("Predicted vs true for the three CNN heads (window-κ model) on held-out random tracks (gray) and real "
                 "OpenStreetMap roads never seen in training (black).", fs=7.8, color=INK2, style="italic")
        pg.done()

        # 7 -------------------------------------------------------------- innovation
        pg = Page(pdf, 7, "Innovation and Depth")
        pg.bullets([
            "Scaled steering::the CNN learns turn rate at its normal speed; when a sign slows the robot we scale the turn rate by "
            "actual/normal speed, which keeps the same path (right). Worst error 2.55 cm vs 34 cm for curvature feedforward.",
            "Window curvature label::averaging road curvature over the visible 0.3–1.3 m instead of one point made the CNN "
            "generalise to real roads (error 0.25 → 0.058 /m).",
            "Range-based sign latch::distance from the sign's known size, limits applied at the sign, stop at the line, "
            "dilemma-zone rule at red, stop-sign wait-and-ignore, and a guard so a far green cannot release a near red.",
            "Sim + real fine-tuning::avoids catastrophic forgetting of real signs while adapting to the simulator.",
            "Real code in the loop::the actual PWM formula and GPIO pins run in every simulated step; a hardware-in-the-loop mode "
            "sends the command to the real motor.",
            "Real roads::two OpenStreetMap roads (Germany, India) scaled into the arena as held-out tests.",
            "Explainable perception::the CNN's path and curvature are drawn onto the camera image in a live dashboard.",
        ], fs=9.0)
        y0 = pg.y
        ax = pg.fig.add_axes([(ML + TW * 0.45) / W, (y0 - 2.15) / H, TW * 0.55 / W, 2.15 / H])
        yaw_diagram(ax)
        pg.fig.text((ML) / W, (y0 - 0.05) / H, "Why scaling matters", fontsize=11, weight="bold", color="black", va="top")
        txt = ("At ¼ of the normal speed, the raw learned turn rate would steer a path four times tighter than the road. "
               "Scaling by v/v̂_nom keeps the CNN's intended path at every speed.")
        for i, ln in enumerate(textwrap.wrap(txt, 52)):
            pg.fig.text(ML / W, (y0 - 0.35 - i * 0.18) / H, ln, fontsize=8.8, color=INK, va="top")
        pg.y = y0 - 2.25
        pg.image(os.path.join(ANN, "images", "dashboard_redlight.png"), 3.2,
                 "Live dashboard (track 4, t = 23.3 s): YOLO detects two red lights (boxes); the CNN's steering path (ribbon) "
                 "and road-curvature estimate (dots) are projected onto the road; the robot holds at the stop line "
                 "although the driver requests 45 units.")
        pg.done()

        # 8 -------------------------------------------------------------- results
        pg = Page(pdf, 8, "Result Analysis and Performance Evaluation")
        pg.p("297 closed-loop runs: 9 configurations × 5 held-out tracks × 3 seeds, plus battery sag, lighting shift, 100/200/400 ms "
             "latency and two real roads. All metrics are measured against simulator ground truth.", fs=9.2)
        pg.table([
            ["Configuration", "Laps done", "Error mean / max (cm)", "Lane depart.", "Reds run", "Over limit (s/lap)"],
            ["C1 CNN only", "100 %", "1.88 / 5.41", "0", "9", "4.49"],
            ["C3 full, raw yaw", "100 %", "1.53 / 5.75", "0", "0", "1.05"],
            ["C4 full, scaled yaw (default)", "87 %", "1.95 / 3.70", "0", "0", "0.44"],
            ["C4-GT perfect sign labels", "100 %", "1.83 / 3.70", "0", "0", "1.32"],
            ["C5 full, curv yaw", "60 %", "5.24 / 46.8", "8", "0", "0.48"],
            ["C7a curv, point κ, λc 0.5", "20 %", "10.38 / 47.3", "11", "0", "0.04"],
        ], col_w=[2.15, 0.8, 1.55, 0.85, 0.8, 0.92], fs=7.9, bold_rows=(3,))
        pg.bw_yaw(2.2)
        pg.p("Lateral error while a speed sign slows the robot on a bend, per held-out track: scaled yaw has the lowest worst case.", fs=7.8, color=INK2, style="italic")
        pg.h("Analysis")
        pg.bullets([
            "Safety at lights::0 red lights run in 105 runs with YOLO vs 18 without it: detection plus the latch is what makes it safe.",
            "Steering::scaled and raw stay in lane; every curvature-feedforward variant leaves the lane.",
            "Robustness::battery sag and lighting shift cause no departures; up to 200 ms latency is tolerated; at 400 ms the 300 ms "
            "watchdog keeps the motors off (fail-safe).",
            "Real roads::B 500 (Germany) driven cleanly (2.2 cm mean error); Thamarassery ghat completed but one S-bend causes a "
            "43 cm drift.",
            "32-track check::29/32 tracks completed with no departure and no red light run.",
            "Failures::all in perception: a missed red light (track 16), mis-steering beyond the trained heading range (track 12), "
            "the ghat S-bend, and safe stalls where a light is out of view.",
        ], fs=8.8)
        pg.image(os.path.join(ANN, "paper", "fig_osm.png"), 2.05,
                 "Held-out real road: the B 500 (Black Forest, Germany) from OpenStreetMap with the robot's simulated path mapped "
                 "back onto the map (left) and the same run in the simulator (right). Map data © OpenStreetMap contributors.")
        pg.done()

        # 9 -------------------------------------------------------------- conclusion
        pg = Page(pdf, 9, "Conclusion and Future Scope")
        pg.h("Conclusion")
        pg.p("We designed a modular vision-based controller for a low-cost differential-drive robot and evaluated it in 297 "
             "software-in-the-loop runs that execute the robot's own control, PWM and GPIO code. Keeping perception learned but rules "
             "explicit made every failure attributable and testable. With speed-scaled steering, a window-averaged curvature label "
             "and a detector fine-tuned on mixed simulated and real data, the default system kept lateral error within 2.55 cm during "
             "sign slowdowns on bends, ran no red lights on held-out tracks and drove a real German road cleanly.")
        pg.p("The experiments also produced negative results that matter: a kinematic consistency loss and a single-point "
             "curvature label hurt, curvature feedforward steering is fragile, a sim-only detector fine-tune forgets real signs, "
             "and the network's uncertainty does not warn on unfamiliar roads. All remaining failures are in perception, which "
             "points clearly at where future effort should go.")
        pg.h("Key takeaways")
        pg.bullets([
            "Modular beats monolithic for guarantees::rules in code are never 'forgotten'.",
            "Small design choices matter::how turn rate is scaled and how curvature is labelled changed outcomes more than model size.",
            "Simulation is a multiplier::hundreds of graded runs found bugs that a few physical tests would have missed.",
        ])
        pg.h("Future scope")
        ax = pg.axes(1.45)
        roadmap(ax)
        pg.bullets([
            "Hardware-in-the-loop on the real Pi::already implemented; calibrate the motor model from measured speed.",
            "Peak-curvature output::an offline check shows it would have prevented 96 % of the brief lateral-acceleration peaks.",
            "Training data::sharper, faster-changing bends, larger heading errors and some real camera footage.",
            "Closed-loop speed::wheel encoders, an IMU and a MOSFET driver instead of the L298N.",
            "Deployment::quantised models on an edge accelerator on board, removing the Wi-Fi link.",
        ], fs=9.0)
        pg.done()
    print("written", out)


if __name__ == "__main__":
    main()
