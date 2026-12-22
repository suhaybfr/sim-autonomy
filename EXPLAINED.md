# sim-autonomy: everything, explained

This document explains the whole project in plain language, so the team can **present it to an evaluator and answer
in-depth questions**: what we built, why each choice was made, how every piece works, what the results mean, and
where the weak spots are. The demos themselves run on the project owner's laptop (see `DEMO.md`), so you don't need
to install anything to use this document.

How to use it:
- **Before the presentation:** read Part 1 (big picture), Part 4 (results) and **Part 5 (presentation story and
  evaluator questions)**.
- **To answer "how exactly does X work?":** Part 3 explains each piece in depth; the table of contents is
  clickable.
- **To look at results yourself:** open `results/dashboard.html` and `results/report.html` from the repo in a
  browser. No install is needed.
- Setup and rebuild instructions are in the appendix at the end, in case they're ever needed.

---

## Table of contents

**Part 1 – The big picture**
- [1. What the robot is](#1-what-the-robot-is)
- [2. Why a simulator](#2-why-a-simulator)
- [3. The whole system in one picture](#3-the-whole-system-in-one-picture)
- [4. The golden rule: nothing is faked](#4-the-golden-rule-nothing-is-faked)

**Part 2 – What you have**
- [5. What's in the repo and what isn't](#5-whats-in-the-repo-and-what-isnt)
- [6. Folder-by-folder tour](#6-folder-by-folder-tour)

**Part 3 – How it works, piece by piece**
- [7. The roads (tracks)](#7-the-roads-tracks)
- [8. Real roads from OpenStreetMap](#8-real-roads-from-openstreetmap)
- [9. Signs, lights and the sign images](#9-signs-lights-and-the-sign-images)
- [10. The camera](#10-the-camera)
- [11. The robot's body: motors, battery, physics](#11-the-robots-body-motors-battery-physics)
- [12. The expert driver and the training data](#12-the-expert-driver-and-the-training-data)
- [13. Network 1: YOLO, the sign and light detector](#13-network-1-yolo-the-sign-and-light-detector)
- [14. Network 2: the multi-task CNN](#14-network-2-the-multi-task-cnn)
- [15. The sign latch: turning detections into rules](#15-the-sign-latch-turning-detections-into-rules)
- [16. The supervisor: choosing the speed](#16-the-supervisor-choosing-the-speed)
- [17. Steering: raw vs scaled vs curv](#17-steering-raw-vs-scaled-vs-curv)
- [18. From speed and turn rate to motor pins](#18-from-speed-and-turn-rate-to-motor-pins)
- [19. Latency and the watchdog](#19-latency-and-the-watchdog)
- [20. One control step, start to finish](#20-one-control-step-start-to-finish)
- [21. Driver mode](#21-driver-mode)
- [22. Hardware in the loop (the real Pi)](#22-hardware-in-the-loop-the-real-pi)
- [23. The dashboards and videos](#23-the-dashboards-and-videos)

**Part 4 – Experiments and results**
- [24. How the experiments were run](#24-how-the-experiments-were-run)
- [25. What every metric means](#25-what-every-metric-means)
- [26. Results, and what they mean](#26-results-and-what-they-mean)
- [27. Failures, bugs we found, and honest limits](#27-failures-bugs-we-found-and-honest-limits)
- [28. The paper](#28-the-paper)

**Part 5 – Presenting it and answering questions**
- [29. The presentation story](#29-the-presentation-story)
- [30. Evaluator questions, with answers](#30-evaluator-questions-with-answers)

**Part 6 – Reference**
- [31. Every important number, and where it lives](#31-every-important-number-and-where-it-lives)
- [32. Glossary](#32-glossary)
- [33. FAQ](#33-faq)
- [34. Troubleshooting](#34-troubleshooting)

**Appendix – Running and rebuilding it (optional)**
- [A1. Getting access and installing](#a1-getting-access-and-installing)
- [A2. Five levels of "running it"](#a2-five-levels-of-running-it)
- [A3. Rebuilding everything from scratch](#a3-rebuilding-everything-from-scratch)

---

# Part 1 – The big picture

## 1. What the robot is

The original project (in the folder `../traffic-sign-speed-control/`, *not* part of this repo) is a small robot
car:
- **Raspberry Pi 3B+** with a USB webcam (640×480 at 20 frames per second).
- **L298N motor driver** (an "H-bridge": a chip that lets a small computer switch a motor on, off, forwards and
  backwards, and control its power with PWM).
- DC motors powered by **4 AA batteries** (6.4 V when fresh, about 5.0 V near the end of a run).
- A **knob (KY-040 rotary encoder) and keyboard** that act as the accelerator pedal.

What the original code did:
1. The Pi streams camera video to a laptop.
2. The laptop runs a **YOLO** neural network that recognizes traffic signs (speed limits 10–120, Stop, Red Light,
   Green Light).
3. When it sees "Speed Limit 30", it tells the Pi, and the Pi caps the motor power:
   `duty = min(your_throttle, limit) / 120`.

So the original robot could **slow down for speed signs** while you drove it. It couldn't steer itself, didn't react
to lights or stop signs, and treated "motor power" as if it were "speed".

The **research idea** (in the draft paper, `IEEE_Conference_Template__1_.pdf`) is much bigger: a robot that
**drives itself** with
- YOLO for the signs (the rules),
- a second neural network, a **multi-task CNN**, that looks at the road and outputs how much to turn, how fast to
  go, and how curved the road is, and
- a **supervisor**: plain, non-AI code that combines all of that safely ("never go faster than the sign says, and
  slow down for tight bends").

## 2. Why a simulator

To test the full idea for real you need a finished two-motor chassis, a track, signs, a way to measure where the
robot actually is, hundreds of test runs, and batteries that behave the same each time. We didn't have that.

So we built a **simulator**, the same idea as a flight simulator for pilots:
- It **draws what the camera would see** (road, grass, sky, trees, signs, lights).
- It **runs the real control code** on those images: the same YOLO, the CNN, the supervisor, and the same
  formulas that would set the PWM on the Pi.
- It **simulates the motors and the robot's motion**, including annoying real-world effects: the battery running
  down, motors that won't start below a minimum power, one motor slightly weaker than the other.
- Because the simulator knows the **exact truth** (where the robot really is, where the lane centre is, what the
  sign really says), it can grade every run precisely.

This kind of setup is called **software-in-the-loop (SIL)**: the software that would run on the robot is "in the
loop" with a simulated world instead of a real one.

## 3. The whole system in one picture

```
 ┌──────────── simulated world ─────────────┐
 │ road + lanes + signs + lights + scenery  │
 │ robot position (x, y, heading)           │
 └───────┬──────────────────────────────────┘
         │ camera renders a 640×480 image
         ▼
 ┌───────────────┐        ┌──────────────────────────┐
 │ YOLO          │        │ multi-task CNN           │
 │ "Red Light"   │        │ looks at the road strip: │
 │ "Speed Lim 30"│        │  ω̂  how much to turn     │
 │ + box size    │        │  v̂  how fast is normal   │
 └──────┬────────┘        │  κ̂  how curved, ± σ      │
        ▼                 └────────────┬─────────────┘
 ┌──────────────────┐                  │
 │ sign latch       │  v_sign          │
 │ (rules, range,   ├────────┐         │
 │  stop lines)     │        ▼         ▼
 └──────────────────┘   ┌─────────────────────────────┐
                        │ supervisor                  │
                        │ v = min(v̂, v_sign, v_curv)  │
                        │ smooth it (slew + jerk)     │
                        │ turn rate ω (scaled mode)   │
                        └──────────────┬──────────────┘
                                       ▼
                        ┌─────────────────────────────┐
                        │ wheel speeds (kinematics)   │
                        │ → PWM duty (Eq. 9)          │
                        │ → GPIO pins (mock gpiozero) │
                        └──────────────┬──────────────┘
                                       ▼
                        ┌─────────────────────────────┐
                        │ motor model (battery, dead- │
                        │ zone, lag) → robot moves    │
                        └──────────────┬──────────────┘
                                       └──► back to the top, 20 times a second
```

## 4. The golden rule: nothing is faked

From day one the rule was **every number shown must come from the real simulator, real neural-network inference,
or real controller code**. That means:
- Training labels (how much to turn, how curved the road is, where the sign boxes are) are computed from the exact
  geometry of the simulated road. Nobody drew boxes by hand, and nothing was guessed.
- Results are measured against the simulator's ground truth, never against what the robot *thinks*.
- When something failed, it's reported as a failure (see Section 27), not hidden.
- One honest caveat about history: driver mode was first built **before** the CNN existed, so it temporarily
  steered with the simulator's ideal path. That was replaced with the real CNN later. It never affected the
  autonomous results or experiments. Details in Section 21.

---

# Part 2 – What you have

## 5. What's in the repo and what isn't

The repo is about 255 MB. Big generated files were left out because they can be regenerated (appendix A3) and
are too large for GitHub.

| Thing | In the repo? | Why / how to get it |
|---|---|---|
| All code (simulator, control, networks, dashboards, scripts, tests) | ✅ | |
| **Trained weights** (`weights/*.pt`: YOLO original / sim / mix; CNN ×3) | ✅ | So you can run everything without training |
| Sign images cut from the dataset (`assets/signs/`) | ✅ | Used by the renderer |
| OpenStreetMap raw data + map tiles (`data/osm/`) | ✅ | Real roads work offline |
| **All experiment results** (`results/metrics.csv`, 297 run logs in `results/runs/`, figures, report, dashboards) | ✅ | Every number in the paper can be recomputed from these |
| Demo recordings (`results/demo_t4.rrd`, `demo_b500.rrd`, mp4 videos) | ✅ | Backups for demos |
| Python environment (`.venv/`, ~8 GB) | ❌ | Recreate with the install steps (appendix A1) |
| Generated training images (`data/cnn/`, `data/yolo/`, ~1.4 GB) | ❌ | `python data/generate.py` (~5 min) |
| Copies of the real dataset (`data/real/`, `data/real_test/`) | ❌ | Download the Roboflow dataset (appendix A3); only needed to *re-train* or *re-score* YOLO |
| YOLO training scratch folders (`runs/`) | ❌ | Regenerated by training; the final weights are already in `weights/` |
| `results/demo_t7.rrd` (78 MB) | ❌ | Too big for GitHub; the mp4 of that run is included |
| Old single-lane results (`results/archive_single_lane/`) | ❌ | Superseded |
| The original Pi project (`../traffic-sign-speed-control/`) | ❌ | Separate repo; we never modified it. Its YOLO weights were copied to `weights/yolo_signs.pt` |

**The practical consequence:** with only the repo you can install it, run every demo, open every dashboard, and
recompute every table and figure from the saved logs. You can also re-run all experiments, since the trained
weights are included. To **re-train** the networks you first regenerate the data, and for YOLO you also download
the real dataset.

## 6. Folder-by-folder tour

```
sim-autonomy/
├── config.py            ALL the numbers (camera, robot, motors, limits, ...), each tagged with where it came from
├── demo.py              the demo page: press a scenario, watch it drive
├── run.py               the one control loop: see -> decide -> move -> log (the main program)
├── scripts/drive.py     driver mode: you control throttle, the CNN steers, rules are enforced
├── train.py             trains the multi-task CNN
├── experiments.py       runs the 297 experiment runs
├── report.py            makes results/report.html + figures from the runs
├── dashboard.py         the Rerun dashboard (recordings and live)
├── webdash.py + web/    the demo page (localhost:8050) and the results-dashboard template
├── sim/                 the simulated world
│   ├── track.py           road shape, lanes, curvature, texture
│   ├── roads.py           make_road(seed or "osm:...") – the one entry point for any road
│   ├── world.py           where signs / lights / stop lines / trees go
│   ├── signs.py           cuts sign images out of the real dataset; serves them by split
│   ├── camera.py          renders camera images + automatic labels
│   ├── robot.py           differential-drive kinematics (how the robot moves)
│   ├── motor.py           motor + battery + L298N model
│   ├── expert.py          the "perfect driver" used to make training labels
│   ├── metrics.py         grades a run against the truth
│   ├── overlay.py         draws HUD, boxes, the map panel; km/h conversions
│   ├── cnn_viz.py         draws the CNN's predicted path on the camera image
│   └── video.py           converts videos to H.264 so they play anywhere
├── control/             the robot's brain (this is the code that would run for real)
│   ├── regulatory.py      the sign latch: debounce, range, stop lines, lights, stop signs
│   ├── supervisor.py      speed = min(...), smoothing, yaw modes
│   ├── actuation.py       wheel kinematics, saturation, PWM mapping (Eq. 8, 9)
│   ├── gpio_actuator.py   sets the actual gpiozero pins (mock pins in the simulator)
│   ├── messaging.py       network delay emulation + watchdog
│   ├── hil.py             hardware-in-the-loop client (talks to the Pi)
│   └── motor_calib.py     turns measured motor data into model parameters
├── models/mtcnn.py      the CNN architecture + loading + prediction
├── data/                data generation, YOLO checks/fine-tuning, OpenStreetMap tools
├── pi/hil_server.py     the small server that runs ON the Raspberry Pi for hardware-in-the-loop
├── tests/               55 automatic tests (pytest)
├── weights/             trained networks
├── assets/signs/        sign / light images (train split and eval split)
├── results/             everything measured: metrics, logs, figures, report, dashboards, videos
├── reference/           the original YOLO training record (for the paper's 95.91% number)
├── README.md            setup + wiring table
├── DEMO.md              step-by-step demo script
├── CLAUDE.md            the full project log: every decision, result and bug, in order
├── BRIEF.md             the original specification
└── EXPLAINED.md         this file
```

---

# Part 3 – How it works, piece by piece

## 7. The roads (tracks)

**Code:** `sim/track.py`, `sim/world.py`, `sim/roads.py`.

**Every random track comes from a number (its "seed").** Track 4 is always the same track; seed 2003 is always
the same. That's what makes experiments repeatable.

How a track is made:
1. Pick 8–12 random points around a circle (radius 2–4.5 m) and draw a smooth closed curve through them, a
   **periodic cubic spline** (like bending a flexible ruler through pins on a board).
2. Scale it to fit inside a 10 m × 10 m "arena" (the floor area).
3. **Reject tracks that are too twisty or that come too close to themselves:** curvature at most 1.6 per metre
   (a tightest radius of about 0.6 m on the centreline), and different parts of the road at least 1.7 m apart.
   Otherwise the robot could see a road behind a bend and get confused.
4. **Two lanes, Indian style (drive on the LEFT).** Each lane is 0.35–0.45 m wide, and the width varies smoothly
   along the track. The robot drives in the centre of the left lane. There are white edge lines, a dashed white
   centre line, a dirt verge and grass.
5. **Surface:** the track alternates between smooth and rough (gravelly) segments of at least 2 m each. The expert
   driver (Section 12) goes slower on rough and narrow parts, which gives the CNN something to learn for its speed
   output.

**Curvature (κ, "kappa")** is the key road quantity. κ = 1 / radius of the bend. A straight road has κ = 0; a bend
with a 1 m radius has κ = 1 per metre. Positive means bending left. Because the robot drives in the left lane, the
lane's own curvature differs slightly from the centreline's (an inner lane on a left bend is tighter), and the code
uses the **lane's** curvature (`lane_curvature`).

**Track number ranges, kept strictly separate:**

| Seeds | Used for |
|---|---|
| 1000–1029 | training data |
| 1030–1033 | validation data (checking training progress) |
| 1034–1039 | test data (scoring the networks) |
| 2000–2004 | the experiments (never seen in training) |
| 1–30 | the demo safety check |
| `osm:...` | the two real roads (never seen in training) |

## 8. Real roads from OpenStreetMap

**Code:** `data/osm_fetch.py`, `data/osm_roads.py`. Data © OpenStreetMap contributors (ODbL licence).

To make the claim "this works on real road shapes" we took **two real roads** from OpenStreetMap (OSM, the free,
volunteer-made world map):
- **B 500, Black Forest, Germany:** 1.83 km of a real road, with real tagged speed limits (60 and 50 km/h) and one
  real traffic signal.
- **Thamarassery ghat road, Kerala, India:** 1.62 km of a winding mountain approach, limit 80 km/h (OSM says 85;
  we round down to the nearest 10 because the sign images only exist in steps of 10, and the file marks it
  "ROUNDED").

How a real road becomes a simulator track:
1. **Download** the road's pieces ("ways") from OSM's Overpass service. The raw downloads are saved in
   `data/osm/raw/`, so this never needs the internet again.
2. **Stitch** the pieces into one continuous line (a graph search for the longest path).
3. **Smooth** the shape over about 12 m. OSM points are hand-placed and jagged, and raw zig-zags would look like
   impossible micro-bends.
4. **Scale it down** to fit the 10 m arena: 1:166 for the B 500 and 1:106 for the ghat. A stretch is chosen that
   fits and doesn't fold back onto itself.
5. **Speed limits** come from the OSM tags. Where a tag is missing, a national default is used and marked
   "DEFAULTED". Traffic signals become traffic lights.
6. The first sign is placed 2.5 m in so the robot can see it.

These two roads were **never used for training**. They are a pure test of "does the CNN generalise to real road
shapes?" (Answer: the B 500 yes, the ghat's sharp S-bend no; see Section 26.)

Honest limits: lane width is not to scale, and the physics doesn't scale perfectly (a real car's sideways forces
at 80 km/h aren't matched). The ghat road's famous hairpins couldn't be fitted at any single scale, so we used its
winding approach.

The slide `results/slides/osm_b500_black_forest.png` shows the real map with the robot's simulated path drawn back
onto it.

## 9. Signs, lights and the sign images

**Code:** `sim/world.py` (placement), `sim/signs.py` (images).

**Where signs go** on a random track:
- A **low limit** (e.g. 10/20/30) 0.7–1.0 m before each tight bend, and a **higher limit** (60–120) after the bend.
  This mimics real roads.
- Higher limits at the start of straights.
- **1–2 traffic lights**, cycling red for 5 s and green for 10 s with random timing.
- **1 stop sign.**
- All on the **left verge**, 0.18 m outside the road edge, at least 1.2 m apart. Signs are 0.25 m tall on a
  0.25 m post (a size you could print for an indoor track).
- **Stop lines** are painted across the left lane: 0.10 m before stop signs, and 1.0 m before each light (the
  light stands beyond its line, like real far-side signals, so the robot can still see it while waiting).
- Trees (up to ~90) as scenery, at least 0.45 m off the road. They can hide signs, like real life.

**Where the sign pictures come from.** Not drawn by us: they're **cut out of a real photo dataset**, the Roboflow
"Self-Driving Cars" dataset (CC BY 4.0, ~5,000 images), the same kind of data the original YOLO was trained on.
`sim/signs.py` cuts out each labelled sign, makes it square, masks it round (speed signs) or octagonal (stop), and
drops crops that are too small, too dark or cut off.

**The split rule (important for honesty).** The dataset has train / valid / test parts. YOLO was trained on the
*train* part, so if we rendered *train* sign images in our test runs, YOLO would be recognising pictures it had
literally memorised and look better than it is. So:
- `assets/signs/train/`: crops from dataset TRAIN images, used **only** to make training data.
- `assets/signs/eval/`: crops from dataset VALID + TEST images, used **only** for testing, experiments and demos.

A test (`tests/test_camera.py`) checks this rule automatically.

## 10. The camera

**Code:** `sim/camera.py`.

The simulated camera matches the robot's: 640×480 pixels, 70° wide field of view, mounted **0.20 m high**, tilted
**5° down**, 8 cm in front of the wheel axle.

How an image is drawn (no game engine, just maths):
1. **The ground.** For every pixel below the horizon, the code works out which point on the floor that pixel looks
   at (a "ray" from the camera through the pixel, intersected with the floor). This is computed once. Each frame,
   it looks up that floor point in a big top-down picture of the track (the "texture").
2. **Anti-aliasing.** Far-away ground squeezes many texture pixels into one screen pixel, which causes shimmering.
   So the texture is stored at 6 sizes (a "mip pyramid") and far rows use the smaller versions.
3. **Sky and hills.** A 360° panorama that stays fixed to the world, so it turns as the robot turns.
4. **Signs and lights.** Each sign image is warped onto its position in 3D and pasted in, far to near, so near
   things cover far things. Trees are flat cut-outs ("billboards") that can hide signs.
5. **Lighting variety** (training only): random brightness, contrast, blur and noise.

**Automatic labels.** While drawing, the camera also records which object each pixel belongs to (an "ID buffer").
That gives each sign's exact visible box for YOLO training, but only if the sign faces the camera, at least half of
it is visible, and it's at least 10 px tall.

**Speed:** about 24 ms per frame (~42 frames per second), faster than the 20 Hz the robot needs.

**Sizes that matter later:** a 0.25 m sign is 114 px tall at 1 m, 57 px at 2 m and 23 px at 5 m. The top of a sign
leaves the picture when you're closer than 0.72 m.

## 11. The robot's body: motors, battery, physics

**Code:** `sim/robot.py`, `sim/motor.py`, `config.py`.

**Differential drive.** Two driven wheels, one each side, no steering wheel. You turn by running one side faster,
like a tank or a wheelchair. Wheel spacing L = 0.15 m, wheel radius 3.3 cm, top speed 1.0 m/s.
- Body speed v = average of the two wheel speeds.
- Turn rate ω ("omega", radians per second) = (right − left) / L.

**The motor model** is where reality's annoyances live. The controller does **not** know about any of these:
- **Deadzone (stiction):** below a minimum power the motor doesn't turn at all: 18% duty for the left motor, 21%
  for the right.
- **Battery sag:** 6.4 V fresh, sagging linearly to 5.0 V over 4 minutes (the "battery sag" experiment). The L298N
  itself wastes about 2 V, so the motors get 4.4 V falling to 3.0 V. Less voltage means a lower top speed *and* a
  bigger deadzone.
- **Mismatch:** the right motor is 4% weaker than the left, so equal power makes the robot curve.
- **Lag:** motors take ~0.08 s to respond (a first-order lag).

The formula per wheel (paper Eq. 16):
`steady speed = gain × 1.0 m/s × max(0, duty × V_motor − u_min × V_fresh) / ((1 − u_min) × V_fresh)`,
then the actual speed chases that with the 0.08 s lag.

Physics runs at **200 Hz** (10 small steps per 20 Hz control step) for accuracy.

## 12. The expert driver and the training data

**Code:** `sim/expert.py`, `data/generate.py`.

A neural network learns by example, so we need examples of good driving with the right answers attached.

**The expert** is a simple, perfect-information driver that **cheats**: it knows the exact road geometry. It uses
**pure pursuit**: pick a point on the lane centre 0.40 m ahead, and steer along the circle that passes through it.
For each moment it produces the "right answers" (labels):
- **ω\*:** the turn rate the expert would command right now, from where the robot actually is.
- **v\*:** the expert's normal speed: 0.5–0.9 m/s, slower on rough and narrow road.
- **κ\*:** the road's curvature ahead (see the "window" discussion in Section 14).

**Teaching recovery.** If the training data only shows perfect driving, the network never sees what to do when
it's slightly off, and small mistakes snowball. So the generator deliberately makes mistakes:
- Each segment (4–12 s of driving) often **starts off-centre** (up to ±15 cm) and **crooked** (up to ±20°).
- 40% of segments add **random wobble** to what the robot actually does (a smooth random process).
- But the **labels are always the expert's correct answer** for wherever the robot really is. The network learns
  "if the road looks like this, steer back like that".
- 70% of segments get random lighting changes.

**What one training sample is:** the camera's **road strip** (rows 240–480 of the image, below the horizon, shrunk
to 200×66 pixels) plus the three labels. Frames are saved 10 times a second.

**How much:** 22,500 training samples (30 tracks), 3,000 validation (4 tracks), 4,500 test (6 tracks), and 1,500
from the two real roads (test only). For YOLO: 1,265 / 156 / 456 labelled full frames. Generation takes ~5 minutes
with 8 CPU workers. `results/phase3/data_summary.csv` has the statistics.

## 13. Network 1: YOLO, the sign and light detector

**Code:** `data/yolo_check.py`, `data/yolo_finetune_mixed.py`, `sim/overlay.py` (`yolo_detections`).

**What YOLO is:** "You Only Look Once", a standard object detector. Given an image, it returns boxes with a class
name and a confidence, e.g. `Red Light, 0.93, box (55,130)-(75,188)`. Ours is **YOLOv11n** ("n" = nano, the
smallest: 2.6 million parameters, 5.5 MB) with 15 classes.

**Step 1 – the original model** came from the team's Pi project. On its own validation data it scored 95.91%
mAP@0.5 (see the glossary), recorded in `reference/yolo_train_results.csv`.

**Step 2 – does it work on our simulated images?** Only partly: **0.531** mAP@0.5. The simulated look is a
different "domain" (different lighting, sizes and backgrounds).

**Step 3 – fine-tune on simulated images only.** Sim score up to 0.672, but its score on **real** photos fell from
0.913 to **0.514**. It forgot the real world. This is **catastrophic forgetting**: a network retrained on new data
overwrites what it knew. A model that's great in the sim and bad on the real robot is useless.

**Step 4 – fine-tune on simulated + real images mixed** (30 rounds). Sim **0.716**, real **0.961**. Best of both,
and this model (`weights/yolo_signs_mix.pt`) is used everywhere.

**Recall by distance** (how often a sign is found): 83–90% within 3 m, 65% at 3–4 m, 51% at 4–6 m. Far signs are
small and hard, which is why the latch ignores tiny boxes (Section 15).

## 14. Network 2: the multi-task CNN

**Code:** `models/mtcnn.py`, `train.py`.

**What it sees:** only the road strip (200×66 pixels), not the sky.

**What it outputs (three "heads", hence "multi-task"):**
1. **ω̂, turn rate**: how much to turn, in rad/s, between −3 and +3.
2. **v̂_nom, nominal speed**: how fast the expert would drive here, between 0 and 1 m/s.
3. **κ̂, road curvature**, *plus* how unsure it is (**σ**, a standard deviation). Predicting your own uncertainty is
   called "heteroscedastic" or "aleatoric" uncertainty.

**Architecture:** the classic NVIDIA PilotNet shape: 5 convolution layers (24, 36, 48, 64, 64 filters), each with
batch-norm and ELU activation, then layers of 100 and 50 neurons, then the heads. 252,000 parameters, tiny. It
runs in about 2 ms on a GPU (about 1 ms per raw forward pass).

**How it learns (the loss):**
- ω and v: **Huber loss**, which is like squared error but less upset by outliers.
- κ: **Gaussian negative log-likelihood**. It's punished for being wrong *and* for claiming to be sure when it's
  wrong. So σ becomes meaningful.
- Optional **consistency term** λc: push ω̂ ≈ v̂ × κ̂ (physics says turn rate = speed × curvature).
- After training, one number (a "temperature") is fitted so the σ values are well calibrated.
- **Augmentation:** random brightness/contrast, small shifts, and **mirror flips** (flip the image left-right and
  negate ω and κ, which doubles the data and balances left and right bends).
- 20 rounds (epochs), batch 256, AdamW optimiser, ~45 s per model on the GPU.

**Three versions were trained, and two lessons came out of it:**

| Model file | κ label | λc | Result |
|---|---|---|---|
| `mtcnn.pt` | point (0.3 m ahead) | 0.5 | consistency term **hurts** steering (ω error 0.297 vs 0.255) |
| `mtcnn_lc0.pt` | point | 0 | good on random tracks, **bad on real roads** (κ error 0.25) |
| **`mtcnn_kwin.pt`** (used) | **window mean 0.3–1.3 m** | 0 | κ error **0.050** random / **0.058** real roads |

- **Lesson 1, the consistency term hurts.** The expert's ω\* includes *corrections* (steering back to the centre),
  so it doesn't equal speed × road curvature. Forcing that equation fights the data.
- **Lesson 2, "window" curvature generalises.** Curvature at one point 0.3 m ahead changes very fast on real roads
  (scaled down, their bends start and end abruptly), so it's nearly unpredictable from one image. The average over
  the visible stretch (0.3–1.3 m) is smooth and learnable. On real roads the error fell from 0.25 to 0.058.
- **Caveat:** σ is honest on random tracks (64% of errors within 1σ, where ~68% would be perfect) but overconfident
  on real roads (47%). It doesn't warn you when it's out of its depth.

## 15. The sign latch: turning detections into rules

**Code:** `control/regulatory.py` (the class `SignLatch`). This is where most of the subtle engineering is. Tests:
`tests/test_regulatory.py`.

YOLO gives boxes per frame. The latch turns that flickering stream into calm, correct driving rules.

**1. Parsing**, exactly like the Pi's code: a class name starting with "Speed Limit" → take the number. Only
detections with confidence ≥ 0.5 count.

**2. Debounce:** a sign must be seen **3 frames in a row** before it counts, to ignore one-frame glitches. The
count is kept **separately per class**, so a near sign doesn't starve a far one.

**3. Speed units:** limit X → X/120 m/s (so 120 → 1.0 m/s and 30 → 0.25 m/s), matching the Pi's `/120`. On screen
we call these "km/h-eq".

**4. Range from size.** We know the printed sign is 0.25 m tall, so its pixel height tells the distance:
`distance = focal length (457 px) × 0.25 m / box height`. A 57 px sign is ~2 m away. Between detections the
distance is updated by how far the robot drove ("dead reckoning"). Boxes **cut off by the image edge** aren't used
for ranging, because a cut box looks smaller than it is.

**5. Act at the right place**, not at first sight:
- **Lower speed limits apply at the sign.** The robot brakes gently beforehand (0.4 m/s², comfortable) so that it's
  at the new speed when it reaches the sign. Several upcoming signs wait in a queue.
- **Red lights and stop signs: stop at the stop line**, not wherever the light was first seen.

The first version did act at first sight ("immediate" mode, still available as `--latch immediate`). It stopped
~4 m before red lights, and from there the green was too small to see, so the robot waited forever.

**6. Red light rules:**
- Only the **nearest** light (the biggest box) counts.
- Lights smaller than 30 px (more than ~3.8 m away) are ignored, so a light across the track can't stop you.
- **Dilemma zone:** if the light turns red when you're too close to stop safely, go through, as real drivers are
  taught. Precisely: go if `v²/(2×1.5) + 0.1×v > distance to line + 0.5 m`.
- **Green** releases the stop, but only if the green box is at least 70% as tall as the red one was. Without that
  rule a *farther* green light could release you at a nearer red (a real bug we found; see Section 27).
- Stopped at red but no light visible for 2 s → creep forward slowly (0.1 m/s) to find it.

**7. Stop signs:** stop at the line, wait **2 s**, resume the **previous** limit, then **ignore that stop sign until
it has left the camera view**. Otherwise the robot would see it again and stop forever.

**8. Not reading unreliable boxes:** speed signs under 32 px (more than ~3.6 m away) or touching the image border
are not read. Both caused real misreads in testing, e.g. a half-visible "50" read as "10", which made the robot
crawl.

## 16. The supervisor: choosing the speed

**Code:** `control/supervisor.py`.

Every step the supervisor takes the **smallest** of the speed suggestions (paper Eq. 7):

```
v_cmd = min( v̂_nom   (what the CNN thinks is normal here),
             v_sign  (the latched rule: limit, 0 for red/stop),
             v_curv  (safe cornering speed),
             1.0 m/s (top speed) )
```

**Safe cornering speed:** sideways acceleration on a bend = v² × κ. Keep it under a_y,max = 0.8 m/s²:
`v_curv = sqrt(0.8 / (|κ̂| + 0.05))` (the 0.05 avoids dividing by zero on straights). With `--uncert`, σ is added
to |κ̂| so the robot slows more when the CNN is unsure.

**The "active constraint"** is whichever one won. The dashboards show it (e.g. "sign", "cnn_nominal",
"curvature").

**Smoothing (slew and jerk limits).** Speed can't jump: acceleration is limited to 0.5 m/s², braking to 1.5 m/s²,
and **jerk** (how fast the acceleration itself changes) to 1.0 m/s³. That's why the robot eases into and out of
stops instead of slamming. A teammate complained "it stops too suddenly", and this fixed it. In a real emergency
(full braking demanded), the jerk limit relaxes to 10 m/s³.

## 17. Steering: raw vs scaled vs curv

**Code:** `control/supervisor.py`. This is one of the main research results.

The CNN's ω̂ was learned from an expert driving at its *normal* speed. But when a 10 km/h sign makes the robot crawl
through a bend, what turn rate should it use?

Think of a road bend with a 1 m radius. To follow it:
- at 0.8 m/s you need ω = 0.8 rad/s;
- at 0.2 m/s you need ω = 0.2 rad/s.

The **path** is the same; only the **rate** changes. Three options were compared:

| Mode | Formula | Idea | Verdict |
|---|---|---|---|
| **raw** | ω = ω̂ | use the CNN's number as is | at low speed it turns too hard for the actual speed (over-steers) |
| **scaled** (default) | ω = ω̂ × v_ref / v̂_nom | keep the CNN's *path*, scale the rate to the real speed | best worst-case, no departures |
| **curv** | ω = v_ref × (κ̂ + 0.5 × (ω̂/v̂_nom − κ̂)) | steer by road curvature plus a correction | turns in too early and overshoots; fails often |

Why curv fails: κ̂ is the average curvature of the road 0.3–1.3 m *ahead*, centred ~0.8 m ahead. Steering by it
makes the robot turn before it reaches the bend, then overshoot.

In all modes ω is limited to ±3 rad/s and set to 0 while stopped for red or a stop sign.

## 18. From speed and turn rate to motor pins

**Code:** `control/actuation.py`, `control/gpio_actuator.py`.

**1. Wheel speeds** (Eq. 13): `v_left = v − (L/2) ω`, `v_right = v + (L/2) ω`.

**2. Saturation** (Eq. 14): if a wheel would need more than the top speed, scale **both** down by the same factor.
Clipping only one would change the turn.

**3. PWM duty with deadzone compensation** (Eq. 15, "Eq. 9" in the code):
- wheel speed below 0.01 m/s → duty 0, both direction pins LOW (stop);
- otherwise `duty = u_min + (1 − u_min) × |v_wheel| / v_max`, so even a slow command gets past the deadzone.

The Pi's original `duty = speed / 120` has no such offset. At SL10 that's duty 0.083, below the 0.18–0.21 deadzone,
so the robot wouldn't move. `--pwm_map pi_linear` reproduces that behaviour.

**4. Pins.** Exactly the real wiring (README table): left ENA = GPIO12 (PWM), IN1 = 17, IN2 = 27; right ENB = 13
(PWM), IN3 = 22, IN4 = 23. Forward = (HIGH, LOW), reverse = (LOW, HIGH), stop = (LOW, LOW).

In the simulator these are **gpiozero mock pins**: the same library calls as on the Pi, with fake pins underneath.
The simulator then **reads the duty back from the pins** and feeds that to the motor model. So the GPIO code is
exactly what would run on the real robot.

## 19. Latency and the watchdog

**Code:** `control/messaging.py`.

On the real robot the camera is on the Pi and the networks are on a laptop over Wi-Fi, so messages arrive late.
The simulator can add a delay (`--latency_ms 100`) and random jitter (`--jitter_ms`).

**Watchdog:** if the newest message is older than **300 ms**, the motors are switched off. A frozen link must
never leave the robot driving blind. At 400 ms latency every message is "too old", so the robot (correctly) never
moves.

## 20. One control step, start to finish

Here's what happens 20 times every second in `run.py`:

1. **Where am I?** (truth, used only for grading and lap counting) Find the robot's position along the road and its
   offset from the lane centre.
2. **Take a picture.** The camera renders the 640×480 image at the robot's pose and time (lights change with time).
3. **YOLO** finds signs and lights (~7 ms).
4. **CNN** reads the road strip and gives ω̂, v̂_nom, κ̂, σ (~2 ms).
5. **Network delay:** the message goes into the delay line and comes out after the set latency.
6. **Watchdog check:** if the message is too old → motors off, skip to step 10.
7. **Latch** updates the rules (Section 15) → v_sign.
8. **Supervisor** → v_cmd = min(...), smoothed → v_ref; turn rate in scaled mode → ω.
9. **Kinematics → saturation → PWM duty → pins.**
10. **Read the pins back** → motor model (10 steps at 200 Hz) → the robot moves.
11. **Log everything** (≈60 values) into the run's CSV log; optionally send it to the dashboards.
12. Stop when the lap is done, or the robot is **lost** (more than 25 cm beyond its lane edge), or 180 s have
    passed.

## 21. Driver mode

**Code:** `scripts/drive.py`. Run `python scripts/drive.py --seed 4 --web`.

**You** control the throttle with **W** (+5 units), **S** (−5) and **Space** (0), like the Pi's keyboard. Units are
km/h-style, 0–120. The robot **steers itself with the CNN** and **enforces the rules**: if you floor it towards a
30 sign it holds you at 30; at a red light it stops even if you're still holding the throttle.

`v_cmd = min(your request, v_sign, v_curv, v_max)`: the same supervisor with your request in place of the CNN's
speed.

**History (honest):** driver mode was written before the CNN existed, so at first the steering was a placeholder
using the simulator's true path. This was labelled on screen. It was replaced by the real CNN later and the
placeholder has since been removed. Driver mode is now literally the same loop as `run.py`, with your throttle in place of
the CNN's speed.
**Autonomous runs and all experiments always used the CNN.**

## 22. Hardware in the loop (the real Pi)

**Code:** `pi/hil_server.py` (runs on the Pi), `control/hil.py`, `scripts/calibrate_motor.py`,
`control/motor_calib.py`.

The bridge from simulation to reality: the simulator drives, but the **left wheel's PWM command is also sent to a
real motor** on the Pi's L298N. If the motor has an LM393 slot sensor, its measured speed is logged next to the
simulated one.

**On the Pi:** copy `pi/hil_server.py` next to the Pi's `main.py`, then run
`python hil_server.py --enc_pin 24 --slots 20`. It also has a 300 ms watchdog that stops the motor.

**Calibrate** (measures the real deadzone, top speed and lag):
`python scripts/calibrate_motor.py --pi_url http://<pi-ip>:5000 --battery_v 6.2`

**Drive with the real motor:**
`python scripts/drive.py --hil left --pi_url http://<pi-ip>:5000 --motor_calib results/hil/calib_left.json --web`

**Status:** tested only against a simulated "fake motor" (`--mock --emulate`). The fit recovered the fake motor's
deadzone, lag and rpm to within 1–3%. **Not yet run on the real Pi.** That's the obvious next step.

## 23. The dashboards and videos

| Tool | How to open | What it's for |
|---|---|---|
| **Demo page** | `python demo.py` (or `--web` on `run.py` / `drive.py`), then http://127.0.0.1:8050 | Demos: scenario buttons, plain-language reasons, driver throttle, cut-the-link and dusk switches; an engineering view with charts underneath |
| **Rerun** | `--rerun_live` (live) or `--record x.rrd`, then `rerun x.rrd` | Scrubbable timeline of every signal; tabs Perception / Multi-task CNN / Supervisor / Vehicle / Map / Run info |
| **Results dashboard** | open `results/dashboard.html` (works offline) | All experiment results, interactive |
| **Report** | open `results/report.html` | All figures and tables |
| **Videos** | `--video x.mp4` | Camera + HUD + map panel |

**The CNN's visual output** (`sim/cnn_viz.py`): YOLO's results are easy to see (boxes); the CNN's are just numbers.
So we draw them **on the road** in the camera image, using the camera's own geometry:
- **blue ribbon:** the path the CNN wants to drive (curvature ω̂ / v̂_nom);
- **aqua dots:** the road curve it predicts (κ̂);
- **dashed line:** the top of the strip it looks at.

Press **G** in driver mode to also draw the true lane centre (white dashes) for comparison.

---

# Part 4 – Experiments and results

## 24. How the experiments were run

**Code:** `experiments.py`.

**The configurations** ("C" numbers appear everywhere):

| Config | YOLO | Curvature limit | Steering | CNN | Purpose |
|---|---|---|---|---|---|
| C1 | ✗ | ✗ | raw | window κ | baseline: CNN only |
| C2 | ✗ | ✓ | raw | window κ | does the curvature limit help? |
| C3 | ✓ | ✓ | raw | window κ | full system, raw steering |
| **C4** | ✓ | ✓ | **scaled** | window κ | **the default system** |
| C4-GT | perfect labels | ✓ | scaled | window κ | what if detection were perfect? |
| C5 | ✓ | ✓ | curv | window κ | full system, curv steering |
| C6 | ✓ | ✓ + σ | curv | window κ | does uncertainty help? |
| C7a | ✓ | ✓ | curv | point κ, λc 0.5 | the original paper's CNN recipe |
| C7b | ✓ | ✓ | curv | point κ, λc 0 | without the consistency term |

**Base runs:** every config × 5 held-out tracks (2000–2004) × 3 seeds = 135 runs. A **seed** here changes the
traffic-light timing and nudges the start position (±5 cm, ±5°), so the same track is driven 3 slightly different
ways.

**Extra conditions** on C4 and C5 (150 runs):
- battery sag (6.4 → 5.0 V);
- lighting shift (darker, less contrast, blur, noise);
- network latency of 100, 200 and 400 ms.

**Real roads:** C4 and C5 on both OSM roads × 3 seeds (12 runs). **Total: 297 runs.**

Each run is one lap, capped at 180 s, and saves:
- a summary (`results/runs/<name>.json`);
- the full step-by-step log (`results/runs/<name>.csv.gz`, every value at 20 Hz).

All summaries are collected in `results/metrics.csv`. The runner is **resumable**: it skips runs that already have
a summary. It ran 4 in parallel on the laptop GPU and took ~75 min.

**The 32-track safety check** (`scripts/demo_safety.py`): the default system on random tracks 1–30 plus both real
roads, one lap each → `results/demo_safety/`.

## 25. What every metric means

All are measured against the **simulator's truth**:

| Metric | Meaning |
|---|---|
| **lateral error, e_ct** (cm) | distance from the left-lane centre; + = left of centre |
| mean / max \|e\| | average / worst over the lap |
| **lane departure** | the robot's centre goes beyond the lane edge (half the lane width, 17.5–22.5 cm): into the oncoming lane or off the road |
| **lost** | more than 25 cm beyond the lane edge; the run ends |
| **completed / laps done %** | finished the lap within 180 s |
| **slowdown-on-curve error** | lateral error only while a sign holds the robot below the CNN's normal speed on a bend (\|κ\| > 0.5); the key test for the steering modes |
| **sign compliance %** | % of time at or below the posted limit + 5%. Caveat: standing still counts as compliant, so long stops inflate it |
| **over-limit s/lap** | seconds per lap above the limit + 5%; the fairer number |
| **red crossings** | times the robot crossed a stop line |
| **ran red** | crossed while red without deciding it was a dilemma (missed lights included) |
| **overrun** | braked for the red but came to rest up to 0.6 m past the line |
| **dilemma crossing** | saw the red too late to stop and correctly went through |
| **missed red** | crossed on red and the latch never even registered the red |
| **red stops** | properly stopped at a red light |
| **lateral acceleration** v·ω | sideways "g-force" on bends; the target limit is 0.8 m/s² |
| **loop Hz / watchdog steps** | how fast the loop ran / how many steps had the motors cut by the watchdog |

## 26. Results, and what they mean

All numbers are from `results/metrics.csv` (also in `results/dashboard.html` and the paper).

**The default system (C4) on held-out tracks (15 runs):**
- Slowdown-on-curve error: **1.42 cm mean, 2.55 cm worst**.
- Whole lap: 1.95 cm mean, 3.70 cm worst.
- **0 lane departures, 0 red lights run.**
- 0.44 s per lap over the limit.
- 13 of 15 laps completed. The 2 others are safe stalls (see Section 27).

**Detection is what makes it safe at lights:** without YOLO (C1/C2), **18 red lights were run** in 30 runs; with
YOLO, **0 in 105 runs**.

**Steering modes, in sign slowdowns on curves:**

| | raw | **scaled** | curv |
|---|---|---|---|
| mean / worst | 1.31 / 3.79 cm | 1.42 / **2.55** cm | 3.91 / 34.0 cm |
| lane departures | 0 | 0 | 8 runs of 15 |

Raw and scaled are close on these gentle two-lane tracks. Scaled has the better worst case. On an earlier version
with tighter bends, raw's worst case was 8.2 cm vs scaled's 3.0 cm. Curv is clearly unsuitable.

**CNN recipe:** the point-curvature variants (C7a/C7b) complete only 3–9 of 15 laps. Window curvature is the way.

**The curvature speed limit almost never mattered** (active 0.13% of the time), so C1 = C2 and C5 = C6. On these
tracks the CNN's normal speed (≤ 0.9 m/s) is already below the safe cornering speed. Not a bug: a finding.

**Perfect labels (C4-GT)** didn't reduce time over the limit (1.32 vs 0.44 s/lap). The remaining overshoot comes
from distance estimation and braking timing, not from YOLO.

**Robustness (C4):**

| Condition | Laps done | Departures | Reds run |
|---|---|---|---|
| battery sag | 93% | 0 | 0 |
| lighting shift | 100% | 0 | 0 |
| latency 100 ms | 100% | 0 | 1 |
| latency 200 ms | 87% | 0 | 0 |
| latency 400 ms | 0% | 0 | 0 (watchdog keeps the motors off, by design) |

**Real roads:**
- **B 500: perfect.** 3/3 runs, 2.24 cm mean, 4.3 cm worst, 0 departures, 0 s over the limit.
- **Ghat: completes, but the CNN misjudges one sharp S-bend** and drifts 43 cm into the oncoming lane each time.

**Safety check (32 tracks):**
- **29/32** completed with no departure and no red light run.
- 18/32 also stayed ≥ 95% within the limit.
- The other 11 each missed one speed sign (YOLO) and drove a few seconds at normal speed until the next sign.

**Networks:**
- YOLO: sim 0.716 / real 0.961 mAP@0.5.
- CNN: κ error 0.050 /m on test tracks, 0.058 on real roads; ω error 0.255 rad/s.

## 27. Failures, bugs we found, and honest limits

**The three real failures** (all reproducible; commands in `DEMO.md`):
1. **Track 12:** drifts 44 cm out of its lane at ~40 s. The robot arrives at a right bend more crooked (33°) than
   anything in the training data (up to 30°), and the CNN steers wrongly.
2. **Track 16:** YOLO misses a red light at ~39 s and drives through.
3. **Ghat road:** at ~42 s, in a sharp S-bend, the CNN gets the curve direction wrong (its curvature changes 3–7×
   faster than any training track).

**Safe stalls:**
- **Track 2002:** the robot sometimes stops 5–18 cm past the line, too close to see the light (it's cut off by the
  top of the image), so it never sees the green and waits.
- **Track 2000:** one green-light image (an orange US-style housing) is read as red at 92% confidence, so the
  robot waits.

Both are safe failures, but failures.

**Lateral-acceleration peaks:** in 16 runs the robot briefly exceeded 0.8 m/s² on the tightest bends (max 0.85).
Cause: the window-averaged κ̂ (0.48) hides the bend's peak (true peak 1.09). Proposed fix: an extra CNN output for
the **peak** curvature ahead. Checked offline on the saved logs, it would have slowed the robot in 96% of those
moments. Not implemented (no time for another full run).

**Bugs found and fixed during the project** (a selection; full list in `CLAUDE.md`):
- **Far-green release:** stopped at a near red, if YOLO briefly missed that light, a *farther* green could release
  the robot → it ran a red (5 runs in the first pass). Fix: a green must be ≥ 70% the size of the red.
- **Debounce:** a sign rejected once could never latch again (the counter used `==` instead of `>=`).
- **Misreads at the image border:** half-visible "50" read as "10" → robot crawled for 18 s. Fix: don't read cut-off
  or tiny signs.
- **Stopping too early for red lights** (immediate mode) → range-based latch.
- **A metrics bug** crashed the analysis on red-light crossings, so 21 runs initially saved nothing. Fixed, and
  `run.py` now saves logs *before* analysing them. The missing runs were re-run (deterministic, so identical).
- **Calibration applied to one motor only** → fixed to both.

**Honest limits:**
- Everything closed-loop is **simulation**. The renderer, motor model and sign images approximate reality.
- Real roads keep their shape but not their physics; lane width is not to scale.
- The CNN's uncertainty doesn't flag unfamiliar roads.
- No wheel encoders: battery sag lowers speed beyond what the PWM compensation knows.
- Hardware-in-the-loop is tested only against an emulated motor.

## 28. The paper

The updated paper is `../paper/conference_sil.tex` (IEEE format, outside this repo folder), with figures
`fig_camera.png`, `fig_yaw.png`, `fig_speed.png`, `fig_osm.png`, made by `scripts/paper_figures.py`. It needs the
team's own `system_architecture.png`. The original draft (`../conference_101719.tex`) is untouched.

---

# Part 5 – Presenting it and answering questions

## 29. The presentation story

A storyline that works in 8–12 minutes. Each step names what to show.

1. **The problem (1 min).** "Our Pi robot could slow down for speed signs while a human drove. We wanted it to
   drive itself, obey speed limits, stop signs and traffic lights, and stay safe on bends, on cheap hardware with no
   wheel sensors." Show `system_architecture.png` or the diagram in Section 3.
2. **The idea: modular, not end-to-end (1 min).** Two networks, each with one job (YOLO for rules, a CNN for the
   road), and plain code that enforces the rules: `speed = min(CNN, sign, curve limit)`. "The rules are code, so we
   can guarantee them; the networks only perceive."
3. **Why a simulator (1 min).** "We couldn't run hundreds of controlled trials on the real robot, so we built a
   simulator that runs our real control code, PWM formula and GPIO pins against a simulated camera, road and
   motors, including battery sag and motor deadzones." Show a camera frame (`../paper/fig_camera.png`) and the
   real-road slide.
4. **Live demo (3–4 min).** Follow `DEMO.md`: an autonomous lap on track 4 with the web dashboard (red light,
   stop sign, speed sign), then driver mode, where they floor it and the robot refuses to break the rules.
5. **Results (2 min).** Use `results/dashboard.html`. Three headline findings:
   - **Scaled steering** keeps the worst error at 2.55 cm when a sign slows the robot on a bend; curv steering
     leaves the lane in 8 of 15 runs.
   - **0 red lights run with YOLO vs 18 without.**
   - **Training choices matter:** window curvature generalises to real roads (error 0.25 → 0.058); fine-tuning YOLO
     on sim + real data avoids forgetting real signs (0.514 → 0.961).
6. **Failures, shown honestly (1–2 min).** One error demo, e.g. track 16 (missed red light) or the ghat S-bend.
   "Every remaining failure is perception, never the rule logic."
7. **Next steps (30 s).** Run it on the real robot (the hardware-in-the-loop mode is built), a peak-curvature
   output, more varied training bends, wheel encoders.

**Phrases worth using:**
- "software-in-the-loop: the code that would run on the robot, driving a simulated world";
- "every label comes from exact geometry; every result is measured against ground truth";
- "held-out tracks and real roads the networks never saw";
- "the failures are reproducible: same command, same moment".

## 30. Evaluator questions, with answers

Grouped by topic. Each answer is short enough to say out loud, with the detail behind it.

### The approach

**Q: Why not just train one end-to-end network to drive?**
An end-to-end network mixes "follow the road" with "obey the rules". You can't prove it will always stop at a red
light, and it needs huge amounts of data for rare events like an unusual sign. We keep perception learned but
make the rules explicit code: the speed is *always* the minimum of the CNN's suggestion, the sign limit and the
safe cornering speed. If YOLO sees a red light, the robot stops; that's guaranteed by code, not learned.

**Q: Isn't testing in simulation a bit of a cheat?**
It's how autonomous-driving software is normally developed (software-in-the-loop) before hardware trials, and we
say clearly that it's simulation. What makes it more than a toy:
- the **control, PWM and GPIO code is the code that would run on the Pi**, with the same pins;
- the motor model includes the problems the controller doesn't know about (deadzone, battery sag, motor mismatch);
- sign images are cut from a **real photo dataset**;
- two roads are **real OpenStreetMap roads**;
- every result is graded against exact ground truth.

The honest limit: rendering and physics are approximations, so real-world performance still has to be measured.

**Q: How do you know your simulator is realistic?**
We don't claim it fully is. We matched the measurable things: camera position and field of view, frame rate, the
real sign sizes, the robot's dimensions, the 4×AA battery voltages, the L298N's ~2 V drop, and the Pi's exact PWM
formula and pins. We cannot match texture realism, lighting or floor friction. That's why the next step is the
hardware-in-the-loop mode: it sends the simulated wheel command to the real motor and compares measured speed with
simulated speed, so we can calibrate the model.

**Q: Why yaw rate instead of a steering angle?**
The robot is differential drive: it turns by running the wheels at different speeds, so there is no steering
angle. Yaw rate ω converts directly to wheel speeds: `v_left = v − (L/2)ω`, `v_right = v + (L/2)ω`.

### The data

**Q: Where do the training labels come from? Did you label anything by hand?**
No hand labels. An "expert" driver that knows the exact road geometry (pure pursuit, 0.40 m look-ahead) produces
the correct turn rate and speed for every frame, and the curvature comes straight from the road's equation. YOLO
boxes come from an object-ID buffer while rendering, so they're pixel-exact.

**Q: If the expert drives perfectly, how does the CNN learn to recover from mistakes?**
We deliberately put the robot in the wrong place: segments start up to 15 cm off-centre and 20° crooked, and 40% of
segments add random wobble to the robot's motion. The label is always the expert's correct response *from where the
robot actually is*, so the network learns "if the road looks like this, steer back like that". (Track 12's failure
happened exactly where the robot was 33° crooked, beyond the 30° the training data covers.)

**Q: How do you avoid data leakage / testing on training data?**
Three separations:
- **Tracks:** training (1000–1029), validation (1030–1033), test (1034–1039) and experiment tracks (2000–2004) are
  different numbers, so different roads.
- **Sign images:** crops from the dataset's training images are used only for training; crops from its
  validation/test images only for testing and experiments. YOLO was trained on the dataset's training images, so
  showing it those in tests would inflate its score.
- **Real roads:** both OSM roads are used only for testing.

**Q: How much data?**
22,500 training road images (30 tracks), 3,000 validation, 4,500 test, and 1,500 from the real roads. For YOLO:
1,265 / 156 / 456 simulated frames, plus the real dataset's training images.

### YOLO

**Q: Your paper says YOLO gets 95.9%, but in simulation it got 0.716. Which is it?**
Both, measured on different things. 95.9% mAP@0.5 is on the original dataset's validation photos, the kind of
image it was trained on. On our simulated images the *original* model only got 0.531: a different look (domain
shift). After fine-tuning on mixed sim + real images it gets 0.716 on simulated frames and 0.961 on the real test
photos. Simulated test frames include many small, distant signs, which is why that number is lower.

**Q: Why not just fine-tune on simulated images?**
We tried. Sim accuracy rose to 0.672, but real-photo accuracy collapsed from 0.913 to 0.514: catastrophic
forgetting. A model that's great in the simulator and bad in reality is useless for the robot. Mixing real images
into the fine-tune kept both.

**Q: How far away can it see a sign?**
Recall is 83–90% within 3 m, 65% at 3–4 m and 51% at 4–6 m. A 0.25 m sign is ~57 px tall at 2 m and ~23 px at
5 m. We deliberately ignore speed signs under 32 px and lights under 30 px, because far detections are unreliable
and caused misreads.

**Q: What stops a single wrong detection from slamming the brakes?**
Three filters:
- a confidence of at least 0.5;
- the same class seen 3 frames in a row (debounce);
- size rules: tiny boxes and boxes cut off by the image edge aren't read. A half-visible "50" was once read as "10".

### The CNN

**Q: What does the CNN actually output?**
Three things from the 200×66 road strip: turn rate ω̂ (rad/s), nominal speed v̂ (m/s), and road curvature κ̂
(1/m) with an uncertainty σ. It's PilotNet-shaped (5 convolution layers and 2 dense layers), 252k parameters,
about 2 ms per frame.

**Q: Why predict curvature at all if you already predict the turn rate?**
They mean different things:
- ω̂ is "how I should steer now", which includes corrections back to the lane centre;
- κ̂ is "how curved the road ahead is", which the supervisor uses for the safe cornering speed
  `v = sqrt(0.8 / |κ̂|)`.

Mixing them up is exactly why the consistency term failed (next question).

**Q: The original plan had a consistency term (ω = v·κ). Why did you drop it?**
Because the data contradicts it. Physics says ω = v·κ only for following the road exactly. The expert's ω also
contains corrections, so forcing the equation made steering worse (ω error 0.297 vs 0.255 rad/s). We kept that
model as a reported finding (C7a).

**Q: What is "window curvature" and why did you change to it?**
The original label was the curvature at one point 0.3 m ahead. On the real roads, scaled down, bends begin and end
abruptly, so that point value jumps around and can't be predicted from one image: the error on real roads was 0.25,
worse than always guessing the median. Averaging over the visible stretch (0.3–1.3 m) gives a smooth, learnable
target, and the error dropped to 0.058 on real roads and 0.050 on test tracks.

**Q: Is the uncertainty useful?**
Partly. On test tracks it's reasonably calibrated (64% of errors within 1σ, where 68% would be perfect). On the
real roads it's overconfident (47%), so it doesn't warn us when the road is unfamiliar. Feeding σ into the speed
limit (C6) changed nothing. This is a known weakness of single-network uncertainty, and we report it.

### Control

**Q: How does the supervisor pick the speed?**
The minimum of four numbers: the CNN's normal speed, the sign limit (0 for red or stop), the safe cornering speed
`sqrt(0.8 / (|κ̂| + 0.05))`, and the 1 m/s maximum. Then it's smoothed: acceleration ≤ 0.5 m/s², braking
≤ 1.5 m/s², and jerk ≤ 1 m/s³, so stops are smooth rather than abrupt.

**Q: Explain raw vs scaled steering.**
The CNN learned turn rates from an expert driving at its normal speed, say 0.8 m/s. If a sign makes the robot crawl
at 0.2 m/s on the same bend, it needs a quarter of the turn rate to follow the *same path*. Raw mode uses the
learned number unchanged, so it over-steers when slowed. Scaled mode multiplies by `actual speed / CNN's speed`,
which keeps the path. Result: worst error 2.55 cm for scaled vs 3.79 for raw; on an earlier set of tighter tracks,
3.0 vs 8.2.

**Q: Why did "curv" steering do so badly?**
It steers by the curvature of the road 0.3–1.3 m *ahead* (centred around 0.8 m). Steering by where the road will
be, instead of where the robot is, makes it turn in too early and then overshoot. It left the lane in 8 of 15 runs.

**Q: Your curvature speed limit was active only 0.13% of the time. Is it useless?**
On these tracks, yes: the CNN's normal speed (at most 0.9 m/s) is already below the safe cornering speed. It still
matters as a safety net, for example in driver mode when a human floors it, or with sharper bends. It also has a
known weakness: averaged curvature hides a bend's peak, which caused brief 0.85 m/s² peaks (limit 0.8). Our
proposed fix is a "peak curvature ahead" output, which an offline check says would have caught 96% of those moments.

### Signs and lights

**Q: How does the robot know how far away a sign is, with one camera?**
From its size. The printed sign is 0.25 m tall, so `distance = focal length × 0.25 m / box height in pixels`
(focal length 457 px). Between detections the distance is updated by how far the robot drove. Boxes cut off by
the image edge aren't used, because they look smaller than they are and would read as farther away.

**Q: Why not just stop when you see the red light?**
We tried that first ("immediate" mode). The robot stopped about 4 m before the light, and from there the green was
too small to detect, so it waited forever. Now it stops at the stop line, and speed limits apply when the robot
reaches the sign, as a human driver would.

**Q: What happens if the light turns red when the robot is right at the line?**
The dilemma-zone rule: if stopping distance (`v²/(2×1.5) + 0.1 s × v`) is more than the distance to the line plus
0.5 m, it goes through, as drivers are taught at amber. Otherwise it brakes. There were no dilemma crossings in the
base runs.

**Q: How do stop signs work?**
Stop at the line, wait 2 s, resume the previous limit, then ignore that same sign until it has left the camera
view. Otherwise the robot would see it again and stop forever.

**Q: Did you find bugs?**
Yes, and we report them:
- **Far-green release:** a farther green light could release the robot from a nearer red (it ran 5 reds in a
  first pass). Fix: the green must be at least 70% as tall as the red.
- **Debounce:** a sign that was rejected once could never latch again.
- **Border misreads:** half-visible signs were misread.
- **A metrics crash** on red-light crossings.

All were fixed before the final runs. The far-green and border-misread fixes have their own regression tests, and
`tests/test_regulatory.py` has 19 tests covering the latch's edge cases (debounce, stop-sign wait, stop line,
dilemma, nearest light, cut-off boxes, queued signs and more).

### Hardware and real-world

**Q: Has any of this run on the real robot?**
Partly. On the benchtop, the Pi + laptop pipeline was verified: streaming, sign parsing, and PWM capping at the
sign's limit. The full autonomous loop has only run in simulation. The hardware-in-the-loop mode, which sends the
wheel command to the real L298N and motor and measures speed with an LM393 sensor, is built and tested against an
emulated motor, but not yet on the Pi. That's the immediate next step.

**Q: Why does the PWM formula have that u_min term?**
Motors don't turn below a minimum power (the deadzone, about 18–21% duty here). The Pi's original `duty = speed/120`
gives 0.083 at a 10 limit, so the robot would just sit there. Our formula
`u_min + (1 − u_min) × speed/v_max` starts every non-zero command just above the deadzone (0.25 for SL10).

**Q: With no wheel encoders, how do you know the robot's speed?**
On the real robot we don't. It's open-loop: commanded duty is not measured speed. In the simulator we know the true
speed, so all speed results use that truth, never the commands. The battery-sag experiment shows the consequence:
as the voltage drops, the same duty gives less speed and the deadzone grows, which caused one stall in a 10 km/h
zone. Encoders are on the future-work list.

**Q: What about Wi-Fi delay between the Pi and the laptop?**
The simulator adds configurable delay. Up to 200 ms the robot still drives without lane departures (it reacts a bit
later: one red light was missed at 100 ms). A watchdog cuts the motors if commands are older than 300 ms, so at
400 ms it safely refuses to move.

**Q: How real are the "real roads"?**
The *shapes* are real (OpenStreetMap), and so are the speed limits and signal positions. But they're scaled down
166× and 106× to fit a 10 m arena, so the physics doesn't scale (sideways forces don't match a real car's), and lane
width isn't to scale. They test whether the CNN copes with real-world curve shapes it never saw. On the B 500 it
does (2.2 cm average error); on the ghat road's S-bend it doesn't.

### Results and rigour

**Q: How many runs, and is that statistically meaningful?**
297 runs: 9 configurations × 5 held-out tracks × 3 seeds, plus battery, lighting and latency conditions and the real
roads. Each configuration has 15 base runs. That's enough to see large differences (like curv's 8 departures vs 0)
but not to claim small ones (raw 1.31 vs scaled 1.42 cm mean is within noise). We say that in the paper and don't
over-claim.

**Q: What are the failures?**
Three real ones, all reproducible:
- **Track 12:** the CNN mis-steers when the robot is more crooked than in training (44 cm drift).
- **Track 16:** YOLO misses a red light.
- **Ghat road:** the CNN reads an S-bend's direction wrong (43 cm drift).

Plus two safe stalls: stopping slightly past the line where the light is out of view, and one green-light image
misread as red. **All are perception; none are the rule logic.** With perfect sign labels (C4-GT), every lap was
completed with no red lights run.

**Q: Why did the default system complete only 13 of 15 base laps when raw completed 15?**
The two unfinished runs are the same situation on track 2002: the robot braked slightly past the stop line, where
the light is above the camera's view, so it waited for a green it couldn't see. That's a perception/geometry issue
at that one light, not steering, and it's a safe failure. Whether it happens depends on exactly where the robot
comes to rest relative to that light, which varies slightly between runs and steering modes; raw steering happened
to finish all three of its runs there.

**Q: If you had more time, what would you change?**
- A peak-curvature output for the speed limit.
- Training data with sharper, faster-changing bends and bigger heading errors (fixes track 12 and the ghat).
- Real-robot trials with an overhead camera for ground truth.
- Fine-tuning the CNN on some real camera footage.
- Wheel encoders for closed-loop speed.


---

# Part 6 – Reference

## 31. Every important number, and where it lives

All tunable values are in `config.py`. Each is tagged **[PI]** (from the real Pi code), **[USER]** (a team
decision), **[BRIEF]** (from the spec), **[PAPER]** (from the draft paper) or **[SIM]** (a simulator choice).

| Quantity | Value | Where |
|---|---|---|
| Control rate | 20 Hz (physics 200 Hz) | `CONTROL_HZ`, `PHYSICS_SUBSTEPS` |
| Camera | 640×480, 70° HFOV, 0.20 m high, −5° pitch, 8 cm ahead of axle | `CAM_*` |
| CNN input | rows 240–480 → 200×66 | `ROI_Y0`, `ROI_W/H` |
| Robot | track 0.15 m, wheel r 0.033 m, v_max 1.0 m/s, ω_max 3 rad/s | `WHEEL_*`, `V_MAX`, `OMEGA_MAX` |
| Speed units | 120 units = 1.0 m/s (α = 1/120) | `X_MAX` |
| Curvature limit | a_y,max 0.8 m/s², ε 0.05 | `AY_MAX`, `EPS_KAPPA` |
| Smoothing | accel 0.5, brake 1.5, comfort brake 0.4 m/s², jerk 1.0 m/s³ | `A_ACC`, `A_DEC`, `A_REG`, `JERK_MAX` |
| Motors | deadzone 0.18 / 0.21, gains 1.00 / 0.96, lag 0.08 s, L298N drop 2 V | `U_MIN`, `MOTOR_GAIN`, `MOTOR_TAU`, `DRIVER_DROP_V` |
| Battery | 6.4 → 5.0 V over 240 s | `BATTERY_*` |
| YOLO threshold / debounce | 0.5 / 3 frames | `YOLO_CONF`, latch |
| Sign size | 0.25 m face on a 0.25 m post | `SIGN_FACE_H`, `SIGN_POST_H` |
| Lanes | 0.35–0.45 m each, left-hand traffic | `LANE_W_*`, `TRAFFIC_SIDE` |
| Track | arena 10 m, \|κ\| ≤ 1.6, parts ≥ 1.7 m apart | `ARENA`, `TRACK_KAPPA_MAX`, `TRACK_MIN_SEP` |
| Pins | ENA 12, IN1 17, IN2 27, ENB 13, IN3 22, IN4 23 | `config.py`, README |
| Watchdog | 300 ms | `control/messaging.py` |
| Latch details | lights ≥ 30 px, speed signs ≥ 32 px, green ≥ 70% of red, dilemma slack 0.5 m, stop wait 2 s | `control/regulatory.py` |

## 32. Glossary

- **κ (kappa), curvature:** 1 / bend radius, per metre. 0 = straight; + = bending left.
- **ω (omega), yaw rate / turn rate:** how fast the robot rotates, rad/s; + = left (counter-clockwise).
- **v:** forward speed, m/s.
- **Hat (^), e.g. ω̂:** "predicted by the network". **Star (\*), e.g. ω\*:** "the correct label from the expert".
- **e_ct (cross-track error) / lateral error:** sideways distance from the lane centre.
- **ROI (region of interest):** the road strip the CNN looks at.
- **PWM / duty cycle:** the motor power is switched on and off very fast; duty = fraction of time on (0–1).
- **H-bridge (L298N):** the chip that drives the motors in either direction.
- **Deadzone / stiction:** minimum power before the motor starts turning.
- **Differential drive:** steering by running the two wheels at different speeds.
- **Pure pursuit:** steer along the circle through a point a fixed distance ahead on the path.
- **YOLO:** a fast object detector. **mAP@0.5:** the standard detection score (0–1). A detection counts as correct
  if its box overlaps the true box by ≥ 50%, averaged over confidence levels and classes.
  **mAP@0.5:0.95:** the same, with stricter overlap requirements.
- **Recall:** the fraction of real signs that were found. **Precision:** the fraction of detections that were real.
- **Fine-tuning:** continuing to train an already-trained network on new data.
- **Catastrophic forgetting:** fine-tuning wipes out what the network knew before.
- **Domain shift / sim-to-real gap:** data at test time looks different from the training data.
- **Huber loss / NLL:** ways to measure prediction error during training (Section 14).
- **σ (sigma):** the network's own estimate of how unsure it is. **Calibrated** = its stated uncertainty matches its
  actual errors.
- **Epoch:** one pass through all the training data.
- **Seed:** a number that fixes all the randomness, so runs are repeatable.
- **SIL (software-in-the-loop):** real control software driving a simulated world. **HIL (hardware-in-the-loop):**
  part of it driving real hardware.
- **Latch:** a remembered state (the current limit) that persists until a new valid sign changes it.
- **Debounce:** require several consistent readings before acting.
- **Dilemma zone:** too close to a light that just turned red to stop safely.
- **Slew / jerk limit:** limits on how fast speed / acceleration may change.
- **Watchdog:** a timer that cuts the motors if commands stop arriving.
- **OSM, OpenStreetMap:** a free, editable world map. **ODbL:** its licence, which requires the credit
  "© OpenStreetMap contributors".
- **Rerun:** a viewer for recorded robot data (`.rrd` files).

## 33. FAQ

**Is any data made up?**
No. Labels come from exact simulated geometry, sign images from a real photo dataset, real roads from
OpenStreetMap, and every result is measured against the simulator's truth. What *is* modelled, and therefore an
approximation of reality: the rendering, the motor/battery behaviour and the physics.

**Why doesn't the CNN see the sky or the signs?**
Its job is the road. Signs are YOLO's job. Keeping them separate is the paper's main idea (modularity).

**Why is speed shown in "km/h-eq"?**
Signs say km/h, but the robot is tiny. We use the Pi's mapping: 120 units = 1.0 m/s. "60 km/h-eq" means 0.5 m/s.
The HUD shows both, plus the Pi's duty (`speed/120`) next to the compensated duty actually applied.

**Will it work on the real robot?**
The control, PWM and pin code are the same code. The networks would need real-world fine-tuning (the CNN has only
seen simulated roads), and the chassis needs the second motor wired as in the README. The HIL mode is the first step.

**Why did C1 and C2 give identical results?**
The curvature limit never kicked in on these tracks (Section 26). That's a finding, not a bug.

**Why are some "compliance" numbers misleading?**
Standing still counts as "within the limit", so runs with long stops look better. Use "seconds over the limit".

**What does `CLAUDE.md` contain?**
The full project diary: every decision, why it was made, every result and bug, in order. Read it if you want the
history behind any choice.

## 34. Troubleshooting

| Problem | Fix |
|---|---|
| `55 passed` doesn't appear | Check Python is 3.12 and you're inside the venv (`source .venv/bin/activate`) |
| `CUDA` errors with no NVIDIA GPU | Install the CPU build of torch (appendix A1). Running works on CPU, training doesn't |
| Live window doesn't open on Linux/Wayland | `QT_QPA_PLATFORM=xcb python run.py ...` (already the default in the scripts) |
| Rerun window doesn't open | Use `--record x.rrd`, then `rerun x.rrd`; or use `--web` instead |
| Keys do nothing in driver mode | Click the camera window first, or click the web page (not the address bar) |
| No throttle in `run.py` | Correct: `run.py` is autonomous. Use `scripts/drive.py` to drive |
| Web page empty after the run ended | Refresh while a run is going; after a run the page stays up until Ctrl+C in the terminal |
| `generate.py` / YOLO scripts can't find the dataset | Put the Roboflow export next to the repo folder with the exact name in appendix A3 |
| Results differ slightly from ours after re-running | Expected at the margins (GPU non-determinism); the conclusions shouldn't change |
| `osm:...` road not found | `data/osm/` must be present (it's in the repo); run `python data/osm_roads.py` |

---

# Appendix – Running and rebuilding it (optional)

## A1. Getting access and installing

**Access.** The GitHub repo `suhaybfr/sim-autonomy` is private. The owner adds you under GitHub → the repo →
Settings → Collaborators → Add people. Then:

```bash
git clone https://github.com/suhaybfr/sim-autonomy.git
cd sim-autonomy
```

**What your computer needs.**
- Linux, Mac or Windows (tested on Ubuntu). Python **3.12** (3.14 is too new for some libraries).
- An **NVIDIA GPU is strongly recommended** but not required:
  - **Running** demos and experiments works on CPU (the CNN falls back to CPU automatically), just slower. YOLO
    takes ~7 ms per frame on a laptop RTX 4060 and maybe 50–150 ms on a CPU, so live runs will stutter on CPU.
  - **Training** (`train.py`, YOLO fine-tuning) needs an NVIDIA GPU as written.

**Install** (using `uv`, a fast Python installer; `pip install uv` if you don't have it):

```bash
uv venv --python 3.12 .venv
# with an NVIDIA GPU (CUDA 12.8 build of PyTorch):
VIRTUAL_ENV=.venv uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
# without a GPU instead:   VIRTUAL_ENV=.venv uv pip install torch torchvision
VIRTUAL_ENV=.venv uv pip install numpy opencv-python ultralytics rerun-sdk gpiozero pandas matplotlib pytest scipy pyyaml imageio-ffmpeg flask networkx
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pytest -q tests          # should print "55 passed"
```

`requirements.lock.txt` lists the exact versions we used, if something behaves differently.

## A2. Five levels of "running it"

Pick the level you need. Each level needs everything above it.

### Level 0 – Just look (no install at all)
Open these files in a browser or video player:
- `results/dashboard.html`: interactive results (charts, safety grid, per-track details).
- `results/report.html`: the full report with all figures.
- `results/demo_t4.mp4`, `results/demo_b500.mp4`, `results/demo_t7.mp4`: recorded autonomous runs.
- `results/slides/osm_b500_black_forest.png`: the real-road slide.

### Level 1 – Run demos with the included trained networks (install, no training)
```bash
python run.py --track_seed 4 --web                         # autonomous; open http://127.0.0.1:8050
python scripts/drive.py --seed 4 --web                     # you throttle with W/S, the CNN steers
python run.py --road osm:b500_black_forest --web           # a real German road
rerun results/demo_t4.rrd                                  # replay a recorded run in the Rerun viewer
```
`DEMO.md` is the full demo script.

### Level 2 – Recompute the analysis from the saved logs (seconds, no GPU)
The 297 experiment runs saved their full step-by-step logs (`results/runs/*.csv.gz`). From them:
```bash
python report.py                         # -> results/report.html + results/figures/
python scripts/results_dashboard.py      # -> results/dashboard.html
```
This is how you check any number in the paper without re-simulating anything.

### Level 3 – Re-run the experiments (about 75 min on a laptop GPU)
```bash
rm -rf results/runs results/metrics.csv  # or keep them: the runner skips runs that already have results
python experiments.py --workers 4
python report.py && python scripts/results_dashboard.py
python scripts/demo_safety.py --workers 4   # the 32-track safety check, ~10 min
```
The results should match ours. They may differ very slightly, because GPU arithmetic isn't 100% bit-identical
across machines and a tiny difference can flip one borderline detection.

### Level 4 – Rebuild everything from scratch (data → training → experiments)
See A3. In short: download the Roboflow dataset next to the repo folder, then run
`scripts/rebuild_all.sh`. It took about 1 h 45 min on our laptop (RTX 4060): data ~5 min, YOLO fine-tune ~15 min,
CNN training ~2.5 min, comparison runs ~7 min, experiments ~75 min.

---

## A3. Rebuilding everything from scratch

This is "Level 4". You need an NVIDIA GPU, ~10 GB of free disk space and about 2 hours.

**Step 1 – Download the real dataset** (only needed for YOLO re-training / re-scoring and re-cutting sign images):
- Roboflow Universe, "Self-Driving Cars" v4:
  https://universe.roboflow.com/selfdriving-car-qtywx/self-driving-cars-lfjou/dataset/4
  (free account; export format **YOLOv11**, 640×640).
- Unzip it **next to** the repo folder with exactly this name:
  `../Self-Driving Cars.v4-version-4-prescan-640x640.yolov11/` (containing `train/`, `valid/`, `test/`,
  `data.yaml`).

**Step 2 – (Optional) re-cut the sign images.** They're already in `assets/signs/`:
`python -m sim.signs --dataset "../Self-Driving Cars.v4-version-4-prescan-640x640.yolov11"`

**Step 3 – Run the whole pipeline:** `bash scripts/rebuild_all.sh`. It does, in order (times on our RTX 4060
laptop):

| Stage | Command | Time | Output |
|---|---|---|---|
| OSM roads | `data/osm_roads.py` | 7 s | real roads (uses cached downloads) |
| Training data | `data/generate.py --workers 8` | ~4 min | `data/cnn/`, `data/yolo/` |
| Real-road test data | `data/generate.py --osm_only` | 26 s | `data/cnn/osm/` |
| Data report | `scripts/phase3_data_report.py` | 1 s | `results/phase3/data_summary.csv` |
| YOLO sim+real fine-tune | `data/yolo_finetune_mixed.py` | ~15 min | `weights/yolo_signs_mix.pt`, scores |
| CNN training (3 models) | `train.py` | ~2.5 min | `weights/mtcnn*.pt`, `results/phase4/` |
| CNN figures | `scripts/phase4_report.py` | 2 s | `results/phase4/*.png` |
| Yaw comparison | `scripts/phase5_evidence.py` + `phase5_figures.py` | ~7 min | `results/phase5/` |
| Experiments | `experiments.py --workers 4` | ~75 min | `results/runs/`, `results/metrics.csv` |
| Report | `report.py` | ~10 s | `results/report.html` |

Then the extras:
```bash
python scripts/demo_safety.py --workers 4     # ~10 min -> results/demo_safety/
python scripts/results_dashboard.py           # -> results/dashboard.html
python scripts/paper_figures.py               # -> ../paper/fig_*.png
```

**Warning:** rebuilding **overwrites the weights** in `weights/` with newly trained ones. Retrained networks will be
very close but not bit-identical (GPU training has tiny non-determinism), so all downstream numbers can shift a
little. If you only want to check our numbers, use Levels 2–3, which use our exact weights.

**Re-downloading OSM** (only if `data/osm/raw/` were missing): `python data/osm_fetch.py`. It uses a public
Overpass mirror and needs the internet.
