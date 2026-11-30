# Project brief (verbatim, as given by the user on 2026-11-30)

You are building a software-in-the-loop (SIL) simulation and research dashboard for our vision-based differential-drive autonomous robot. Work in phases. At the end of EVERY phase: run it, show me the evidence (numbers, a plot, or a video path), and wait for my OK before continuing. Prefer simple, working code over clever code. If something in this brief conflicts with what you find in our existing code, tell me before deciding.

Machine: Ubuntu, RTX 4060 8 GB laptop. Use a venv with Python 3.12. Libraries: numpy, opencv-python, torch + torchvision (CUDA build), ultralytics, rerun-sdk, gpiozero (mock pins only), pandas, matplotlib, pytest.

Hard rule: never fake anything. Every value shown in the dashboard or results must come from the real simulator, real model inference, or real controller code. No scripted stand-ins presented as model outputs.

## Phase 0: Inspect our existing work (read-only)

The current directory contains two folders of ours (names are approximate):

- a folder like traffic-speed-sign-detection: our Raspberry Pi code (camera streaming via Flask, sign parsing, gpiozero PWM control of an L298N, rotary encoder / keyboard throttle, HTTP /set_speed)
- another folder containing a trained YOLO model (a .pt file), probably with its dataset, data.yaml, and training results

Do NOT modify either folder. Do this:

- List both trees (skip big binary dirs) and read the key files.
- Load the YOLO model and print model.names, its input size, its parameter count, and any training metrics you can find (results.csv, args.yaml). We believe the classes are speed limits 10–100 plus Red Light and Green Light, with no Stop class. Confirm the exact class names.
- Find the YOLO dataset (images + labels) if it is present, and count instances per class.
- From the Pi code, extract: the sign-label parsing logic, the speed → PWM mapping, pin numbers, the PWM frequency, any constants (max speed, scaling), and how red/green lights are handled.
- Create a NEW sibling folder sim-autonomy/ for all new work. Copy (don't move) the YOLO weights to sim-autonomy/weights/yolo_signs.pt.
- Write sim-autonomy/CLAUDE.md containing: what you found (classes, metrics, Pi logic, constants), this phase plan, and a progress checklist you keep updated as phases complete. This file is how the next session resumes.

Report the findings to me and stop.

## Fixed parameters (sim-autonomy/config.py)

Use the Pi code's values where they exist (and say which ones you used); otherwise use these:

- Control rate 20 Hz (dt = 0.05 s)
- Wheel track L = 0.15 m, wheel radius r = 0.033 m
- v_max = 1.0 m/s, ω_max = 3.0 rad/s, a_y,max = 0.8 m/s²
- Slew limits a_acc = 0.5 m/s², a_dec = 1.5 m/s²
- α_scale = v_max / X_max, where X_max = the highest speed-limit class value
- ε_κ = 0.05; debounce N_c = 3 consecutive frames; YOLO confidence τ = 0.5
- Camera 640×480, mounted 0.12 m high, pitched −15°, horizontal FOV 70°

## Phase 1: Simulator core (sim/)

- track.py: random closed tracks built from periodic cubic splines, fitting within ~10×10 m. Lane width varies smoothly between 0.4 and 0.6 m. Provide arc-length lookup, signed curvature κ(s), nearest point, cross-track error and heading error. Divide each track into segments with a surface type (smooth / rough), each with a visibly different texture. Render a top-down texture at ~0.5 cm/px: floor colour, road surface, white edge lines, dashed yellow centre line.
- robot.py: differential-drive kinematics, integrating (x, y, θ) from the actual left/right wheel speeds.
- motor.py: L298N + DC gearmotor model mapping (PWM duty, direction) to actual wheel speed:
  - a deadzone below u_min (left 0.18, right 0.21)
  - a ~2 V driver drop
  - a battery that sags from 8.4 V to 7.0 V over a run (toggleable)
  - a 4% left/right gain mismatch
  - a first-order lag with τ = 0.08 s
  - Commanded speed ≠ actual speed, by design.
- world.py: place roadside speed-limit signs (sign ~0.15 m tall on a 0.2 m post), with lower limits before tight curves and higher ones before straights. Place one or two traffic lights that cycle red/green on a timer, each with a stop line.
- expert.py: a pure-pursuit driver on the centreline, producing these labels:
  - v_nom* = nominal speed from visible road condition only (surface type + lane width; e.g. smooth & wide → 0.9, rough or narrow → 0.5). NOT derived from curvature.
  - κ* = signed path curvature at a 0.3 m lookahead
  - ω* = v_nom* · κ_pp (the pure-pursuit curvature), i.e. the yaw rate at nominal speed
  - The expert's own driving speed = min(v_nom*, curvature bound, sign limit); it stops at a red light.

Evidence: a matplotlib top-down plot of the expert completing 3 laps on 3 random tracks, plus a plot of κ(s).

## Phase 2: Camera renderer (sim/camera.py, sim/signs.py)

- Ground: precompute each below-horizon pixel's ground-plane point with a pinhole model. Each frame, transform those points by the robot pose into texture coordinates and use cv2.remap. Above the horizon, draw a simple wall/sky gradient.
- Sign images (in order of preference):
  - (a) real crops cut from the YOLO dataset found in Phase 0, using its label boxes, saved to assets/signs/<class>/
  - (b) if no dataset is available, procedurally drawn signs: white disc, red ring, black number; traffic lights as a dark housing with one lit lamp
- Project each visible sign's 4 corners into the image and alpha-blend it in with cv2.warpPerspective. Traffic lights show the crop matching their current state. Return the projected boxes and class IDs as automatic ground-truth labels, using the model's exact class IDs and names.
- Optional photometric randomisation: brightness, contrast, blur, noise.
- Target ≥ 30 FPS.

Evidence: an mp4 of the expert driving, with ground-truth boxes drawn.

## Phase 3: Data generation + YOLO transfer check (data/)

- generate.py: drive the expert on ~40 random tracks, with perturbations:
  - random resets with lateral offset ±0.15 m and heading ±20°
  - a noisy-policy mode, where a noisy controller drives but the expert's labels are recorded
- Save ~30k samples: the road ROI (lower part of the frame resized to 200×66) with v_nom*, ω* and κ*. Also save ~3k full frames that contain signs or lights, with YOLO-format labels. Split by track into train/val/test; never mix the same track across splits.
- yolo_check.py: run weights/yolo_signs.pt unmodified on the test frames. Report precision, recall, mAP@0.5 and mAP@0.5:0.95 against the auto labels, plus a per-class table.
- If mAP@0.5 < 0.7: fine-tune a COPY for ~30 epochs on the sim training frames, save it as weights/yolo_signs_sim.pt, and report both models' numbers side by side. Keep the original weights untouched.

## Phase 4: Multi-task CNN (models/mtcnn.py, train.py)

- Input: a normalised 3×66×200 road ROI.
- Backbone: 5 strided conv layers — 24, 36 and 48 filters at 5×5, stride 2; then 64 and 64 at 3×3 — with BatchNorm and ELU. Then a shared FC stack: 100 → 50.
- Heads:
  - ω̂ = tanh · ω_max
  - v̂_nom = sigmoid · v_max
  - κ̂ (signed) = tanh · 4 m⁻¹
  - plus a log-variance output on the κ head (heteroscedastic Gaussian NLL), giving σ_κ
- Loss: λ_ω·Huber(ω) + λ_v·Huber(v) + λ_κ·NLL(κ) + λ_c·Huber(ω̂ − v̂_nom·κ̂), with targets normalised per head. Make λ_c configurable (0 = off).
- Augmentation: brightness/contrast jitter, small shifts, horizontal flip (negating ω and κ).
- Training: AMP on CUDA, ~20 epochs, batch 256, AdamW + cosine LR schedule. Log train/val curves.
- Report on the test tracks: RMSE(ω), RMSE(v_nom), MAE(κ), the calibration of σ_κ, and GPU inference latency (ms). Save weights/mtcnn.pt, plus a second model trained with λ_c = 0 for comparison.

Evidence: loss-curve plots and a predicted-vs-true scatter plot per head.

## Phase 5: Closed loop (run.py, control/)

Every 20 Hz step:

- Render the frame. Run YOLO and parse the result into v_sign, reusing the Pi code's parsing logic. Apply the N_c-frame debounce and latch the result. Red Light → 0; Green Light → restore the previously latched limit. With no detection, keep the latched value.
- Run the CNN on the ROI → v̂_nom, ω̂, κ̂, σ_κ.
- Supervisor:
  - v_curv = sqrt(a_y,max / (|κ̂| + ε_κ + k_σ·σ_κ)), with k_σ = 0 when uncertainty is off
  - v_cmd = min(v̂_nom, v_sign, v_curv, v_max)
  - slew-limit → v_ref
  - record which term is active
- Yaw mode (--yaw):
  - raw: ω = clip(ω̂)
  - scaled: ω = ω̂ · v_ref / max(v̂_nom, 0.05)
  - curv: ω = v_ref · κ̂ + a small heading correction
  - In every mode, force ω = 0 while v_sign = 0.
- Inverse kinematics → v_L, v_R, then proportional saturation scaling. Map to PWM duty with deadzone compensation, using the Pi code's mapping where it exists.
- Actuation goes through gpiozero with Device.pin_factory = MockFactory(pin_class=MockPWMPin), on the same pins as the Pi code: PWMOutputDevice on ENA/ENB, direction on IN1–IN4. Read the duties and directions back from the mock pins → motor model → robot.
- --latency_ms / --jitter_ms: delay perception→controller messages through a queue, emulating the Pi ↔ laptop Wi-Fi split. Add a watchdog that zeroes the PWM if commands are older than 300 ms.

CLI flags: --track_seed, --yaw {raw,scaled,curv}, --no_curv, --no_yolo, --uncert, --battery_sag, --lighting_shift, --latency_ms, --jitter_ms, --record out.rrd, --headless, --laps N.

Evidence: a full lap with the robot slowing for signs and stopping at a red light.

## Phase 6: Live research dashboard (dashboard.py, Rerun)

Log every step on a sim_time timeline, and send a Rerun blueprint laying out these tabs/panels:

- Perception: the camera frame with YOLO boxes, class names and confidences; the CNN ROI image; a text panel with the current regulatory state ("LIMIT 30 (latched)", "RED LIGHT — STOP").
- Multi-task CNN: time series of ω̂, v̂_nom, and κ̂ with a ±σ band against ground-truth κ; inference latency per model (YOLO, CNN); the consistency residual |ω̂ − v̂_nom·κ̂|.
- Supervisor: v̂_nom, v_sign, v_curv, v_cmd and v_ref on one plot; a TextLog announcing every change of active constraint ("CURVATURE", "SIGN 30", "RED LIGHT", "CNN NOMINAL").
- Vehicle telemetry: actual speed vs v_ref; actual ω vs ω_cmd; commanded vs actual wheel speeds (left/right); PWM duty per motor; direction pins; battery voltage; cross-track error.
- Map: a 2D top-down view of the track with the live robot pose arrow, the trajectory trail coloured by speed, and the sign/light positions and states.
- Run info: the config flags and the track seed.

Make sure --record writes an .rrd that replays with rerun file.rrd.

## Phase 7: Experiments + analytics (experiments.py, report.py)

Run 5 held-out tracks × 3 seeds, headless, for each configuration:

1. CNN only (no YOLO, no curvature bound), yaw = raw
2. + curvature bound
3. + YOLO (full supervisor), yaw = raw
4. Full, yaw = scaled
5. Full, yaw = curv
6. Full, yaw = curv + uncertainty
7. Config 5 using the λ_c = 0 CNN (tests the consistency loss)

Extra conditions on config 5: battery sag on/off, lighting shift on/off, and a latency sweep at 0/100/200/400 ms.

Per-run metrics:

- mean and max cross-track error; lane departures; lap completion
- max lateral acceleration, and the % of time above a_y,max
- sign compliance (% of time actual speed ≤ limit + 5%)
- red-light compliance (stopped before the line, yes/no; stopping distance)
- commanded-vs-actual speed RMSE
- loop rate

Save everything to results/metrics.csv.

report.py generates matplotlib figures into results/figures/ and one self-contained results/report.html showing all the figures and summary tables:

- per-configuration bar charts with error bars
- a speed-profile plot: target, v_ref and actual over one lap, with constraint regions shaded by which limit was active
- curvature over the lap
- predicted vs actual yaw rate
- the latency sweep plot
- the YOLO transfer table
- the CNN test metrics

Highlight specifically: cross-track error during sign-induced slowdowns on curves, for yaw = raw vs scaled vs curv.

## Repo hygiene

- README.md: setup steps, and a one-command demo: `python run.py --track_seed 7 --yaw curv --record demo.rrd`, then `rerun demo.rrd`.
- Seed everything.
- pytest unit tests for: inverse kinematics, saturation scaling, the slew limiter, sign parsing/latching, and the mock-GPIO round trip.
- Keep CLAUDE.md's checklist current.
