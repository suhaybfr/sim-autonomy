# sim-autonomy: SIL simulator + research dashboard

Software-in-the-loop simulation of a vision-based differential-drive robot: a procedural track and camera,
the user's YOLO sign detector, a multi-task CNN, a supervisor and controller, actuation through mock gpiozero → motor model → kinematics, and a Rerun dashboard.

- **Full brief (source of truth): `BRIEF.md`.** Read it before starting any phase. The user decisions below override it where they conflict.
- **Workflow rule:** at the end of EVERY phase, run it, show evidence (numbers, a plot or a video path), then STOP and wait for the user's OK.
- **Hard rule:** never fake anything. Every displayed value comes from the real simulator, real model inference or real controller code.
- **Do not modify** `../traffic-sign-speed-control/`, `../traffic-sign-detection-using-yolov11/` or the dataset folder. They are read-only.
- If the brief conflicts with the existing code, tell the user before deciding.
- The user's draft paper is `../IEEE_Conference_Template__1_.pdf`. The user says it is open to changes. Equation numbers in the code
  (Eq. 1, 4–9) refer to that draft.

## Environment

- venv: `sim-autonomy/.venv`, CPython 3.12.16, created with `uv venv --python 3.12` (the system Python is 3.14).
  Install with `VIRTUAL_ENV=.venv uv pip install ...`; run with `.venv/bin/python`. Pinned versions are in `requirements.lock.txt`.
- torch 2.11.0+cu128 (CUDA OK, RTX 4060 Laptop, 8 GB), ultralytics 8.4.222, rerun-sdk, gpiozero, opencv-python, scipy and others.
- Tests: `.venv/bin/python -m pytest -q tests` (52 passing as of Phase 5).

## User decisions (2026-11-30)

1. **X_max = 120**, so α_scale = 1/120 m/s per unit (SL30 = 0.25 m/s, SL10 = 0.083 m/s). This matches the Pi's `/120`.
2. **Stop signs are in.** On a Stop: stop, wait 2 s, resume the PREVIOUS latched limit. Then **ignore that same stop sign until it
   leaves the camera frame**, or the robot re-stops right after resuming. Implement this in the Phase 5 YOLO latch.
   (The draft paper's Eq. 1 maps Stop → 0 permanently; that should be updated to match.)
3. **Sign images: option (a)**, from the dataset at `../Self-Driving Cars.v4-version-4-prescan-640x640.yolov11/`.
   **Split rule:** `assets/signs/train/` holds crops from dataset TRAIN images and is used ONLY for CNN training frames and YOLO fine-tuning.
   `assets/signs/eval/` holds crops from VALID + TEST images and is used ONLY for the held-out YOLO evaluation frames (yolo_check.py) and the
   experiment/demo runs. The reason: YOLO trained on the train split, so eval frames with train crops would inflate the transfer mAP.
   The renderer takes the split via `SignBank(split)`, and tests/test_camera.py checks the sources.
4. **Right-motor pins: ENB=13, IN3=22, IN4=23.** These are recorded in config.py and in the README's wiring table.
5. **Battery = the real 4×AA pack: 6.4 V fresh → 5.0 V sagged.** After the ~2 V L298N drop, the motors get 4.4 → 3.0 V.
7. **Camera/sign geometry (replaces the brief's placeholders):** camera height 0.20 m, pitch −5°, sign face 0.25 m on a 0.25 m post
   (the size they'd print for a real indoor track). Signs therefore sit 0.18 m outside the road edge ([SIM] SIGN_LATERAL_GAP).
   **Fine-tune rule unchanged** (fine-tune a copy if mAP@0.5 < 0.7). **Phase 3 MUST report YOLO recall broken down by box height and by
   distance**; the user will use that result. Use the same buckets as scripts/phase2_evidence.py (SIZE_BINS / DIST_BINS).
6. **PWM maps:** the default is `comp` = paper Eq. 9 (deadzone compensation). Phase 5 also needs a `--pwm_map pi_linear` flag
   (the Pi's duty = v/v_max, no compensation), where SL10 and SL20 fail to move the robot. This is an extra result.

## Phase 0 findings

### Folders
- `../traffic-sign-speed-control/` (git, upstream rahul-girish/...): `raspberry-pi/{main.py,camera.py,config.py}`, `server/{server.py,config.py,model/*.pt}`.
  Its README says the model was taken from the bhaskrr repo, not trained by the team.
- `../traffic-sign-detection-using-yolov11/` (git, upstream bhaskrr/...): `model/traffic_sign_detector.pt`, sample images and video, `runs/detect/predict*`.
- The two `.pt` files are byte-identical (sha256 `b5615afb…f1012c`). Copied to `weights/yolo_signs.pt`.

### YOLO model (`weights/yolo_signs.pt`)
- YOLO11n fine-tuned from `yolo11n.pt`. Saved with ultralytics 8.3.18 on 2024-10-20; loads fine with 8.4.222.
- **15 classes** (exact `model.names`, also `config.CLASS_NAMES`; tests/test_config.py checks they match):
  `{0:'Green Light', 1:'Red Light', 2:'Speed Limit 10', 3:'Speed Limit 100', 4:'Speed Limit 110', 5:'Speed Limit 120', 6:'Speed Limit 20',
  7:'Speed Limit 30', 8:'Speed Limit 40', 9:'Speed Limit 50', 10:'Speed Limit 60', 11:'Speed Limit 70', 12:'Speed Limit 80', 13:'Speed Limit 90', 14:'Stop'}`.
  IDs are in alphabetical order, so always map by name.
- imgsz 640, 2,592,765 parameters. 50 epochs, batch 16, seed 0. Final val: P 0.951, R 0.905, mAP50 0.959, mAP50-95 0.836.
  The per-epoch history is in `reference/yolo_train_results.csv` and the args in `reference/yolo_train_args.yaml`.
- Lights are the weakest classes (mAP50-95 about 0.53). The smoke test on 6 sample images was all correct (4.5–8 ms on the GPU).

### Dataset: `../Self-Driving Cars.v4-version-4-prescan-640x640.yolov11/` (downloaded by the user, CC BY 4.0)
- Roboflow export v4, stretched to 640×640. The model was trained on v6 (416×416), but the image count, split sizes (3530/801/638),
  class order and per-class val instance counts (944 total) are identical, so these are the same images.
- Instances (train/valid/test): Green 542/122/110, Red 585/108/94, **SL10 19/0/3**, SL100 267/52/46, SL110 101/17/21,
  SL120 252/60/44, SL20 285/56/46, SL30 334/74/60, SL40 235/55/53, SL50 283/71/50, SL60 301/76/45, SL70 318/78/53,
  SL80 323/56/61, SL90 168/38/34, Stop 285/81/50. Total 6012. Lights are small (median box height about 30 px at 640).
- Crops were extracted by `python -m sim.signs --dataset ...` (see Phase 2 below). Dataset quirks: some boxes labelled SL80 actually show
  "90" (label noise), some crops carry stock-photo watermarks, and many GTSRB-style crops are very dark.

### Pi code logic
- Sign parsing (server.py): `class_name.startswith("Speed Limit")` → `int(re.search(r"\d+", name))`. It is sent only when the value
  changes. There is no conf threshold (ultralytics default 0.25) and no debounce. **Lights and Stop are ignored.**
- Speed → PWM: `effective = min(manual, yolo_limit)`, `motor_pwm.value = effective / 120`. Always forward (IN1 high, IN2 low).
- Constants: max 120, initial limit 120 (no limit), loop 0.05 s (20 Hz), camera 640×480 @ 20 FPS, keyboard step 5, encoder max_steps 24.
- Pins: ENA=12, IN1=17, IN2=27 (one motor only), encoder CLK=5, DT=6. PWM frequency is gpiozero's default of 100 Hz.
- Hardware: Pi 3B+, L298N, one DC motor, 4×AA, KY-040, Lenovo 300 webcam.

## Modelling choices made in Phase 1 (all in config.py, tagged [SIM])

- **Motor model** (sim/motor.py). Per wheel, `v_ss = gain·V_WHEEL_FULL·max(0, duty·V_m − u_min·V_m0)/((1−u_min)·V_m0)` with a lag τ = 0.08 s.
  Here V_m = V_batt − 2 V and V_m0 is the fresh-battery value. u_min acts as a stiction voltage, so as the battery sags both the top speed
  drops (to 0.61 m/s at 5.0 V) AND the effective duty deadzone grows. The controller's Eq. 9 doesn't know this.
  V_WHEEL_FULL = v_max = 1.0 m/s, so Eq. 9 exactly inverts a fresh, gain-1 motor. Gain L 1.00 / R 0.96.
- Battery sag: linear from 6.4 to 5.0 V over 240 s, then it holds. Off means a constant 6.4 V.
- v_th (Eq. 9 deadband) = 0.01 m/s.
- Tracks: 8–12 polar control points, radius 2–4.5 m, scaled to fit 9×9 m in a 10×10 m arena; max |κ| ≤ 2.5;
  centrelines ≥ 1 m apart where they are more than 3 m apart along s. Width is a 3-harmonic periodic function mapped to [0.4, 0.6].
  There are 4–8 alternating smooth/rough segments, each ≥ 2 m. The resulting tracks are fairly gentle (peak |κ| about 1.3–2.4).
- World: a low limit (10/20/30, or 30/40/50) 0.7–1.0 m before each tight curve (|κ| > 0.9), and a higher limit (60–120) after the curve exit.
  There are also higher limits at the start of straights, 1–2 traffic lights (red 5 s / green 10 s, random phase) and 1 stop sign. Objects are ≥ 1.2 m apart
  and placed on the right side, 0.12 m outside the road edge. Stop lines are 0.10 m before stop signs and lights.
- Expert: pure pursuit with a 0.40 m lookahead (this also defines κ_pp for ω*). v_nom* is taken 0.5 m ahead: smooth 0.9 / rough 0.5,
  and narrow (≤ 0.43 m) 0.5 ramping to wide (≥ 0.52 m) 0.9. The expert reads a sign 0.8 m before it. The curvature bound is a profile
  with a backward braking pass at 1.0 m/s². Stops aim 0.12 m before the line; red-light "can't stop" cases go through (dilemma zone).
- The expert runs about 2 cm right of the centreline (a steady bias): it's the 4% right-motor weakness against pure pursuit, which has no integral term.

## Phase 2 notes (camera + signs)

- `sim/signs.py`: extracts the crops and serves them through `SignBank(split)`. Speed and Stop crops are resized to a 96×96 square, which undoes Roboflow's
  stretch (all the speed signs are round, European style), with a circular or octagonal anti-aliased alpha mask. Light crops are 96 px tall with a rectangular mask.
  Filters: box height ≥ 32 px for signs, ≥ 24 px for lights (relaxed to 16 if a class keeps fewer than 5 crops: only SL10 eval, which has 3).
  Boxes touching the image edge are dropped. Sign crops need centre mean ≥ 50 and std ≥ 25 (this drops dark or washed-out GTSRB crops); light crops need a lit lamp (max ≥ 150).
  Train is capped at 250 per class. Saved counts are in `assets/signs/report.json` (eval: SL10 3, SL60 54, the rest 32–133).
  The bank renders ONLY vertical light housings (w/h ≤ 0.8): train 172 red / 133 green, eval 81 / 74.
- `sim/camera.py`: pinhole model, fx = fy = 457 px, horizon at row 200 (pitch −5°), camera 8 cm ahead of the axle ([SIM] CAM_X_OFFSET).
  The ground is a per-pixel ray/floor intersection precomputed once, then rendered each frame with cv2.remap from a 6-level texture pyramid chosen per row band
  (anti-aliasing). Floor beyond the 10 m arena and everything above the horizon gets the wall gradient. Signs are drawn far to near (painter's algorithm):
  a grey post, then the face crop via warpPerspective into its bounding-box region, alpha-blended. A back face is drawn as a grey plate (it occludes but is not labelled).
  The crop is chosen deterministically per (world seed, object id, class); a light has one fixed red crop and one fixed green crop.
- Labels: per-object id buffer → visible-pixel bbox. A label is emitted if the face is front-facing (cos ≥ 0.26), visible fraction ≥ 0.5
  (truncation + occlusion) and box height ≥ 10 px. Class IDs are the model's.
- Geometry (camera 0.20 m, −5°, VFOV ±27.7°, so 22.7° visible above horizontal): the top of a sign leaves the frame at 0.72 m.
  A 0.25 m face is 114 px tall at 1 m, 57 px at 2 m, 38 px at 3 m and 23 px at 5 m. The seed-7 eval run (3 laps, 4013 GT boxes):
  median height 49 px (p10 26, p90 119, max 168). PRELIMINARY YOLO (every 3rd labelled frame, conf 0.5, IoU 0.5): recall 0.57, precision 0.83.
  Recall by height: <24 px 0.00, 24–32 0.08, 32–48 0.29, 48–64 0.76, ≥64 0.95–1.00. By distance: <2 m 0.96–1.00, 2–3 m 0.61, 3–4 m 0.21, >4 m ~0.
  (With the old placeholder geometry: median about 30 px, recall 0.31, precision 0.72.) A red light is labelled in 100% of stopped-at-red frames (about 75 px).
- **Lights stand 1.5 m past their stop line** (`World.LIGHT_BEYOND_LINE`, far-side signal). Otherwise the light leaves the view when the robot
  stops at the line and green is never seen. Lights and the stop sign are placed first, and each light's stop-line→post window is reserved.
- Road markings in the texture are anti-aliased by sub-pixel coverage.
- `Photometric` (brightness/contrast/blur/noise, deterministic per (seed, frame)) costs 4.9 ms/frame; render alone is 6.5 ms (154 FPS).
- Live viewer: `scripts/live_view.py` (user asked for a live demo, 2026-11-30). It runs the same loop in a cv2/Qt window (QT_QPA_PLATFORM=xcb on
  Wayland), paced to the wall clock, with a top-down map panel and optional live YOLO. Keys: space, +/-, y, g, p, s, q. `--no_window --max_frames N` is for testing.
  This is a stop-gap; the Phase 6 Rerun dashboard is the full live view.
- Videos: cv2 writes mp4v, then `sim/video.py::to_h264` transcodes with imageio-ffmpeg's bundled libx264, so files play everywhere.

## Phase 3 notes (data + YOLO check)

- **Track seeds:** data tracks are 1000–1029 train, 1030–1033 val, 1034–1039 test (disjoint; checked in scripts/phase3_data_report.py).
  Reserved: **Phase 7 experiment tracks 2000–2004** and **demo seed 7**. Never use these for training.
- Sign crops: train/val tracks use `SignBank("train")`; test tracks use `SignBank("eval")` (the user's split rule).
- **Class-balanced sign values on data tracks:** `World.assign_speed_values` walks each split through shuffled copies of all 12 values,
  so every class is in every split. Experiment/demo tracks keep the semantic placement (low before curves).
- Crops are re-picked per driving segment (`Camera.repick_crops(seg)`) for crop diversity.
- `data/generate.py`: segments of 4–12 s; 60% start with a reset (lateral ±0.15 m, heading ±20°); 40% are NOISY (OU noise on ω: σ 0.8 rad/s,
  τ 0.5 s; on v: ±15%, τ 1 s); labels are always the expert's at the actual pose. 70% of segments get random photometrics.
  Off-road reset at |e_ct| > w/2 + 0.10 or |e_psi| > 45°. Frames are recorded at 10 Hz (1 Hz when standing still), only if |e_ct| ≤ w/2 + 0.05 and |e_psi| ≤ 30°.
  ROI = rows 240..480 → 200×66 (INTER_AREA), BGR uint8. ω* is stored clipped to ±3 in the npz (0.17% of train samples are clipped); raw values are in the CSV.
- Result: 30k ROIs (train 22,500 / val 3,000 / test 4,500), 3,025 YOLO frames (1,960 / 270 / 795) with 4,675 boxes. Every class is in every split;
  thinnest in test: SL90 8 boxes (2 objects), SL10 27 boxes (from the 3 eval crops). 2.6 min with 8 workers. data/ is about 1.4 GB.
- κ* is skewed positive (all tracks run counter-clockwise), so the Phase 4 horizontal flip (negate ω and κ) is important.
- `data/yolo_check.py`: ultralytics val (P/R at max-F1, mAP) + our own operating-point matcher (conf 0.5, IoU 0.5, class must match) with recall by
  height/distance, per class, confusions. Fine-tune if mAP50 < 0.7: a copy, 30 epochs, fliplr=0 (mirrored digits are unrealistic), seed 0 →
  weights/yolo_signs_sim.pt. Both models are also scored on a COPY of the real dataset's test split (data/real_test), as a forgetting check.
  The original weights' sha256 is asserted unchanged.

### Phase 3 YOLO results (results/phase3/, logs in results/phase3/results_phase3_yolo*.log)
| model | eval set | P | R | mAP50 | mAP50-95 | recall@0.5 | prec@0.5 |
|---|---|---|---|---|---|---|---|
| original | sim test (795 frames, 1135 boxes) | 0.661 | 0.460 | **0.566** | 0.475 | 0.448 | 0.696 |
| fine-tuned (sim, 30 ep, 5.5 min) | sim test | 0.885 | 0.724 | **0.851** | 0.817 | 0.783 | 0.819 |
| original | REAL dataset test (638 imgs) | 0.889 | 0.845 | **0.913** | 0.782 | | |
| fine-tuned (sim) | REAL dataset test | 0.740 | 0.439 | **0.514** | 0.400 | | |
- Original mAP50 0.566 < 0.7, so the fine-tune triggered (weights/yolo_signs_sim.pt; original sha256 verified unchanged).
- **Catastrophic forgetting:** the sim-only fine-tune drops REAL-test mAP50 from 0.913 to 0.514. Don't deploy it on the robot. The proposed fix
  (pending user OK): fine-tune on sim train + REAL train (rehearsal), validate on both.
- Recall@0.5 by box height (orig → ft): 16–24 px 0.00 → 0.42, 24–32 0.08 → 0.59, 32–48 0.28 → 0.82, 48–64 0.59 → 0.85, 64–96 0.78 → 0.93,
  96–128 0.79 → 0.95, ≥128 0.85 → 0.96. By distance: <1 m 0.84 → 0.96, 1–2 m about 0.78 → 0.93, 2–3 m 0.52 → 0.84, 3–4 m 0.24 → 0.79,
  4–6 m 0.06 → 0.58, ≥6 m 0.00 → 0.36.
- The original's worst classes: SL10 AP50 0.01 (barely in its training data; read as SL110/SL100), SL100 0.36, SL20 0.38, SL70 0.39.
  The original's top confusions: SL10→SL110, SL20→SL110, SL10→SL100. The fine-tuned model's: SL50↔SL30, SL60→SL40.
- GPU latency about 2.7 ms/frame (ultralytics preprocess + inference + postprocess).
- The Phase-2 preliminary numbers (seed 7, semantic sign values) were higher for the original on large boxes; the test set here is class-balanced
  (includes SL10/SL20/SL100, which the original confuses).

## User decisions after Phase 3 (2026-11-30)
- Order: **(a) driver mode → (b) OSM real roads → (c) YOLO re-fine-tune on sim + REAL train mixed → (d) Phase 4.**
- (d) Phase 4: train the CNN ONLY on random tracks; OSM roads are a held-out TEST set only. Report CNN metrics separately for random test tracks
  vs real OSM roads.
- (b) OSM: the user's road + 2 of my choice (one with mapped maxspeed tags, one winding/ghat road). Mark defaulted limits clearly; add the attribution
  "© OpenStreetMap contributors" (ODbL). **The user's road came through as the literal placeholder "[ROAD NAME, TOWN]": ask for the real name.**
  Proposed scaling: length 1:350, speed 1:33 (from the Pi's /120), which keeps v²κ consistent with a_y,max.
- Extensions (edge lane detector, potholes, road variety): **skipped** by the user.

## (a) Driver mode (done 2026-11-30): `scripts/drive.py`, `control/regulatory.py`, `scripts/driver_report.py`
- The user sets throttle with W/S/Space (±5 units, 0–120, as on the Pi); the robot steers itself. v_cmd = min(v_user, v_sign, v_curv, v_max) → slew
  (paper Eq. 5 with v_user in place of v_nom, as the paper's Sec. III-D allows). ω forced to 0 while v_sign = 0.
- **STAND-INS until Phase 4/5 (labelled on screen):** steering = the expert's pure pursuit; curvature bound = true κ 0.3 m ahead.
- `SignLatch` = Pi parsing (startswith "Speed Limit" + regex) + τ 0.5 + N_c = 3 debounce + latch; priority Red > Stop > Green > speed (larger box).
  Red → stop; Green → restore; Stop → stop, wait 2 s at rest, resume previous, ignore Stop until unseen for 10 frames.
- **Two latch modes** (`--latch`):
  - `immediate` = the brief / Eq. 1 literally. FOUND: with the original weights the robot latches red about 4 m away, stops there (3.75 m from the
    light), and never detects the (small) green → **stalls forever** (0.2 laps in 200 s). It also applies higher limits 2–4 m before their sign.
  - `range` (default in driver mode) = range from the known printed sign size (z = fy·0.25/h), dead-reckoned with the COMMANDED speed between
    detections, fused with a max +0.3 m increase. Boxes touching the image border are not used for ranging (truncation inflates range).
    Stops at the stop line (dilemma zone → proceed); speed limits apply AT the sign (pending queue, nearest first); lower limits get anticipatory
    braking sqrt(v_new² + 2 a d).
  - **The Phase 5 autonomous latch default is still the user's decision** (the brief says immediate; evidence says range).
- Results on seed 7, 2 laps (compliance = % of time actual ≤ true posted limit + 5%, limit in force from the sign onwards):
  | run | weights | latch | laps / time | compliance | capped |
  |---|---|---|---|---|---|
  | floor it (120) | original | range | 2 / 78 s | 95.6% | 78.5% |
  | floor it | original | immediate | 0.2 / 200 s (stall) | n/a | |
  | floor it | sim-ft | range | 2 / 89.6 s | 94.8% | 81.3% |
  | mixed throttle | sim-ft | range | 2 / 99.3 s | 99.5% | 58.1% |
  | mixed throttle | sim-ft | immediate | 2 / 111.8 s | 90.4% | 56.0% (max e_ct 9.8 cm) |
  | floor it | GT signs | range | 2 / 100.4 s | 100% | 83.2% |
  The remaining violations are perception (misreads, missed signs); with GT signs compliance is 100%.
- Evidence: results/driver/*.png, floor_it.mp4, mixed.mp4 (1240×600: camera + HUD bars + map). Tests: tests/test_regulatory.py.

## Smooth braking (user: "stops too suddenly", 2026-11-30)
- config: A_REG 0.4 m/s² (comfortable; ≈1.6 m/s² full-size at 1:350/1:33), STOP_TAPER 1.5 /s (eases out at the line), JERK_MAX 1.0 m/s³,
  JERK_EMERGENCY 10 (when full braking is demanded), SLEW_GAIN 4. `SlewLimiter(jerk=...)`: jerk-limited mode (the brief's plain mode stays the
  default, and its tests are unchanged). Used by driver mode and the expert. Lower limits use LIMIT_LEAD 0.2 m (reach the limit before the sign).
- Range-latch fixes found by testing (all have regression tests in tests/test_regulatory.py): unknown range (box cut by the border) gives a comfortable
  stop / braking distance; no accelerating while approaching a stop (v_cap = max(v at latch, 0.15)); the dilemma check includes onset; red seen
  with its stop line already behind, or a red box cut by the TOP of the image, means proceed; only the NEAREST light counts (largest box);
  lights < 30 px (> ~3.8 m) are ignored; stopped for red with no light visible for 2 s means creep at 0.1 m/s; light behind us (line < −0.3 m,
  unseen 2 s) means resume; per-class independent debounce (a far sign is not starved by a near one); range fusion ignores jumps > 0.5 m
  (the next sign of the same value) and grows at most 2 cm/frame.
- Driver runs start 2.5 m before the start line on closed tracks (the first sign must be visible; the world is unchanged).
- Results (floor it at 120, 2 laps, sign compliance = % time v ≤ posted + 5%, limit from the sign onwards):
  seed 1/2/3/7 with GT signs: 95.4 / 97.2 / 96.5 / 100%; with the sim+real YOLO: 95.4 / 97.4 / 99.9 / 97.8%; seed 7 original weights 96.1%;
  OSM B500 100%, OSM ghat 100%. Peak decel ≤ 0.77 m/s², p99 jerk 1.0 (before smoothing: 1.46 / 11). No stalls on any tested track.
  **OPEN: 3–5 s over the limit remain even with GT signs on seeds 1–3** (range/dead-reckoning/lead): investigate in Phase 5/7.

## HIL (user request 2026-11-30): `pi/hil_server.py`, `control/hil.py`, `control/motor_calib.py`, `scripts/calibrate_motor.py`, `scripts/hil_report.py`
- The Pi side is a NEW file to copy next to raspberry-pi/main.py (the original folder is untouched) and run INSTEAD of main.py. Same gpiozero devices/pins
  (ENA 12 PWM @100 Hz, IN1 17, IN2 27). Endpoints /wheel?duty=&dir=&seq= (JSON reply incl. measured rpm), /pulses?since=, /status, /stop.
  Watchdog: duty 0 + pins low after 300 ms without a command. LM393 on --enc_pin (BCM, e.g. 24), --slots N; rpm is period-based over a 0.25 s window,
  0.5 ms chatter filter. `--with_camera` adds /wheel to camera.py's existing Flask app. `--mock` = gpiozero MockFactory; `--emulate` = a simulated
  motor + encoder TEST DOUBLE (u_min 0.2, tau 0.1, 180 rpm), clearly labelled; `--host 127.0.0.1` for local tests.
- Laptop: `scripts/drive.py --hil left --pi_url http://192.168.1.22:5000 --rerun spawn|file.rrd --motor_calib calib.json`; the sim motor
  runs in parallel; kinematics use the SIM wheels; headless HIL runs are paced to the wall clock. CSV columns v_sim_L, v_meas_L, hil_rtt_ms, hil_ok.
- Calibration: static sweep up/down → u_min, rpm_full (linear fit); step responses → tau, dead time (pulse-interval speed, curve_fit).
  `load_calibration` applies the measured motor TYPE to BOTH sides (keeping the brief's L/R mismatch), and Eq. 9 then uses the measured u_min.
- Verified ONLY against the mock test double: the fit recovers u_min 0.206 (0.20), tau 99 ms (100), 179 rpm (180); sim-vs-measured RMSE
  0.187 → 0.026 m/s with the calibration; localhost RTT 2.3 ms; watchdog trips at 300 ms. **Not yet run on the real Pi / motor / LM393.**

## (b) OSM real roads (done 2026-11-30): `data/osm_fetch.py`, `data/osm_roads.py`, `sim/roads.py`, `scripts/osm_slide.py`
- Overpass via the maps.mail.ru mirror (overpass-api.de was at capacity); raw JSON cached in data/osm/raw/. Data © OpenStreetMap contributors, ODbL.
- Route = longest geodesic path through the way graph; 1 m resampling; Gaussian smoothing 12 m along the road (8/12/15/20 compared); curvature
  by central differences. Stretch = longest real length (weighted by tagged-maxspeed fraction, +bonus per signal) that fits 8.6 m at a scale keeping
  |κ_sim| ≤ 2.3 with no self-approach < 1 m. Limits: rounded DOWN to multiples of 10 (marked ROUNDED), missing → country/road-class default
  (marked DEFAULTED), zones shorter than 1.4 m sim merged into the lower neighbour (marked MERGED). The opening sign is at 2.5 m (visible). Signals → lights.
- **The user's own road is still unknown** (their message had the literal placeholder "[ROAD NAME, TOWN]").
- b500_black_forest: 2.49 km at 1:197 → 12.6 m; min real radius 86 m; limits 60, 50 (tagged); 2 real signals.
  thamarassery_ghat: 2.12 km at 1:162 → 13.1 m; min radius 71 m; limit 85 → 80 (rounded). **Its hairpins (R 10–20 m, legs tens of metres apart)
  cannot fit the robot at any single scale, so the chosen stretch is the winding approach.** Dynamic similarity does NOT hold
  (lateral-accel ratio sim/real 0.15–0.18), as stated in the metadata. Lane width is not to scale.
- Open roads: Track.from_centerline (periodic=False), run_expert drives start → end, World.from_objects, make_road("osm:<key>").
  `--road osm:<key>` in drive.py and live_view.py. Held-out test data: `python data/generate.py --osm_only` → data/cnn/osm, data/yolo/*/osm.
- Slides: results/slides/osm_<key>.png (1920×1080): OSM map tiles (64 cached in data/osm/tiles, fetched once) with the OSM centreline and the
  robot's DRIVEN path mapped back onto them, plus the sim view and facts. "© OpenStreetMap contributors" on the map and in the footer.

## (c) YOLO re-fine-tune on sim + real (done): `data/yolo_finetune_mixed.py` → weights/yolo_signs_mix.pt (default in driver mode)
| model | sim test mAP50 | real test mAP50 | sim recall/prec @0.5 |
|---|---|---|---|
| original | 0.566 | 0.913 | 0.45 / 0.70 |
| sim-only ft | 0.851 | 0.514 | 0.78 / 0.82 |
| **sim+real ft** | **0.885** | **0.969** | **0.82 / 0.85** |
Recall by distance (sim+real): <1.5 m 0.97, 1.5–2 0.96, 2–3 0.88, 3–4 0.83, 4–6 0.62, ≥6 0.38. Real train+valid were copied into data/real;
the real TEST split was never trained on.

## Phase 4: multi-task CNN (done 2026-11-30, user asked to do it now): `models/mtcnn.py`, `train.py`, `scripts/phase4_report.py`
- Exactly the brief's architecture (252k params), heads, loss and augmentation; AMP, AdamW + one-cycle cosine, 20 epochs, batch 256, seed 0; about 45 s/model.
  Trained ONLY on random tracks (train 1000–1029, val 1030–1033); evaluated separately on random test tracks (1034–1039) and the OSM roads.
  Post-hoc σ_κ temperature (one scalar fitted on val, stored in the checkpoint).
- Results (results/phase4/metrics.json; latency 0.44 ms GPU batch 1, 1.1 ms 1-thread CPU):
  | model | split | ω RMSE | v RMSE | κ MAE | within 1σ |
  |---|---|---|---|---|---|
  | mtcnn.pt (λc 0.5, κ point) | random / OSM | 0.198 / 0.271 | 0.044 / 0.062 | 0.102 / 0.416 | 74% / 35% |
  | mtcnn_lc0.pt (λc 0, κ point) | random / OSM | 0.144 / 0.176 | 0.043 / 0.059 | 0.098 / 0.413 | 76% / 36% |
  | mtcnn_kwin.pt (λc 0, κ WINDOW 0.3–1.3 m) | random / OSM | 0.149 / 0.160 | 0.044 / 0.058 | **0.039 / 0.091** | 65% / 39% |
  Baselines (predict mean/median): ω 0.60 / 0.70; κ point 0.33 / 0.33; κ window 0.30 / 0.21.
- FINDINGS: (1) the consistency term (λc 0.5) HURTS ω (0.198 vs 0.144): the labels do not satisfy ω* = v*·κ* (ω* is pure-pursuit WITH recovery).
  (2) The brief's point κ* (0.3 m ahead) does NOT transfer to OSM roads (MAE 0.41, worse than the 0.33 baseline; ghat 0.62): OSM curvature changes 3–7×
  faster at sim scale (p95 |dκ/ds| 5.6–13.8 vs 1.4–2.8). The window label fixes it (OSM 0.091). (3) σ_κ is calibrated on random tracks but stays
  overconfident on OSM (z std 4–5): the uncertainty does NOT flag the domain shift. (4) OSM v_nom* is constant (fixed width 0.5 → 0.81), so it is uninformative there.
- **DECISION NEEDED: switch κ* to the window definition (deviates from the brief) and drop/zero λc?** Recommended: yes, mtcnn_kwin.pt for Phase 5.

## User decisions after Phase 4 (2026-11-30)
1. No extra road: keep B 500 + Thamarassery.
2. **Use mtcnn_kwin.pt** (κ = mean over 0.3–1.3 m ahead, λc = 0). KEEP mtcnn.pt / mtcnn_lc0.pt and their results (reported as findings).
   **Phase 7 MUST report lateral-acceleration violations on the TIGHTEST bends** (averaging smooths bend peaks); if any, propose a fix
   (e.g. a peak-curvature-ahead output). sim/metrics.py already logs tight_bend_max_alat / tight_bend_pct_alat_over (|κ| ≥ max(p90, 0.5)).
3. Latch: range mode (stop at the line, limits at the sign) in Phase 5+ (run.py default --latch range).
4. Phase 5 priority: yaw raw / scaled / curv during sign-induced slowdowns on curves. The speed-limit overshoot investigation goes in Phase 7.

## Phase 5: closed loop (`run.py`, `control/supervisor.py`, `control/messaging.py`, `control/gpio_actuator.py`, `sim/metrics.py`)
- Each 20 Hz step: render → YOLO (yolo_signs_mix.pt) + CNN (mtcnn_kwin.pt) on the ROI → message into DelayLine (latency ± jitter·U(−1,1)) →
  controller uses the newest delivered message; Watchdog (300 ms) zeroes the PWM via the mock pins and resets the slew → SignLatch(range) updated on
  NEW messages only → Supervisor (v_cmd = min(v̂_nom, v_sign, v_curv, v_max), jerk-limited slew) → yaw mode → IK/Eq. 8/Eq. 9 →
  MockGpioActuator.apply (gpiozero PWMOutputDevice ENA 12 / ENB 13, OutputDevice IN1–IN4 17/27/22/23) → **read back from the mock pins** →
  motor model → kinematics.
- Yaw curv = v_ref·(κ̂ + K_HEAD·(ω̂/max(v̂_nom, 0.05) − κ̂)), K_HEAD 0.5. The CNN has no heading output, so the correction is its learned recovery
  curvature. --uncert: k_σ = 1. --lighting_shift: Photometric(−0.15, 0.8, blur 0.6, noise 4). The run is LOST when |e_ct| > w/2 + 0.25 m.
- Closed tracks start 2.5 m before the start line; laps are counted from there. Logs carry the true κ (point and window), posted limit, light states.
- sim/metrics.summarise: e_ct, departures, a_lat (all + tight bends), sign compliance, red crossings / ran red / stop distance, speed RMSE, loop Hz,
  watchdog, and slow_curve_* (active=sign AND v_sign < v̂_nom − 0.05 AND |κ_true| > 0.5).
- `--record` needs dashboard.py (Phase 6). `--video` writes camera + map mp4.
- Metric details: slow_curve also requires v_act > 0.05 (moving). Red crossings within AMBER_EQ_S = 1 s of red onset count as dilemma_crossings
  (the sim has no amber), the rest as ran_red.
- Stop approach cap is distance-dependent: max(v at latch, 0.15, 0.5·sqrt(2·A_REG·d)). It used to be fixed, and the robot crept 22 s towards a stop 3.3 m away.

### Phase 5 results (scripts/phase5_evidence.py → results/phase5/; 4 configs × tracks 7 + 2000–2004, 1 lap, YOLO mix + mtcnn_kwin unless noted)
| | raw | **scaled** | curv (κ window) | curv (point-κ mtcnn_lc0) |
|---|---|---|---|---|
| slow-curve mean / max \|e_ct\| (cm) | 3.00 / 8.23 | **1.25 / 3.03** | 3.54 / 9.26 | 2.58 / 7.20 |
| whole-lap mean / max \|e_ct\| (cm) | 2.55 / 8.23 | **2.00 / 4.39** | 5.93 / 14.37 | 4.70 / 10.26 |
| sign compliance % | 97.2 | 93.5 | 95.1 | 94.1 |
Scaled is best on all 6 tracks. raw oversteers when a sign slows the robot on a curve (ω̂ is learned at v_nom: at SL10 it is ~6× too much
curvature; +13 cm on track 2001). curv with the WINDOW κ̂ turns in early (κ̂ is centred ~0.8 m ahead), then overshoots (−10 cm); the point-κ CNN helps
curv a little. 0 red-light violations, 1 dilemma crossing (track 2002, 0.3 s after red onset at 0.11 m from the line), 0 departures, 0 lost.
- **Track 2000: every config stalls at the first light**: the YOLO mix model reads that light's GREEN crop (eval crop 0132, an American-style
  orange housing with the green lamp lit) as "Red Light" at 0.92 confidence, so the robot waits forever (the safe failure; no unsafe timeout was added). A perception finding.
- Visible misreads in the track-7 trace (e.g. a 50 latched as 10 → crawling at 0.08 m/s for about 20 s): perception, to be quantified in Phase 7.
- Loop rate: about 88 Hz for a single run (30 Hz with 3 runs sharing the GPU); both are above the 20 Hz control rate.
- Demo: results/phase5/closed_loop_t7_scaled.mp4 (stop sign, signs, red light stop 0.22 m before the line, green resume). The figures are
  yaw_modes_bars.png, zoom_slowdown_curve_t*.png, full_lap_{scaled,curv}_t7.png.
- **OPEN (user's call): the default yaw mode.** The brief's demo uses --yaw curv; the evidence says scaled.

## Pending user questions (asked 2026-11-30, after Phase 3 data generation)
- (ANSWERED: skipped) Generalisation / "sandbox" proposals: (1) road variety knobs (markings, surfaces, lighting, S-bends) BEFORE Phase 4 and regenerate data;
  (2) a classical lane detector (IPM bird's-eye + edges + curve fit) as a baseline vs the CNN, shown in the live viewer and compared in Phase 7;
  (3) potholes as a hazard (texture + expert/supervisor slow-down + IPM blob detection). Junctions/multi-lane deferred. **No answer yet.**
- The user also asked whether the labels are "made up": answered. κ*, ω* and the sign boxes are exact sim geometry; v_nom* is a defined policy (brief's
  rule); there is no external dataset; real-world transfer is unproven.

## Phase plan (details in BRIEF.md)
0. Inspect existing work, copy weights, write CLAUDE.md
1. Simulator core `sim/`: track, robot, motor, world, expert. Evidence: 3 tracks × 3 laps plot + κ(s)
2. Camera renderer `sim/camera.py`, `sim/signs.py`. Evidence: mp4 with GT boxes, ≥30 FPS
3. Data generation + YOLO transfer check `data/`. Fine-tune a copy if mAP50 < 0.7. Report recall by box height + distance (user requirement)
4. Multi-task CNN `models/mtcnn.py`, `train.py`. Evidence: loss curves, scatter per head; mtcnn.pt + λ_c=0 model
5. Closed loop `run.py`, `control/`: supervisor, yaw modes, mock GPIO, latency/watchdog, `--pwm_map {comp,pi_linear}`,
   stop-sign wait + ignore-until-out-of-frame. Evidence: lap with sign slowdowns + red stop
6. Rerun dashboard `dashboard.py`: blueprint tabs, --record .rrd
7. Experiments + report `experiments.py`, `report.py` → results/metrics.csv, figures, report.html (+ pi_linear result)
H. Hygiene: README, seeding, pytest tests (IK, saturation, slew, parsing/latching, mock-GPIO round trip)

## Progress checklist
- [x] Phase 0: inspection, weights copied, CLAUDE.md + BRIEF.md, venv. User OK'd it with the decisions above.
- [x] Phase 1: simulator core. Evidence in `results/phase1/` via `scripts/phase1_evidence.py`. User OK'd it (2026-11-30).
- [x] Phase 2: camera renderer + sign assets. Evidence in `results/phase2/` via `scripts/phase2_evidence.py --laps 3`. **Awaiting user OK.**
- [x] Phase 3: data + YOLO transfer check (user OK'd; fine-tune to be redone as sim + real, step c).
- [x] (a) Driver mode + smooth braking + latch fixes.
- [x] HIL left mode + calibration (mock-tested only; real Pi pending).
- [x] (b) OSM real roads (2 of 3; the user's road name is missing) + slides.
- [x] (c) YOLO re-fine-tune on sim + real → yolo_signs_mix.pt.
- [x] Phase 4: multi-task CNN (3 models). User OK'd it; using mtcnn_kwin.pt.
- [x] Phase 5: closed loop + yaw comparison. **Awaiting user OK + default-yaw decision.**
- [ ] Phase 6: Rerun dashboard
- [ ] Phase 7: experiments + report
- [~] Hygiene: README has setup + wiring; tests exist for IK, saturation, slew, PWM maps, motor, track, camera and the split policy. Still to add: parsing/latching, mock GPIO.

## User requests after Phase 5 (2026-11-30): IN PROGRESS
User: "bit too slow in this section [track 7 between SL50 and SL120] ... continue with the project; once done tell me how to demo different
tracks; make the track look prettier (like the ghat section); add sides of the road like we drive LEFT in India; when displaying speed mention
the converted speed (km/h) and the RPi equation; free to make changes to make the project more result oriented."
- DONE: slow section = perception. A speed sign cut by the image border (the one being passed) was misread (50 → "10" @0.67), so the robot crawled for 18 s.
  Fix: SignLatch does not read speed-sign boxes touching the border (`_cut`) or < SPEED_MIN_H = 32 px (> ~3.6 m: Phase 3 showed far reads are unreliable).
  Track 7: lap 71.8 → 54.2 s, compliance 94.1 → 97.1%; 2001: 80.9 → 56.3 s, 94.1 → 100%; 2003: 88.3 → 99.7%.
- PLAN (in order): (1) Indian LEFT-hand 2-lane road: the robot drives the LEFT lane, signs on the LEFT verge, white dashed centre line,
  stop lines across the left lane; Track.errors relative to the lane centre; pure pursuit on the lane centre; lane width per lane;
  rebuild the OSM roads. (2) Prettier scenery: grass/dirt verges, trees as billboard sprites, hill/sky panorama above the horizon.
  (3) HUD/dashboard: speed in m/s AND km/h-equivalent (v/ALPHA_SCALE) + duty with Eq. 9 and the Pi's duty = speed/120. (4) Regenerate Phase 3 data,
  re-check YOLO, retrain the Phase 4 CNNs, rerun Phase 5. (5) Phase 6 Rerun dashboard. (6) Phase 7 experiments + report.html (+ the tight-bend a_lat report,
  speed-overshoot investigation). (7) Tell the user how to demo different tracks.
- DONE (2026-11-30, after Phase 5): **two-lane LEFT-hand road** (config TWO_LANE / TRAFFIC_SIDE "left"; LANE_W 0.35–0.45 per lane;
  TRACK_KAPPA_MAX 1.6 on the centreline (inner-lane R ≥ 0.4); TRACK_MIN_SEP 1.7; NARROW/WIDE 0.37/0.43). Track: half_road, lane_offset
  (+w/2 left), lane_kappa, drive_point(), lane_curvature(); errors() is relative to the DRIVING LINE. Signs on the left verge, stop lines across
  the left lane only. The expert, generator, driver, run.py and train.py use the driving line / lane curvature.
- DONE: **scenery**: grass texture (+ dirt verge, white edges, white dashed centre), grass beyond the arena, a world-fixed 360° panorama (sky, clouds,
  3 hill layers), trees as billboard sprites (World.trees, ≤ 90, ≥ 0.45 m off the road, occlude signs, never labelled). Render 23.7 ms (42 FPS).
- DONE: HUD speed text = m/s + km/h-eq (sim/overlay.kmh/speed_text) and pwm_text (the Pi's duty = speed/120 vs the applied Eq. 9 duty) in run.py and drive.py.
- DONE: OSM rebuilt for two lanes (0.4 m lanes): B500 1.83 km @1:166 (60, 50, 1 signal); ghat 1.62 km @1:106 (80 rounded). Slides need regenerating.
- Archived single-lane results/weights: results/archive_single_lane/, weights/archive_single_lane/ (incl. yolo_signs_mix.pt).
- scripts/rebuild_all.sh = regenerate data → OSM split → data report → YOLO eval → train CNNs → Phase 4 figures → Phase 5 comparison.
  On the new scene the YOLO mix model dropped to sim mAP50 0.742 (was 0.885; real still 0.969) → **re-fine-tune it on the new sim + real data**
  (data/yolo_finetune_mixed.py) after the rebuild, BEFORE Phase 7.
- Phase 6 DONE (code): dashboard.py (Recorder: rr.set_sinks(FileSink/GrpcSink), blueprint tabs Perception / Multi-task CNN / Supervisor /
  Vehicle telemetry / Map / Run info, sim_time timeline, JPEG images, TextLog of active-constraint changes). run.py --record x.rrd / --rerun_live.
  Verified with `rerun rrd verify`. About 1.2 MB per sim second.
- run.py: default --yaw scaled (Phase 5 evidence; the brief's demo used curv), --gt_signs, --seed (light phases + a ±5 cm/±5° start offset), pending logged.
- Phase 7 code: experiments.py (297 runs: C1–C6, C7a λc=0.5 point, C7b λc=0 point, C4-GT; extras battery/lighting/latency on C4+C5;
  OSM roads; tracks 2000–2004 × seeds 1–3; max_time 180 s; resumable; results/metrics.csv, results/runs/*.json|csv.gz) and report.py
  (figures + self-contained results/report.html incl. tight-bend a_lat verdict, overshoot cause breakdown, failures).
- 2026-11-30 (after the second rebuild): lights now stand 1.0 m past their stop line (was 1.5; size-ranging was ~0.5 m off on left bends with
  the light on the inner verge). Red-light dilemma decision uses RANGE_SLACK 0.5 m (err towards stopping); a red box cut by the TOP still means "proceed".
  Found on the rebuilt road: YOLO missed a red light on track 2003 (perception) → the YOLO sim+real re-fine-tune on the new data is in the rebuild pipeline.
- **USER DIRECTIVE (2026-11-30): "No more environment changes after this rebuild. Only bug fixes, Phase 6 and Phase 7."**
  World/camera/road/scenery/track generation/data are FROZEN after scripts/rebuild_all.sh finishes. Allowed: bug fixes, Phase 6 (dashboard), Phase 7
  (experiments, report). Still owed to the user at the end: regenerate the OSM slides + demo video on the new road, and how to demo different tracks.
- Phase 6 additions (user, 2026-11-30): Multi-task CNN tab has "ω LIVE: raw ω̂ vs scaled ω̂·v_ref/v̂_nom vs commanded vs actual"; a run-info panel
  is also in the Perception tab; HIL panels (vehicle/hil, hil_rtt); driver request on the speed plot. drive.py: --record x.rrd (dashboard),
  --video x.mp4 (was --record), --rerun_live (old Recorder class removed). Both .rrd verified with `rerun rrd verify`; the GUI layout itself not seen.
- Red-light metric: a crossing is a dilemma ONLY if a "too late" latch event happened since red onset (run.py logs latch_event per step);
  otherwise it is ran_red; missed_red = ran red without the latch ever entering red mode. (Phase 5/7 runs after 15:15 use this.)
- scripts/demo_safety.py (seeds 1–30 + both OSM roads, default mode; SAFE = completed, no departure, no red violation, compliance ≥ 95%) →
  results/demo_safety/{summary.csv,list.md}; queued by scripts/after_training.sh (log results/demo_safety.log).
- User wants at the end: scaled numbers on two-lane roads (slowdown-on-curve error, departures, red violations), whether track 2003's red is
  still missed after the YOLO re-fine-tune (misses = violations), the seed 1–30 demo-safety list, both OSM roads in autonomous mode, THEN demo instructions.
- FINAL rebuild results (2026-11-30 ~15:48, frozen environment): YOLO mix re-fine-tuned on the final data: sim test mAP50 0.716, mAP50-95 0.665,
  recall/precision @0.5 0.783/0.839; real test mAP50 0.961. Phase 5 (6 tracks, 1 lap): scaled slow-curve |e_ct| 1.40/2.28 cm, 0 departures,
  0 ran_red, compliance 99.45%, completed 5/6; raw 1.44/3.34, 6/6; curv (window) 3 lost; curv (point) 3 lost.
- Demo safety (results/demo_safety/list.md): SAFE 18/32 = 2,3,4,5,6,7,8,9,13,16,17,20,23,24,26,28,29, osm:b500. Most NOs = compliance 88–95%
  (overshoot → Phase 7 investigation). Track 15: 1 missed red. Track 12 + osm:thamarassery_ghat: a lane departure of ~43 cm into the
  ONCOMING lane = the CNN mis-steering (track 12: ω̂ −1.0 on a κ −0.6 right bend, heading error 33° > the 30° recovery range; ghat: κ̂ sign wrong
  through a sharp S-bend, κ +0.4 → −0.9). Model limitations, not code bugs (environment frozen → report as findings).
- BUG FIXES after the first Phase 7 pass (2026-11-30 ~17:00): (1) **far-green release**: stopped at a near red, the near light briefly missed, a FARTHER
  green (smaller box) released the robot → drove through red (5 runs). Fix: a green must be ≥ GREEN_RELEASE_FRAC (0.7) × the latched red box height
  (unless cut by the top). (2) **debounce**: latch fired only when count == N_c, so a rejected attempt became permanent; now ≥ N_c (latch actions
  are idempotent). Tests: test_far_green_does_not_release_a_red_stop. (3) metric: red crossings split into ran_red (drove through, incl. missed)
  vs red_overrun (crossed while braking for red, came to rest ≤ 0.6 m past the line while still red). Findings from the first pass: the curvature bound
  is active only 0.1% of the time (κ̂ ≤ ~1.18 → v_curv ≥ 0.81 ≥ v_nom), so C1 = C2 and C5 ≈ C6; % compliance is inflated by long stops,
  so report over_limit_s per lap.
- scripts/rerun_phase7.sh = experiments + demo safety + report + OSM driver runs/slides + demo_t7.rrd/mp4 (log results/rerun_phase7.log).
- **USER (2026-11-30 ~17:10): no time for another re-run after scripts/rerun_phase7.sh.** This run is FINAL. Any new issue found afterwards →
  report it as a known limitation (with numbers), or fix the ANALYSIS only (sim/metrics.py and report.py recompute from the saved logs in
  results/runs/*.csv.gz) — never re-simulate.
- 2026-11-30 ~17:45: sim/metrics.py crashed (Series & list) whenever a run crossed a line on red → those runs (21 by then) wrote NO result.
  Fixed (numpy arrays); run.py now saves the CSV BEFORE summarising. TODO after scripts/rerun_phase7.sh finishes: `python experiments.py --workers 4`
  (runs only the missing ones; deterministic, so identical to what the crashed runs would have produced) then `python report.py`.
  Note: missed_red counts any red crossing where the latch never went red (it can overlap red_overrun); ran_red excludes overruns.
- **FINAL (2026-11-30 18:45): Phase 7 complete** (297/297 runs after a 21-run catch-up; report results/report.html; demo safety results/demo_safety/list.md;
  slides results/slides/*.png; demo results/demo_t7.{rrd,mp4}). Key: C4 scaled base: slow-curve 1.42/2.55 cm, 0 departures, 0 drove-through reds, 1 overrun,
  13/15 complete (2 stalls on 2002: stopped 5–18 cm past the line, ~0.8 m from a light whose green, cut by the frame top, isn't recognised → waits; safe failure).
  Track 2003 red: 0 misses with YOLO (only the no-YOLO C1/C2 miss it). Demo-safe 18/32. OSM: B500 clean; ghat: 1 lane departure per seed (43 cm, S-bend).
  Lateral acceleration: 25/297 runs > 0.8 on tight bends (max 0.845; demo t7 0.97); the window κ̂ hides peaks; a true-peak bound would slow at 96% of the
  violation samples → proposed fix: a peak-|κ|-ahead head (NOT implemented: no re-run time). Curvature bound active 0.1% (C1 = C2, C5 ≈ C6).
- [x] Phase 6, [x] Phase 7. Remaining: user-facing demo instructions (given in chat 2026-11-30).
- 2026-11-30 ~19:10: DEMO.md written (track 4 live, B500, driver mode, report, optional ghat failure, safe list, backups demo_t4/demo_b500 .rrd). Pushed to github.com/suhaybfr/sim-autonomy (PRIVATE, branch main); .gitignore excludes .venv, data/{cnn,yolo,real,real_test}, runs/, results/archive_single_lane, results/demo_t7.rrd.
- **2026-11-30 ~19:30: driver mode now steers with the CNN** (user caught that drive.py still used the pre-Phase-4 GROUND-TRUTH stand-ins:
  pure pursuit on the true driving line + true κ for the curvature bound). Now `--steer cnn` (default): mtcnn_kwin.pt on the ROI, scaled yaw
  (omega_hat·v_ref/v_nom_hat), v_curv from κ̂; logs omega_hat/kappa_hat/v_nom_hat/sigma/cnn_ms so the Rerun CNN tab works in driver mode;
  `--steer gt` keeps the old stand-in (labelled). Checked floor-it seed 4/9/B500 + mixed throttle: 0 departures, max 2.9–5.5 cm.
  AFFECTED before the fix: results/driver/* evidence from before 19:30 and the OSM slides (driven path was ideal-steered; the ghat slide hid the
  CNN's 43 cm departure). Slides regenerated from CNN-steered runs and now state the steering source. NOT affected: run.py / Phase 5 / Phase 7 /
  demo safety (control = YOLO dets + CNN only; ground truth only renders the camera, scores the run, and in the labelled C4-GT config).
- 2026-11-30 ~19:45: **CNN visual output** (sim/cnn_viz.py, same pinhole geometry as Camera, asserted identical): the CNN's steering path
  (arc ω̂/v̂_nom, blue ribbon), predicted road curvature (arc κ̂, aqua dots) and its input strip, drawn on the camera image in drive.py,
  run.py, Rerun and the web page. **Web dashboard** (webdash.py + web/index.html; Flask + SSE + MJPEG, 127.0.0.1:8050): `--web [PORT]`
  on run.py and drive.py; tiles, direction panel (CNN vs actual vs true lane, robot frame), steering dial, 6 live charts with hover and
  freeze, latch event log; W/S/Space from the browser in driver mode; stays up after the run (Ctrl+C). Verified with headless Firefox
  screenshots (autonomous track 4 and driver mode at a stop sign). drive.py rows now carry e_psi.
- 2026-11-30 ~19:35: **results dashboard** scripts/results_dashboard.py + web/results_template.html → results/dashboard.html (self-contained,
  offline, 0.4 MB): KPI tiles, config bars (7 metrics), yaw modes per track, robustness C4 vs C5, lap traces from the saved logs, red-light and OSM
  tables, YOLO/CNN tables + recall by distance, demo-safe grid, findings. All values computed from results files. NOTE: final CNN (mtcnn_kwin,
  results/phase4/metrics.json): κ MAE 0.050 random / 0.058 OSM, ω RMSE 0.255 / 0.221 (older numbers 0.043/0.061 in chat were from a superseded run).
- 2026-11-30 ~20:15: EXPLAINED.md (plain-language deep explanation + presentation story + 35 evaluator Q&As; setup/rebuild in an appendix). models/mtcnn.py falls back to CPU when no CUDA (runtime only; training still needs a GPU). scripts/paper_figures.py -> ../paper/fig_*.png.
- 2026-12-22: **refactor** (user: cleaner, shorter, explainable; demo should show real-world use). ONE control loop: run.py::run(); scripts/drive.py is
  that loop with a Throttle; sim/car.py (pose + truth), sim/viewer.py (window/web/Rerun/video). control/regulatory.py split into 5 named steps.
  Verified: logs bit-identical to the old code on 4 reference runs; old vs new latch identical on 1.2M fuzzed steps. One behaviour change:
  two speed limits readable in the same frame -> the LOWER one wins (was random set order). Removed: --steer gt, drive.py --split/--signs, and
  scripts phase1/2_evidence, smoothing_compare, live_view, after_training.sh, rerun_phase7.sh (in git history).
- **Demo page**: demo.py + webdash.py + web/{index.html,style.css,app.js,charts.js}. Story first, engineering view folded. New log column crossed_red.
- **Pi code**: pi/hil_server.py fixed (SIGTERM stops the motor, watchdog race, slow rpm scan, power off before a direction flip); pi/speed_control/ = bug-fixed
  copy of the original robot code (original untouched). Tests: tests/test_pi.py (mock pins only, NOT run on the real Pi).
