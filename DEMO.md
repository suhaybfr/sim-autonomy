# Demo guide: step by step

A ~10-minute demo built only from runs that were checked to be clean. Every number quoted here comes from
`results/` (the final Phase 7 run, 2026-11-30). There is one optional failure case at the end (step 7), clearly marked.

> **Rule for live runs:** use only the tracks in the safe list (step 8). Avoid seeds 12 and 16 and the Thamarassery ghat road
> unless you are deliberately showing step 7.

---

## Live web dashboard (works with every command in this guide)

Add `--web` to any `run.py` or `scripts/drive.py` command, then open **http://127.0.0.1:8050** in a browser:
```bash
python scripts/drive.py --seed 4 --web          # you drive (W/S/Space work in the browser tab too), the CNN steers
python run.py --track_seed 4 --web              # fully autonomous
```
What's on the page, all live from the simulation step:
- **Camera:** YOLO's boxes plus **the CNN's own visual output**, drawn on the road:
  - blue ribbon = the path the CNN steers along (curvature ω̂/v̂_nom);
  - aqua dots = the road curve the CNN predicts (κ̂);
  - dashed line = the strip of the image the CNN sees.
- **"Now" tiles:** speed in km/h-eq, your request, posted limit, CNN turn command, CNN curvature (± σ, with the true
  value and the error), actual turn rate, lane offset, heading error, PWM duty, and the current decision (red light /
  stop sign / speed limit).
- **Direction panel:** a top-down view of the CNN's steering path vs the robot's actual path vs the real lane ahead.
- **Steering dial:** CNN command vs raw CNN output vs actual turn rate.
- **What the networks see:** the 200×66 CNN input strip and the map.
- **Live charts (last 20 s):**
  - turn rate (raw ω̂ / scaled command / actual);
  - curvature (CNN steering / CNN road κ̂ ± σ / actual / true road);
  - speed (every cap: sign, CNN, driver, posted limit);
  - lane position;
  - PWM duty;
  - inference latency.

  Hover a chart for exact values; **Freeze charts** pauses them so you can explain a moment.
- **The sign and light decision log.**

When the run ends, the page stays up, so you can walk through the charts. Press Ctrl+C in the terminal to close it.
`--web 8051` picks another port. You can use it alongside `--rerun_live`, or instead of it.

The same CNN overlay is also drawn in the camera windows and in Rerun's camera view. In driver mode, **G** also draws
the true lane centre (white dashes), for comparison only.

## 0. The day before (5 min, do this once)

```bash
cd ~/ann-dl/sim-autonomy
source .venv/bin/activate
python run.py --track_seed 4 --rerun_live        # check that BOTH windows open: the camera/map window and Rerun
```
- Close it with **Q** or **Esc** in the camera window (click the window first).
- In Rerun, check that the tabs are there: **Perception, Multi-task CNN, Supervisor, Vehicle telemetry, Map, Run info**.
  Arrange the window the way you want to show it; Rerun remembers the layout.
- If any window fails to open, use the backups (step 9). They need no GPU and no simulation.

## 1. Before the evaluator arrives

Open two terminals, both in the project with the venv active:
```bash
cd ~/ann-dl/sim-autonomy && source .venv/bin/activate
```
Have these open in a browser or image viewer, ready to switch to:
- `results/report.html`: the full results report (figures and tables).
- `results/slides/osm_b500_black_forest.png`: the real-road slide for step 4.

## 2. Introduce the system (1 min, no commands)

A camera frame goes to two networks:
- **YOLO** reads signs and traffic lights (fine-tuned on simulated plus real images).
- **The multi-task CNN** predicts steering ω, nominal speed v and road curvature κ.

A supervisor then picks the speed: `v_cmd = min(v_CNN, v_sign, v_curvature, v_max)`. That speed goes through the same
PWM equation as the Raspberry Pi code and mock GPIO pins, then into a motor model.

It's an Indian left-hand two-lane road: the robot drives the left lane. Speeds are shown in m/s and as the km/h-style
units the Pi uses (`duty = speed/120`).

## 3. Live autonomous run: track 4 (about 45 s)

```bash
python run.py --track_seed 4 --rerun_live
```
The lap is 44 s and it ends by itself. What happens, and when (sim time, shown in the Rerun timeline):

| time | what to point at |
|---|---|
| 0–5 s | Robot in the **left lane**; HUD shows the speed in m/s and km/h-eq plus the Pi's duty vs the compensated duty |
| **~5.7 s** | **Red light:** it brakes smoothly and stops **at the stop line** (not at the light) |
| **~10.6 s** | **Green:** resumes the previous limit (120) |
| **~19.5 s** | **Stop sign:** stops at the line, waits 2 s, resumes the previous limit, then ignores that sign until it leaves the frame |
| **~32 s** | Sees **SL70 3.4 m ahead**; the limit is applied **at the sign** (~38.6 s), not when first seen, and it slows down early so it reaches 70 by then |

What to show in Rerun:
- **Perception tab:** YOLO boxes, the CNN's input crop (ROI), the latch state, the map and the run-info panel.
- **Multi-task CNN tab → "ω LIVE":**
  - **raw** ω̂: what the CNN outputs, learned at normal speed;
  - **scaled** ω̂·v_ref/v̂_nom: what the robot uses;
  - **commanded** and **actual** ω.

  Point at a slowdown on a curve: raw ω̂ would turn far too hard at low speed, while the scaled one matches the
  curve. That's the yaw-mode result, *scaled* (1.42 cm mean error in sign slowdowns on curves, 0 lane departures in
  15 test runs).
- **Supervisor tab:** which constraint is active (CNN / sign / curvature) and the speed traces.

Result of this exact run: lap 44.4 s, mean lane error 1.95 cm (max 3.59 cm), 0 departures, 100% sign compliance,
2 red-light stops, 0 red lights run.

## 4. Real road: B 500, Black Forest, Germany (about 25 s)

1. Show `results/slides/osm_b500_black_forest.png`. It shows the real road from OpenStreetMap, with the path the
   robot drove mapped onto the same shape, credited **"© OpenStreetMap contributors"**.
   - 1.83 km of real road, scaled 1:166.
   - Real tagged limits of 60 and 50, plus 1 real traffic signal.
   - **The CNN never saw this road in training:** it's a held-out test.
2. Run it:
   ```bash
   python run.py --road osm:b500_black_forest --rerun_live
   ```
   - It's an open road: the run ends at the end of the stretch (~23 s).
   - It reads 60, then 50; then there's the traffic light (red or green depending on timing).
   - Result: 0 departures, 2.2 cm mean error, 100% compliance on all 3 test seeds.
   - **If asked:** at the very start the first sign is sometimes read as "30" from far away for half a second, then
     corrected to 60. That's YOLO at the edge of its range. It errs towards *slower*, so it isn't a violation.

## 5. Driver mode: you drive with W/S, the CNN steers (1–2 min)

Terminal 1:
```bash
python scripts/drive.py --seed 4 --rerun_live --web
```
- The camera/map window opens, plus the Rerun dashboard; the web dashboard is at http://127.0.0.1:8050.
- **Click the camera window** (keys only work when it has focus).

Keys:
- **W:** +5 units (as on the Pi).
- **S:** −5 units.
- **Space:** 0.
- **P:** pause.
- **G:** show the ground-truth boxes.
- **Q:** quit.

Terminal 1 also prints every sign and light decision as it happens (e.g. `t=  5.7s  RED LIGHT: STOP at line`).

**Steering is the multi-task CNN, from the camera image only**, in the same scaled mode as the autonomous runs. The
second line of the HUD shows the CNN live: ω̂, κ̂, v̂_nom and its inference time. You only control the throttle.
Floor it with W, then show:
- the robot **caps your speed** at the speed signs;
- it **stops for the red light and the stop sign** even though you're still asking for full speed.

What to show in Rerun:
- **Multi-task CNN tab:**
  - "ω LIVE": raw vs scaled ω̂, commanded vs actual;
  - κ̂ ± σ vs the true curvature;
  - v̂_nom;
  - CNN latency (~2 ms).
- **Perception tab:** the ROI crop the CNN actually sees.
- **Supervisor tab:** your request (purple) vs v_sign and v_curv, and which one is active.

Checked headless before the demo (seed 4, B 500, seed 9; full throttle and mixed throttle): 0 lane departures, max
lane error 2.9–5.5 cm, 0 s over the limit on seed 4 and B 500.
- Real road: `python scripts/drive.py --road osm:b500_black_forest --rerun_live`
- Optional, for comparison: `--steer gt` brings back the old ideal-path stand-in steering, labelled on screen.

## 6. Results (2–3 min): `results/dashboard.html` (interactive) or `results/report.html` (all figures)

Open `results/dashboard.html` in a browser; it works offline. Metric buttons switch the charts, the lap-trace
selectors pick any test track/seed, and hovering shows exact values. Rebuild it with `python scripts/results_dashboard.py`.


297 runs: 9 configurations × 5 held-out tracks × 3 seeds, plus battery sag, lighting shift, 100/200/400 ms latency and
both OSM roads. Headlines:
- **Scaled yaw (the default)** vs raw vs curv, during sign slowdowns on curves:

  | | scaled | raw | curv |
  |---|---|---|---|
  | mean error | **1.42 cm** | 1.31 cm | 3.91 cm |
  | worst case | **2.55 cm** | 3.79 cm | 34 cm |
  | lane departures | **0** | 0 | 8 |

- **0 red lights run** by the full system on the test tracks. YOLO no longer misses the light on track 2003. Without
  YOLO (the C1/C2 baselines), 9 reds were run: the detector is what makes it safe.
- **Robustness:**
  - battery sag and lighting shift: still 0 departures;
  - 400 ms latency: the 300 ms watchdog holds the robot stopped, by design.
- **Honest findings** (all in the report):
  - The curvature speed limit almost never engages on these tracks (0.1% of the time).
  - Brief lateral-acceleration peaks on the tightest bends: max 0.85 m/s² vs the 0.8 limit, in 25 of 297 runs. The
    averaged curvature hides the bend peak. Proposed fix: a "peak curvature ahead" output; the saved logs show it
    would have slowed the robot at 96% of those moments.
  - The CNN predicts curvature on real roads with 0.058 1/m error, vs 0.050 on held-out random tracks.
- **Hardware link:** the same PWM path drives a real motor through `pi/hil_server.py` (`--hil left`). The calibration
  script is ready; it was tested against a simulated motor so far.

## 7. Error demos (evaluators like these)

All three reproduce exactly: same command, same moment. Open http://127.0.0.1:8050 and watch the time in the header.

| what goes wrong | command | when | what to point at |
|---|---|---|---|
| **CNN mis-steers**: drifts 44 cm out of its lane | `python run.py --track_seed 12 --web` | t ≈ 40 s | Curvature chart: CNN κ̂ vs the true road; lane-position chart leaves the dashed edge |
| **YOLO misses a red light** and drives through it | `python run.py --track_seed 16 --web` | t ≈ 39 s | Camera: no box on the red light; the decision log shows no "RED LIGHT" event |
| **Real road the CNN never saw**: drifts 43 cm at an S-bend | `python run.py --road osm:thamarassery_ghat --web` | t ≈ 42 s | Direction panel: CNN path curves the wrong way vs the true lane |
| **Missed speed sign** (safe, but over the limit) | `python run.py --track_seed 18 --web` | t ≈ 6–8 s | Speed chart: actual above the dashed posted limit; "robot's latched limit: none" |

What to say: the system's weak points are perception. The CNN has seen no sharp S-bends, and YOLO misses some
signs and lights. Everything after perception (latch, supervisor, PWM, watchdog) does what it's told. With perfect
labels (C4-GT) no red lights are run. The results dashboard lists all of these per track.

## 8. Safe tracks (if asked "try another one")

Checked in the final demo-safety run (`results/demo_safety/list.md`): lap completed, 0 lane departures, 0 red lights
run, ≥ 95% sign compliance.

**Safe:** 2, 3, 4, 5, 6, 7, 8, 9, 13, 15, 17, 20, 23, 24, 26, 28, 29 and `osm:b500_black_forest`

```bash
python run.py --track_seed 9 --rerun_live     # any number from the list
```
- Best ones to show: **4** (44 s, red light + stop sign + speed sign) and **9**.
- **7** is safe but longer (77 s) and busier.
- **Avoid:** 12 (lane departure), 16 (one missed red light), the ghat road (step 7), and every seed not in the list
  (sign compliance just under 95%).
- Use the default `--seed` (don't pass one): those are the runs that were checked.

## 9. Backups (no simulation, no GPU)

If anything fails live, replay a recorded run. It's the same dashboard, and you can scrub the timeline:
```bash
rerun results/demo_t4.rrd        # track 4, the step 3 run
rerun results/demo_b500.rrd      # B 500, the step 4 run
rerun results/demo_t7.rrd        # track 7 (not in the GitHub copy: the file is too large)
```
Or play the videos:
- `results/demo_t4.mp4`, `results/demo_b500.mp4`, `results/demo_t7.mp4`: camera + map;
- `results/driver/osm_b500_floor_it.mp4`: driver mode on B 500.

## Troubleshooting

| problem | fix |
|---|---|
| Camera window doesn't open (Wayland) | `QT_QPA_PLATFORM=xcb python run.py ...` (already the default inside run.py) |
| Rerun doesn't appear with `--rerun_live` | run `rerun` in the second terminal first, then start the run again; or use `--record x.rrd` and open it afterwards |
| Keys do nothing in driver mode | click the camera window first |
| Run is slow or stutters | close other GPU apps; the loop needs 20 Hz and normally runs at 25–90 Hz |
| Anything else | switch to the backups in step 9 |
