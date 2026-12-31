# How to run it: copy and paste

Every block below can be pasted straight into a terminal. Open a terminal with **Ctrl + Alt + T**.

## 0. Every time you open a new terminal (paste this first)

```bash
cd ~/ann-dl/sim-autonomy
source .venv/bin/activate
```

You should now see `(.venv)` at the start of the line. Every command below assumes you've done this.

**Stop any run:** press **Ctrl + C** in the terminal, or **Q** in the camera window.

---

## 0b. The demo (easiest: one command, buttons for everything)

```bash
python demo.py
```

Open **http://127.0.0.1:8050** and press a scenario. Try **Cut the camera link** while it is moving.

---

## 1. Autonomous run with the live web dashboard (the main demo)

```bash
python run.py --track_seed 4 --web
```

Then open this in your browser: **http://127.0.0.1:8050**

- The robot drives one lap (~45 s) by itself.
- About 6 s in, it stops at a red light; about 20 s in, at a stop sign; about 33 s in, it slows for a 70 sign.
- When the lap ends, the page stays up so you can explain the charts. Press **Ctrl + C** when you're done.

**Another track:** change the number. Clean tracks: 2, 3, 4, 5, 6, 7, 8, 9, 13, 15, 17, 20, 23, 24, 26, 28, 29.

```bash
python run.py --track_seed 9 --web
```

---

## 2. Driver mode: you control the speed, the CNN steers

```bash
python scripts/drive.py --seed 4 --web
```

Then open (or refresh) **http://127.0.0.1:8050**

- **Click the web page** (or the camera window), then:
  - **W** = faster (+5 each press);
  - **S** = slower;
  - **Space** = stop.
- Press W ~15 times to floor it. The robot still slows at speed signs and stops at red lights and stop signs.
- Note: driver mode uses `--seed`, not `--track_seed`.

---

## 3. A real road (OpenStreetMap)

First show the slide (map + the robot's path):

```bash
xdg-open results/slides/osm_b500_black_forest.png
```

Then drive it:

```bash
python run.py --road osm:b500_black_forest --web
```

Or drive it yourself:

```bash
python scripts/drive.py --road osm:b500_black_forest --web
```

---

## 4. Results dashboards (no simulation, opens instantly)

Interactive results (charts, safety grid, per-track details):

```bash
xdg-open results/dashboard.html
```

Full report with all figures:

```bash
xdg-open results/report.html
```

---

## 5. Error demos (failures, on purpose)

Run one, open **http://127.0.0.1:8050**, and watch the sim time at the top of the page.
**Press Ctrl + C on the previous run before starting the next one** (an old run keeps the page's port busy).

Track 12: the CNN mis-steers and drifts 44 cm out of its lane. Watch at **~40 s**.

```bash
python run.py --track_seed 12 --web
```

Track 16: YOLO misses a red light and drives through. Watch at **~39 s**.

```bash
python run.py --track_seed 16 --web
```

Thamarassery ghat (a real road the CNN never saw): wrong turn at an S-bend. Watch at **~42 s**.

```bash
python run.py --road osm:thamarassery_ghat --web
```

Track 18: a missed speed sign (safe, but over the limit for a few seconds). Watch at **~6–8 s**.

```bash
python run.py --track_seed 18 --web
```

---

## 6. The Rerun dashboard (another viewer, with a timeline you can scrub)

Replay a recorded run (no GPU, nothing simulated):

```bash
rerun results/demo_t4.rrd
```

```bash
rerun results/demo_b500.rrd
```

Live while it drives:

```bash
python run.py --track_seed 4 --rerun_live
```

Record your own run, then replay it:

```bash
python run.py --track_seed 4 --record my_run.rrd
rerun my_run.rrd
```

---

## 7. Backup videos (if anything fails during a demo)

```bash
xdg-open results/demo_t4.mp4
```

```bash
xdg-open results/demo_b500.mp4
```

```bash
xdg-open results/driver/osm_b500_floor_it.mp4
```

---

## 8. Handy extras

Raw steering instead of the default scaled (to compare on the dashboard's turn-rate chart):

```bash
python run.py --track_seed 4 --yaw raw --web
```

Perfect sign labels instead of YOLO (shows the logic works when detection is perfect):

```bash
python run.py --track_seed 4 --gt_signs --web
```

Simulate a 200 ms Wi-Fi delay between the Pi and the laptop:

```bash
python run.py --track_seed 4 --latency_ms 200 --web
```

Simulate the battery running down:

```bash
python run.py --track_seed 4 --battery_sag --web
```

Use a different port if 8050 is busy:

```bash
python run.py --track_seed 4 --web 8051
```

(then open http://127.0.0.1:8051)

Check that everything still works (should say `passed`, with nothing failed):

```bash
python -m pytest -q tests
```

See every option:

```bash
python run.py --help
```

```bash
python scripts/drive.py --help
```

---

## If something goes wrong

| Problem | Fix |
|---|---|
| `python: command not found` or "No module named ..." | You skipped step 0. Paste the two lines from step 0 again |
| The page at 127.0.0.1:8050 doesn't load | The run hasn't started yet (wait ~10 s), or it already ended and you pressed Ctrl + C. Start it again |
| "Address already in use" | An old run is still holding the port. Press Ctrl + C in its terminal, or use `--web 8051` |
| W/S do nothing | Click on the web page (not the address bar) or on the camera window first |
| No throttle in `run.py` | Correct: `run.py` drives itself. Use `scripts/drive.py` to drive |
| The page shows an old run | Refresh the page after starting a new run |
| Camera window doesn't appear | Fine: use the web page. To hide the window on purpose, add `--headless` to `run.py` |
| Anything else during a demo | Switch to the backups: section 6 (`rerun ...rrd`) or section 7 (videos) |

More detail: `DEMO.md` (the full demo script) and `EXPLAINED.md` (how everything works).
