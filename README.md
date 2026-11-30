# sim-autonomy

A software-in-the-loop simulator and research dashboard for the vision-based differential-drive robot
(YOLO11n sign detector + multi-task road CNN + supervisory speed controller + L298N open-loop PWM).

Status: Phases 0–6 are done, Phase 7 running (simulator, camera, data + YOLO check, driver mode, HIL, real OSM roads, multi-task CNN). The one-command demo (`python run.py --track_seed 7 --yaw curv --record demo.rrd`,
then `rerun demo.rrd`) arrives with Phases 5–6. See `CLAUDE.md` for the progress checklist.

## Setup

```bash
cd sim-autonomy
uv venv --python 3.12 .venv            # the system Python is 3.14; uv fetches 3.12
VIRTUAL_ENV=.venv uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
VIRTUAL_ENV=.venv uv pip install numpy opencv-python ultralytics rerun-sdk gpiozero pandas matplotlib pytest scipy pyyaml imageio-ffmpeg
# exact versions used: requirements.lock.txt
# sign crops from the Roboflow "Self-Driving Cars" export (train -> assets/signs/train, valid+test -> assets/signs/eval)
.venv/bin/python -m sim.signs --dataset "../Self-Driving Cars.v4-version-4-prescan-640x640.yolov11"
.venv/bin/python -m pytest -q tests
.venv/bin/python scripts/phase1_evidence.py               # -> results/phase1/*.png, summary.csv
.venv/bin/python scripts/phase2_evidence.py --laps 3      # -> results/phase2/expert_seed7_eval.mp4, montages
.venv/bin/python scripts/live_view.py --yolo              # live window: camera + map, real time (keys: space +/- y g p s q)
.venv/bin/python scripts/drive.py                       # DRIVER MODE: you throttle (W/S/Space), the system caps you at signs
.venv/bin/python scripts/drive.py --road osm:b500_black_forest   # drive a real OpenStreetMap road (also osm:thamarassery_ghat)
.venv/bin/python scripts/osm_slide.py b500_black_forest results/driver/osm_b500_floor_it.csv   # real map + driven path slide
.venv/bin/python train.py                                # Phase 4 CNNs -> weights/mtcnn*.pt, results/phase4/
.venv/bin/python run.py --track_seed 7 --record demo.rrd   # closed loop (default yaw = scaled) + Rerun recording; then: rerun demo.rrd
.venv/bin/python run.py --track_seed 7 --rerun_live        # live Rerun dashboard while it drives
.venv/bin/python scripts/drive.py --record drive.rrd       # driver mode, same dashboard (--video x.mp4 for an mp4)
.venv/bin/python scripts/phase5_evidence.py              # yaw raw/scaled/curv comparison on tracks 7, 2000-2004 -> results/phase5/

## Hardware in the loop (real left motor on the Pi)

On the Pi, copy `pi/hil_server.py` next to `raspberry-pi/main.py` and run it instead of main.py:
`python hil_server.py --enc_pin 24 --slots 20` (LM393 speed sensor optional; watchdog stops the motor after 300 ms without commands).
On the laptop: `python scripts/calibrate_motor.py --pi_url http://192.168.1.22:5000 --battery_v 6.2`, then
`python scripts/drive.py --hil left --motor_calib results/hil/calib_left.json --rerun spawn`.
Test without hardware: `python pi/hil_server.py --mock --enc_pin 24 --emulate --host 127.0.0.1 --port 5055`.

Road data © OpenStreetMap contributors (ODbL).
```

## Wiring (BCM numbering): wire the real robot the same way

The simulator drives these exact pins through gpiozero's MockFactory. ENA/IN1/IN2 come from the Pi code
(`raspberry-pi/main.py`). The right-motor pins were added for the differential drive.

| L298N pin | Raspberry Pi GPIO (BCM) | Physical pin | gpiozero device | Function |
|---|---|---|---|---|
| ENA | GPIO 12 (PWM0) | 32 | `PWMOutputDevice(12)`, 100 Hz | left motor duty |
| IN1 | GPIO 17 | 11 | `OutputDevice(17)` | left direction A |
| IN2 | GPIO 27 | 13 | `OutputDevice(27)` | left direction B |
| ENB | GPIO 13 (PWM1) | 33 | `PWMOutputDevice(13)`, 100 Hz | right motor duty |
| IN3 | GPIO 22 | 15 | `OutputDevice(22)` | right direction A |
| IN4 | GPIO 23 | 16 | `OutputDevice(23)` | right direction B |

Direction: (IN_a, IN_b) = (HIGH, LOW) forward, (LOW, HIGH) reverse, (LOW, LOW) stop, with duty 0 on ENA/ENB (paper Eq. 9).
Remove the ENA/ENB jumpers on the L298N. The PWM frequency is gpiozero's default of 100 Hz, because the Pi code never sets it.
The KY-040 throttle encoder (CLK=5, DT=6) is not used by the autonomous stack.

## Speed units

Sign values are km/h-style units. `v = value * v_max / 120`, so SL30 → 0.25 m/s. This is the same scaling as the Pi's
`motor_pwm.value = speed / 120`.

## Layout

```
config.py          all fixed parameters, each tagged [PI]/[BRIEF]/[USER]/[PAPER]/[SIM]
sim/track.py       random periodic-spline tracks, curvature, errors, 0.5 cm/px texture
sim/world.py       speed/stop signs, traffic lights, stop lines
sim/robot.py       differential-drive kinematics
sim/motor.py       4xAA battery + L298N + gearmotor model
sim/expert.py      pure-pursuit expert, labels (v_nom*, kappa*, omega*), episode runner
sim/signs.py       dataset crop extraction + SignBank(split)   (train crops never reach evaluation frames)
sim/camera.py      pinhole renderer (remap ground + warpPerspective signs), auto GT labels, Photometric
sim/video.py       mp4 -> H.264 transcode
sim/overlay.py     GT/YOLO box + HUD drawing (shared by the video and the live viewer)
scripts/live_view.py  live real-time viewer of the expert drive
scripts/drive.py   driver mode (Pi-style W/S throttle, YOLO sign latch caps the speed)
control/regulatory.py  Pi sign parsing + debounce + latch (immediate | range: stop at the line, limits apply at the sign)
control/actuation.py  IK, Eq. 8 saturation, slew limiter, Eq. 9 / Pi-linear PWM maps
weights/yolo_signs.pt copy of the deployed detector (original folders untouched)
```
