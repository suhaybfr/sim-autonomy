#!/usr/bin/env bash
# Re-run everything downstream of the red-light latch fixes (far-green release + debounce >= n_c), then the deliverables.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
echo "== $(date +%T) Phase 7 experiments"; rm -rf results/runs results/metrics.csv; $PY experiments.py --workers 4
echo "== $(date +%T) demo safety";         rm -rf results/demo_safety; $PY scripts/demo_safety.py --workers 4
echo "== $(date +%T) Phase 7 report";      $PY report.py
echo "== $(date +%T) OSM driver runs + slides"
mkdir -p results/driver
$PY scripts/drive.py --no_window --road osm:b500_black_forest --throttle "0:120" --csv results/driver/osm_b500_floor_it.csv --video results/driver/osm_b500_floor_it.mp4
$PY scripts/drive.py --no_window --road osm:thamarassery_ghat --throttle "0:120" --csv results/driver/osm_ghat_floor_it.csv --video results/driver/osm_ghat_floor_it.mp4
$PY scripts/osm_slide.py b500_black_forest results/driver/osm_b500_floor_it.csv
$PY scripts/osm_slide.py thamarassery_ghat results/driver/osm_ghat_floor_it.csv
echo "== $(date +%T) demo recording (track 7, default scaled)"
$PY run.py --track_seed 7 --headless --laps 1 --record results/demo_t7.rrd --video results/demo_t7.mp4 --csv results/demo_t7.csv
.venv/bin/rerun rrd verify results/demo_t7.rrd
echo "== $(date +%T) done"
