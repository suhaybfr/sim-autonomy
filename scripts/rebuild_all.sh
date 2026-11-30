#!/usr/bin/env bash
# Rebuild everything downstream of the world/camera, then run the Phase 7 experiments and the report.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
echo "== $(date +%T) OSM roads";               $PY data/osm_roads.py
echo "== $(date +%T) data generation";         $PY data/generate.py --workers 8
echo "== $(date +%T) OSM held-out split";      $PY data/generate.py --osm_only
echo "== $(date +%T) data report";             $PY scripts/phase3_data_report.py
echo "== $(date +%T) YOLO sim+real fine-tune"; $PY data/yolo_finetune_mixed.py
echo "== $(date +%T) CNN training";            $PY train.py
echo "== $(date +%T) CNN figures";             $PY scripts/phase4_report.py
echo "== $(date +%T) Phase 5 comparison";      rm -rf results/phase5/runs; $PY scripts/phase5_evidence.py; $PY scripts/phase5_figures.py
echo "== $(date +%T) Phase 7 experiments";     rm -rf results/runs results/metrics.csv; $PY experiments.py --workers 4
echo "== $(date +%T) Phase 7 report";          $PY report.py
echo "== $(date +%T) done"
