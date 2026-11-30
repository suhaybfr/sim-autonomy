#!/usr/bin/env bash
# Wait until the rebuild pipeline has finished training (Phase 5 step started), then build the demo-safety list.
cd "$(dirname "$0")/.."
until grep -q "== .* Phase 5 comparison" results/rebuild_all.log; do sleep 30; done
echo "== $(date +%T) demo safety"; .venv/bin/python scripts/demo_safety.py --workers 2
echo "== $(date +%T) done"
