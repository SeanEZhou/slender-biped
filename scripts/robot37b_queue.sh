#!/bin/bash
# round 37b (2026-11-30 ~01:45): z17_w1 (z9_a5m + mild rugs) got far steadier on rugs and uneven floors but also more
# cautious: feet lifted 19 mm instead of 30, both feet down 80 % of the time instead of 73, 11 % less ground covered.
# On real rug pile a low foot lift catches. Can the walker keep z9_a5m's confident steps and still gain the robustness?
#   z17_wk  z9_a5m + MILD, 15M, anchor 5.0 (z9_a5m's own training strength) and clear -6.0 (3x: foot lift kept)
#   z17_wk2 z17_wk + FULL, 20M, the same anchor and clear
# Runs after round 37 (one lane).
cd "$(dirname "$0")/.."; source scripts/robot29_common.sh
F=hw_ank3_b150_m4_10dof
eval "$(sed -n '/^MILD=/p;/^FULL=/p;/^HARD=/p;/^E_MILD=/p;/^E_SOFT=/p;/^E_UNEV=/p;/^E_SOFTU=/p;/^FLT2=/p;/^NG=/p' scripts/robot37_queue.sh)"
eval "$(sed -n '/^ev37w()/,/evaluated \$name"; }$/p' scripts/robot37_queue.sh)"
while pgrep -f "^/bin/bash scripts/robot37_queue.sh" >/dev/null; do sleep 30; done
INIT=runs/z9_a5m/params_0020M.pkl; b29 z17_wk 15e6 "$START $MILD" land_v=-100.0 clear=-6.0 $LATE --anchor 5.0 --mirror 1.0 && ev37w z17_wk
INIT=runs/z17_wk/params_0015M.pkl; b29 z17_wk2 20e6 "$START $FULL" land_v=-100.0 clear=-6.0 $LATE --anchor 5.0 --mirror 1.0 && ev37w z17_wk2
echo "$(date) queue done"
