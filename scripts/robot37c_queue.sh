#!/bin/bash
# round 37c (2026-11-30 ~02:45): z17_w2 (z17_w1 + FULL rugs, anchor 1.0) shuffled: 10 mm foot lift (p10 0), both feet
# down 86 %, 23 cm walked vs z17_w1's 34, and fewer up on hard floors. The soft end of FULL (k_rot 1.5, travel 0.10 rad,
# +-4 mm / 2 deg) teaches shuffling. In between:
#   z17_wm  z17_w1 + MEDIUM (k_rot 2.5-40, travel 0.03-0.08 rad, +-3 mm / 1.4 deg; hard 40 %), 15M, anchor 2.0, clear -6
#   z17_w1b z17_w1 + MILD for 15M more, anchor 2.0: does more of the mild mix keep helping?
# Runs after round 37b (one lane).
cd "$(dirname "$0")/.."; source scripts/robot29_common.sh
F=hw_ank3_b150_m4_10dof
eval "$(sed -n '/^MILD=/p;/^FULL=/p;/^E_MILD=/p;/^E_SOFT=/p;/^E_UNEV=/p;/^E_SOFTU=/p;/^FLT2=/p;/^NG=/p' scripts/robot37_queue.sh)"
eval "$(sed -n '/^ev37w()/,/evaluated \$name"; }$/p' scripts/robot37_queue.sh)"
MEDIUM='rug=true rug_hard_prob=0.4 rug_k_rot=[2.5,40.0] rug_span_rot=[0.03,0.08] rug_k_z=[2000.0,8000.0] rug_span_z=[0.001,0.006] rug_h=0.003 rug_tilt=0.025 rug_uneven_prob=0.5'
while pgrep -f "^/bin/bash scripts/robot37(b)?_queue.sh" >/dev/null || pgrep -f "^/bin/bash scripts/robot37b_queue.sh" >/dev/null; do sleep 30; done
INIT=runs/z17_w1/params_0015M.pkl; b29 z17_wm 15e6 "$START $MEDIUM" land_v=-100.0 clear=-6.0 $LATE --anchor 2.0 --mirror 1.0 && ev37w z17_wm
INIT=runs/z17_w1/params_0015M.pkl; b29 z17_w1b 15e6 "$START $MILD" land_v=-100.0 $LATE --anchor 2.0 --mirror 1.0 && ev37w z17_w1b
echo "$(date) queue done"
