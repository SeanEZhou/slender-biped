#!/bin/bash
# round 37d (2026-11-30 ~05:10, rewritten): the MEDIUM and FULL rug sets made the walkers shuffle and fall more, even on
# the soft rug they contain (z17_wm: soft rug 94 -> 54 % up; z17_w2, z17_wk2 likewise); MILD helped. Per-step rewards on
# a soft rug look normal (scripts/robot37/reward_terms.py): the difference is the falls. Suspect: two softness models
# stacked. Training keeps the old floor-contact softness randomization (dr_floor_tc 0.02-0.8: up to ~5 mm of even sinking)
# on top of the rug joints; the tests use 0.02. With the rug on, the contact softness goes to 0.02-0.05 here ("T").
#   z17_wmt  z17_w1 + MEDIUM + T, 15M, anchor 2.0, clear -6   (= z17_wm with the contact softness narrowed)
#   z17_tm   z16_f + MEDIUM + T, 25M                           (turner)
#   z17_t2b  z17_t2 + MEDIUM + T, 15M                          (turner)
#   z17_ws / z17_wu  z17_w1 + FULL's softness / FULL's unevenness (+ T), 15M: which half of FULL hurts
# Runs after round 37c (one lane).
cd "$(dirname "$0")/.."; source scripts/robot29_common.sh
F=hw_ank3_b150_m4_10dof
PAIR='turn_prob=1.0 turn_wz=[0.07,0.13] turn_ref2=true cmd_zero_prob=0.3 cmd_resample_s=[3.0,8.0] ref_yaw_weight=1.0'
eval "$(sed -n '/^MILD=/p;/^E_MILD=/p;/^E_SOFT=/p;/^E_UNEV=/p;/^E_SOFTU=/p;/^FLT2=/p;/^NG=/p' scripts/robot37_queue.sh)"
eval "$(sed -n '/^MEDIUM=/p' scripts/robot37c_queue.sh)"
eval "$(sed -n '/^ev37w()/,/evaluated \$name"; }$/p;/^ev37t()/,/turn-evaluated \$name"; }$/p' scripts/robot37_queue.sh)"
T='dr_floor_tc=[0.02,0.05]'
SOFTONLY='rug=true rug_hard_prob=0.35 rug_k_rot=[1.5,40.0] rug_span_rot=[0.03,0.10] rug_k_z=[1500.0,8000.0] rug_span_z=[0.002,0.008] rug_h=0.002 rug_tilt=0.015 rug_uneven_prob=0.5'
UNEVONLY='rug=true rug_hard_prob=0.5 rug_k_rot=[4.0,40.0] rug_span_rot=[0.02,0.06] rug_k_z=[3000.0,8000.0] rug_span_z=[0.001,0.004] rug_h=0.004 rug_tilt=0.035 rug_uneven_prob=0.6'
while pgrep -f "^/bin/bash scripts/robot37[bc]?_queue.sh" >/dev/null; do sleep 30; done
INIT=runs/z17_w1/params_0015M.pkl; b29 z17_wmt 15e6 "$START $MEDIUM $T" land_v=-100.0 clear=-6.0 $LATE --anchor 2.0 --mirror 1.0 && ev37w z17_wmt
INIT=runs/z16_f/params_0020M.pkl; b29 z17_tm 25e6 "$START $PAIR tilt_lim_fwd=1.0 $MEDIUM $T" land_v=-100.0 $LATE --mirror 1.0 && ev37t z17_tm
INIT=runs/z17_t2/params_0020M.pkl; b29 z17_t2b 15e6 "$START $PAIR tilt_lim_fwd=1.0 $MEDIUM $T" land_v=-100.0 $LATE --mirror 1.0 && ev37t z17_t2b
INIT=runs/z17_w1/params_0015M.pkl; b29 z17_ws 15e6 "$START $SOFTONLY $T" land_v=-100.0 $LATE --anchor 2.0 --mirror 1.0 && ev37w z17_ws
INIT=runs/z17_w1/params_0015M.pkl; b29 z17_wu 15e6 "$START $UNEVONLY $T" land_v=-100.0 $LATE --anchor 2.0 --mirror 1.0 && ev37w z17_wu
echo "$(date) queue done"
