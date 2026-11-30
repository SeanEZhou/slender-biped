#!/bin/bash
# round 33 (2026-11-28 ~17:00, ~75 min of GPU): the pair turn (mjx_env turn_ref2). Robot (z12_p, 16:29-16:38): left turns
# worked (the left leg stood first); right turns pivoted on the left leg too (the clock always started with the right
# foot) and swung the right foot back; after each turn the second step stepped forward (a wide turning circle); the
# robot is unsteady after a turn step, so the gate is needed. Operator: mirror the left turn for right turns; step 2
# turns the hip plate on the other leg and brings the foot back to the stance; keep turning while the button is held.
# Turn-only commands held 3-8 s (pairs of 8-15 deg repeat), 30 % standing; shell-less model m4; gated; mirror 1.
#   z13_p    from z12_p (the pivot-turn policy)
#   z13_p9   from z9_a5m (the walker)
cd "$(dirname "$0")/.."; source scripts/robot29_common.sh
F=hw_ank3_b150_m4_10dof
PAIR='turn_prob=1.0 turn_wz=[0.07,0.13] turn_ref2=true cmd_zero_prob=0.3 cmd_resample_s=[3.0,8.0]'
ev33() { name=$1; TE="scripts/gpu_python.sh scripts/robot29/turn_eval.py"; O="--vx 0 --t1 2 --t2 12 --T 15"
         { echo "== gated"; $TE $name --n 32 $O --deg 12; $TE $name --n 32 $O --deg 15
           $TE $name --n 32 $O --deg 12 --set 'dr_speed=[0.6,0.8]' 'prof_acc=[15.0,40.0,40.0]'
           echo "== gate-free"; $TE $name --n 32 $O --deg 12 --set "$NG"
         } 2>&1 | grep -vi "$FLT" > results/robot33/turn_$name.txt
         echo "$(date) evaluated $name"; }
INIT=runs/z12_p/params_0030M.pkl; b29 z13_p 30e6 "$START $PAIR" land_v=-100.0 $LATE --mirror 1.0 && ev33 z13_p
INIT=runs/z9_a5m/params_0020M.pkl; b29 z13_p9 30e6 "$START $PAIR" land_v=-100.0 $LATE --mirror 1.0 && ev33 z13_p9
echo "$(date) queue done"
