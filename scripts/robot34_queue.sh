#!/bin/bash
# round 34 (2026-11-28 ~21:45, ~65 min of GPU): the pair turn with hip yaw back in the reference-pose reward.
# Robot (19:39-19:45): z13_p fell on every first pair. It stands duck-footed (both hip yaws +0.7 = 10 deg, hip roll
# -2 / +8 deg), the same in sim: ref_yaw_weight was 0 (hip yaw left out of ref_q), so nothing pulled the hip yaws back
# between turns, and that stance sits 3 deg further forward on the robot than in sim. The reference already carries the
# turn twist (q_ref += -tyaw_L, +tyaw_R), so ref_yaw_weight 1 tracks the +-6 deg twist in a turn and 0 between turns.
# The operator checked the reference (kinematic render, 21:30) and kept it as is. Same recipe as round 33 otherwise.
#   z14_p   from z12_p (symmetric stance, the pivot turn), 30M
#   z14_q   from z13_p (already pair-turns: does the stance come back?), 25M
cd "$(dirname "$0")/.."; source scripts/robot29_common.sh
F=hw_ank3_b150_m4_10dof
PAIR='turn_prob=1.0 turn_wz=[0.07,0.13] turn_ref2=true cmd_zero_prob=0.3 cmd_resample_s=[3.0,8.0] ref_yaw_weight=1.0'
mkdir -p results/robot34
ev34() { name=$1; TE="scripts/gpu_python.sh scripts/robot29/turn_eval.py"; O="--vx 0 --t1 2 --t2 12 --T 15"
         { echo "== standing pose"; scripts/gpu_python.sh scripts/robot34/stand_pose.py $name z12_p
           echo "== gated"; $TE $name --n 32 $O --deg 12; $TE $name --n 32 $O --deg 15
           $TE $name --n 32 $O --deg 12 --set 'dr_speed=[0.6,0.8]' 'prof_acc=[15.0,40.0,40.0]'
           echo "== gate-free"; $TE $name --n 32 $O --deg 12 --set "$NG"
         } 2>&1 | grep -vi "$FLT" | grep -v "warp" > results/robot34/turn_$name.txt
         echo "$(date) evaluated $name"; }
INIT=runs/z12_p/params_0030M.pkl; b29 z14_p 30e6 "$START $PAIR" land_v=-100.0 $LATE --mirror 1.0 && ev34 z14_p
INIT=runs/z13_p/params_0030M.pkl; b29 z14_q 25e6 "$START $PAIR" land_v=-100.0 $LATE --mirror 1.0 && ev34 z14_q
echo "$(date) queue done"
