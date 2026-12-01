#!/bin/bash
# round 35 (2026-11-29 evening): z14_p's pair turn made robust for the robot. On the robot (11-29, gate off) z14_p turns
# left from the starting stance (up to 3 x 360 deg) but right turns fall within 3-4 steps, always to the left as the
# left foot lands after the pivot, and turns started where a walk stopped fall at once (results/robot34/NOTES.md).
# Robot vs sim (same policy, same phase): the joints match within 1-3 deg; the body does not: it pitches ~12 deg at
# each lift-off (sim 3-5) and, standing on the right leg, leans 4-11 deg further left than the sim. The pose keyframes
# showed more give standing on the right (10-11 deg) than on the left (6-7). In the sim, a right side half as stiff
# (flex_side_scale [1, 0.5]) takes right turns from 100 to 75 % up and leaves left turns at 100 %, as on the robot.
# Changes (all runs from z14_p, gate-free: on the robot the gate held the robot on one foot):
#   dr_flex_side [0.5, 1.5]  each side's give k times its own factor (new: mjx_env flex_side_scale / dr_flex_side)
#   dr_com_x [-0.005, 0.02], dr_com_y [-0.008, 0.008]   centre-of-mass offsets (z14 trained with none; the robot's
#                            mass sits further forward, round 8)
#   reset_bank stops35 at 0.4   40 % of episodes start where z9_a5m stopped a walk (sim, 509 states) or from the
#                            robot's 3 walk-to-turn handovers (scripts/robot35/stop_bank.py)
#   z15_a   30M, the above
#   z15_g   25M, the above with the settle gate back on but its pitch limit relaxed to 15 deg (roll 5): the gated lane
cd "$(dirname "$0")/.."; source scripts/robot29_common.sh
F=hw_ank3_b150_m4_10dof
PAIR='turn_prob=1.0 turn_wz=[0.07,0.13] turn_ref2=true cmd_zero_prob=0.3 cmd_resample_s=[3.0,8.0] ref_yaw_weight=1.0'
ROB='dr_flex_side=[0.5,1.5] dr_com_x=[-0.005,0.02] dr_com_y=[-0.008,0.008] reset_bank="stops35" reset_bank_prob=0.4'
mkdir -p results/robot35
# ev35 <run> [gate settings]: 12 deg pair turns, gate-free unless given: as trained, a soft right / left side, starting
# right away from walk-stop states (bank, t1 0.1 s) with and without the soft right side, a forward centre of mass
ev35() { name=$1; G=${2:-$NG}; TE="scripts/gpu_python.sh scripts/robot29/turn_eval.py $name --n 32 --vx 0 --deg 12"
         O="--t1 2 --t2 12 --T 15"; OB="--t1 0.1 --t2 10 --T 13"; BK='reset_bank="stops35" reset_bank_prob=1.0'
         { echo "== nominal"; $TE $O --set "$G"
           echo "== soft right side (flex_side_scale 1, 0.5)"; $TE $O --set "$G" 'flex_side_scale=[1.0,0.5]'
           echo "== soft left side (0.5, 1)"; $TE $O --set "$G" 'flex_side_scale=[0.5,1.0]'
           echo "== from walk stops"; $TE $OB --set "$G" "$BK"
           echo "== from walk stops, soft right side"; $TE $OB --set "$G" "$BK" 'flex_side_scale=[1.0,0.5]'
           echo "== centre of mass 15 mm forward, soft right side"; $TE $O --set "$G" 'dr_com_x=[0.015,0.015]' 'flex_side_scale=[1.0,0.5]'
         } 2>&1 | grep -vi "$FLT" | grep -v "warp\|cuda_timer" > results/robot35/turn_$name.txt
         echo "$(date) evaluated $name"; }
[ -f results/robot35/turn_z14_p.txt ] || ev35 z14_p
INIT=runs/z14_p/params_0030M.pkl; b29 z15_a 30e6 "$START $PAIR $NG $ROB" land_v=-100.0 $LATE --mirror 1.0 && ev35 z15_a
GR='settle_gate_att=[0.087,0.26]'
INIT=runs/z14_p/params_0030M.pkl; b29 z15_g 25e6 "$START $PAIR $GR $ROB" land_v=-100.0 $LATE --mirror 1.0 && ev35 z15_g "$GR"
echo "$(date) queue done"
