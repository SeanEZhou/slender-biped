#!/bin/bash
# round 35b (2026-11-29 ~20:50): controls for round 35, whose two fine-tunes of z14_p came out worse everywhere
# (results/robot35/NOTES.md). Is it the fine-tuning itself (round 28: fine-tunes drift by themselves) or the new
# randomization?
#   z15_n   z14_p fine-tuned 20M as trained (gated, no new settings): the control
#   z15_s   z14_p + dr_flex_side [0.5, 1.5] only (gated as trained), 20M
cd "$(dirname "$0")/.."; source scripts/robot29_common.sh
F=hw_ank3_b150_m4_10dof
PAIR='turn_prob=1.0 turn_wz=[0.07,0.13] turn_ref2=true cmd_zero_prob=0.3 cmd_resample_s=[3.0,8.0] ref_yaw_weight=1.0'
NEUT='dr_flex_side=[1.0,1.0] dr_com_x=[0.0,0.0] dr_com_y=[0.0,0.0] reset_bank_prob=0.0'
BK='reset_bank="stops35" reset_bank_prob=1.0'
FLT2="$FLT\|cuda_timer"
fair() { name=$1; G='settle_gate_u=[]'
         TE="scripts/gpu_python.sh scripts/robot29/turn_eval.py $name --n 32 --vx 0 --deg 12"; O="--t1 2 --t2 12 --T 15"; OB="--t1 0.1 --t2 10 --T 13"
         { echo "== nominal"; $TE $O --set $G $NEUT
           echo "== soft right side (flex_side_scale 1, 0.5)"; $TE $O --set $G $NEUT 'flex_side_scale=[1.0,0.5]'
           echo "== soft left side (0.5, 1)"; $TE $O --set $G $NEUT 'flex_side_scale=[0.5,1.0]'
           echo "== from walk stops, soft right side"; $TE $OB --set $G $NEUT $BK 'flex_side_scale=[1.0,0.5]'
         } 2>&1 | grep -vi "$FLT2" > results/robot35/fair_$name.txt; echo "$(date) fair-evaluated $name"; }
INIT=runs/z14_p/params_0030M.pkl; b29 z15_n 20e6 "$START $PAIR" land_v=-100.0 $LATE --mirror 1.0 && fair z15_n
INIT=runs/z14_p/params_0030M.pkl; b29 z15_s 20e6 "$START $PAIR dr_flex_side=[0.5,1.5]" land_v=-100.0 $LATE --mirror 1.0 && fair z15_s
echo "$(date) queue done"
