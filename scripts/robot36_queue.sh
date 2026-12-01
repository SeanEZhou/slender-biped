#!/bin/bash
# round 36 (2026-11-29 night): z15_n (z14_p fine-tuned 20M as trained, the best in the sim) fell forward on all 9 robot
# turns, left and right, within ~1.5 gait cycles (gate off): its peak forward pitch in the first cycle was 19-25 deg vs
# z14_p's 13-16 (z14_p survived to 19). In the sim it leans 3-4 deg further forward than z14_p (peak 12 vs 8) and never
# pays for it. On the robot the body pitches 6-8 deg further forward at mid-swing than its joints say with the stance
# pad flat (the gyro confirms it; sim ~1 deg); softer hip-pitch / knee give or a softer floor don't reproduce it in the
# sim. A forward centre of mass does rank the two like the robot: at 30 mm, z15_n 75 / 69 % up, z14_p 100 / 94.
# So: keep the forward lean down (results/robot36/NOTES.md).
#   z16_f   z14_p + forward pitch counted fully in tilt_lim (tilt_lim_fwd 1.0, was 0.5), 20M
#   z16_c   the same + a forward centre of mass in training (dr_com_x [0, 0.03]), 20M
cd "$(dirname "$0")/.."; source scripts/robot29_common.sh
F=hw_ank3_b150_m4_10dof
PAIR='turn_prob=1.0 turn_wz=[0.07,0.13] turn_ref2=true cmd_zero_prob=0.3 cmd_resample_s=[3.0,8.0] ref_yaw_weight=1.0'
NEUT='dr_flex_side=[1.0,1.0] dr_com_x=[0.0,0.0] dr_com_y=[0.0,0.0] reset_bank_prob=0.0'
BK='reset_bank="stops35" reset_bank_prob=1.0'
FLT2="$FLT\|cuda_timer\|warp"
mkdir -p results/robot36 results/robot36/rec
# ev36 <run>: gate-free 12 deg pair turns: nominal, a 30 mm forward centre of mass (the robot-like stress), the same with
# a soft right side, from walk stops with it; then sim recordings for the peak pitch, nominal and at 30 mm
ev36() { name=$1; G='settle_gate_u=[]'
         TE="scripts/gpu_python.sh scripts/robot29/turn_eval.py $name --n 32 --vx 0 --deg 12"; O="--t1 2 --t2 12 --T 15"; OB="--t1 0.1 --t2 10 --T 13"
         CX='dr_com_x=[0.03,0.03]'
         { echo "== nominal"; $TE $O --set $G $NEUT
           echo "== centre of mass 30 mm forward"; $TE $O --set $G $NEUT $CX
           echo "== centre of mass 30 mm forward, soft right side"; $TE $O --set $G $NEUT $CX 'flex_side_scale=[1.0,0.5]'
           echo "== from walk stops, centre of mass 30 mm forward"; $TE $OB --set $G $NEUT $BK $CX
         } 2>&1 | grep -vi "$FLT2" > results/robot36/turn_$name.txt
         R="scripts/gpu_python.sh scripts/robot36/sim_turn_rec.py $name --vx 0 --t1 2 --t2 10 --T 12 --deg 12 --n 32"
         $R --set $G $NEUT --out results/robot36/rec/${name}_nom.npz 2>&1 | grep -i "error\|Trace"
         $R --set $G $NEUT $CX --out results/robot36/rec/${name}_cx30.npz 2>&1 | grep -i "error\|Trace"
         .venv/bin/python scripts/robot36/pitch_sum.py results/robot36/rec/${name}_*.npz 2>&1 | grep -v Warn >> results/robot36/pitch.txt
         echo "$(date) evaluated $name"; }
[ -f results/robot36/turn_z14_p.txt ] || ev36 z14_p
[ -f results/robot36/turn_z15_n.txt ] || ev36 z15_n
INIT=runs/z14_p/params_0030M.pkl; b29 z16_f 20e6 "$START $PAIR tilt_lim_fwd=1.0" land_v=-100.0 $LATE --mirror 1.0 && ev36 z16_f
INIT=runs/z14_p/params_0030M.pkl; b29 z16_c 20e6 "$START $PAIR tilt_lim_fwd=1.0 dr_com_x=[0.0,0.03]" land_v=-100.0 $LATE --mirror 1.0 && ev36 z16_c
echo "$(date) queue done"
