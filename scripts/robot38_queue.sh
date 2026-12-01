#!/bin/bash
# round 38 (2026-11-30 evening): z16_f (round 36) turns right for minutes on the robot (178 s / 147 steps) and left for
# 71 s, but turns started after a walk fall within 1-2 steps, outward over the stance leg (6 handovers 11-29 / 11-30;
# results/robot38/NOTES.md). Fine-tunes of z16_f with a share of episodes starting from after-walk states
# (models/bank/stops38: the robot's 6 handovers + sim walkers z9_a5m / z17_wp stopping after their last steps were
# randomly biased in hip yaw / roll / pitch, so the feet land in different places; scripts/robot38/stop_bank.py):
#   z18_a  bank at 0.3, 20M
#   z18_b  bank at 0.6, 20M
#   z18_c  bank at 0.4 + the centre of mass up to 20 mm forward (the robot leans ~4 deg further forward than the sim
#          at every stance, more after a walk), 20M
cd "$(dirname "$0")/.."; source scripts/robot29_common.sh
F=hw_ank3_b150_m4_10dof
PAIR='turn_prob=1.0 turn_wz=[0.07,0.13] turn_ref2=true cmd_zero_prob=0.3 cmd_resample_s=[3.0,8.0] ref_yaw_weight=1.0'
FLT2="$FLT\|cuda_timer\|warp"
NG='settle_gate_u=[]'
E_SOFT='rug=true rug_hard_prob=0.0 rug_k_rot=[2.5,2.5] rug_span_rot=[0.08,0.08] rug_k_z=[2000.0,2000.0] rug_span_z=[0.006,0.006]'
mkdir -p results/robot38
ev38() { name=$1; TE="scripts/gpu_python.sh scripts/robot29/turn_eval.py $name --n 64 --vx 0 --deg 12"; O="--t1 2 --t2 12 --T 15"
         OB="--t1 0.1 --t2 10 --T 13"
         { echo "== start stance"; $TE $O --set $NG
           echo "== robot after-walk states"; $TE $OB --set $NG 'reset_bank="stops38_robot"' reset_bank_prob=1.0
           echo "== robot after-walk states, centre of mass 15 mm forward"; $TE $OB --set $NG 'reset_bank="stops38_robot"' reset_bank_prob=1.0 'dr_com_x=[0.015,0.015]'
           echo "== sim walk stops, feet varied"; $TE $OB --set $NG 'reset_bank="stops38_sim"' reset_bank_prob=1.0
           echo "== start stance, soft rug"; $TE $O --set $NG $E_SOFT
         } 2>&1 | grep -vi "$FLT2" > results/robot38/turn_$name.txt; echo "$(date) evaluated $name"; }
for b in z16_f z14_p; do [ -f results/robot38/turn_$b.txt ] || ev38 $b; done
INIT=runs/z16_f/params_0020M.pkl; b29 z18_a 20e6 "$START $PAIR tilt_lim_fwd=1.0 reset_bank=\"stops38\" reset_bank_prob=0.3" land_v=-100.0 $LATE --mirror 1.0 && ev38 z18_a
INIT=runs/z16_f/params_0020M.pkl; b29 z18_b 20e6 "$START $PAIR tilt_lim_fwd=1.0 reset_bank=\"stops38\" reset_bank_prob=0.6" land_v=-100.0 $LATE --mirror 1.0 && ev38 z18_b
INIT=runs/z16_f/params_0020M.pkl; b29 z18_c 20e6 "$START $PAIR tilt_lim_fwd=1.0 reset_bank=\"stops38\" reset_bank_prob=0.4 dr_com_x=[0.0,0.02]" land_v=-100.0 $LATE --mirror 1.0 && ev38 z18_c
echo "$(date) queue done"
