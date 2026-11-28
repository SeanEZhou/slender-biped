#!/bin/bash
# round 31 queue 4 (06:45), after queue 3. z11_tM (mid-lift c_K2ipM) never fell in any test but walks at half speed;
# z11_ft (turning on top of z11_f) is the best all-rounder gate-free. Two follow-ups:
#   z11_fM    forward + start/stop on c_K2ipM from z9_a5m (no turning): does the mid lift keep its steadiness while walking?
#   z11_ftM   turning + forward on c_K2ipM from z11_tM, more forward commands (turn_prob 0.15): a faster cautious all-rounder
cd "$(dirname "$0")/.."; source scripts/robot29_common.sh
until grep -q "queue3 done" runs/robot31_queue.log; do sleep 30; done
F=hw_ank3_b150_m4_10dof
SS0='cmd_zero_prob=0.4 cmd_resample_s=[1.5,4.0]'
MID='ref_table="c_K2ipM"'
ev31() { name=$1; G="scripts/gpu_python.sh scripts/gait_eval.py"; SS="scripts/gpu_python.sh scripts/robot27_analysis/startstop.py"
         { echo "== gated"; for x in 0.015 0.025; do $G $name --n 48 --vx $x --falls; done
           $G $name --n 48 --vx 0.02 --sim loose; $SS $name --n 32
           $SS $name --n 32 --set 'dr_speed=[0.6,0.8]' 'prof_acc=[15.0,40.0,40.0]'
           echo "== gate-free"; for x in 0.015 0.025; do $G $name --n 48 --vx $x --set "$NG" --falls; done
           $G $name --n 48 --vx 0.02 --sim loose --set "$NG"; $SS $name --n 32 --set "$NG"
         } 2>&1 | grep -vi "$FLT" > results/robot31/eval_$name.txt
         echo "$(date) evaluated $name"; }
evt31() { name=$1; TE="scripts/gpu_python.sh scripts/robot29/turn_eval.py"
          { $TE $name --n 32 --deg 45; $TE $name --n 32 --deg 90; $TE $name --n 32 --deg 45 --set "$NG"
            $TE $name --n 32 --deg 45 --set 'dr_speed=[0.6,0.8]' 'prof_acc=[15.0,40.0,40.0]'; } 2>&1 | grep -vi "$FLT" > results/robot31/turn_$name.txt
          echo "$(date) turn-evaluated $name"; }
INIT=runs/z9_a5m/params_0020M.pkl; b29 z11_fM 30e6 "$START $STAG $SS0 $MID" land_v=-100.0 $LATE --anchor 1.0 --mirror 1.0 && ev31 z11_fM
INIT=runs/z11_tM/params_0030M.pkl; b29 z11_ftM 30e6 "$START $STAG $SS0 turn_prob=0.15 turn_wz=[0.25,0.8] turn_yaw=true turn_yaw_scale=0.5 $MID" land_v=-100.0 $LATE --anchor 1.0 --mirror 1.0 && ev31 z11_ftM && evt31 z11_ftM
echo "$(date) queue4 done"
