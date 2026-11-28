#!/bin/bash
# round 31 queue 5 (08:45), after queue 4, the last slot before ~10:15. Longer training on the mid-lift table slows the
# walking (z11_ftM from z11_tM: 6-13 cm in 20 s), so not z11_tM2. z11_fMt: turning on top of z11_fM (the cautious forward
# walker with real steps), z11_ft's recipe (anchor 1 to z11_fM, mirror 1), as z11_ft was built on z11_f.
cd "$(dirname "$0")/.."; source scripts/robot29_common.sh
until grep -q "queue4 done" runs/robot31_queue.log; do sleep 30; done
F=hw_ank3_b150_m4_10dof
MID='ref_table="c_K2ipM"'
TURNS='turn_prob=0.3 turn_wz=[0.25,0.8] turn_yaw=true turn_yaw_scale=0.5'
ev31() { name=$1; G="scripts/gpu_python.sh scripts/gait_eval.py"; SS="scripts/gpu_python.sh scripts/robot27_analysis/startstop.py"
         { echo "== gated"; for x in 0.015 0.025; do $G $name --n 48 --vx $x --falls; done
           $G $name --n 48 --vx 0.02 --sim loose; $SS $name --n 32
           echo "== gate-free"; $G $name --n 48 --vx 0.025 --set "$NG" --falls; $SS $name --n 32 --set "$NG"
         } 2>&1 | grep -vi "$FLT" > results/robot31/eval_$name.txt
         echo "$(date) evaluated $name"; }
evt31() { name=$1; TE="scripts/gpu_python.sh scripts/robot29/turn_eval.py"
          { $TE $name --n 32 --deg 45; $TE $name --n 32 --deg 90; $TE $name --n 32 --deg 45 --set "$NG"; } 2>&1 | grep -vi "$FLT" > results/robot31/turn_$name.txt
          echo "$(date) turn-evaluated $name"; }
INIT=runs/z11_fM/params_0030M.pkl; b29 z11_fMt 30e6 "$START $STAG cmd_zero_prob=0.4 cmd_resample_s=[1.5,4.0] $TURNS $MID" land_v=-100.0 $LATE --anchor 1.0 --mirror 1.0 && ev31 z11_fMt && evt31 z11_fMt
echo "$(date) queue5 done"
