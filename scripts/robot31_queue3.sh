#!/bin/bash
# round 31 queue 3 (05:10). z11_t (yaw rate <= 0.2) turned slower without smaller steps (hip yaw still +9 deg) and no
# steadier than z9_t4; z11_tL (low-lift table c_K2ipL, lift paid from 15 mm) learned to stand: 4-8 cm walked in 20 s,
# 2-10 deg of a 45 deg turn. Dropped. Instead:
#   z11_ft   turning on top of z11_f (forward + start/stop, the loose-hip gain), z9_t4's turning settings (0.3 rad/s,
#            turn_yaw_scale 0.5), anchor 1 to z11_f, mirror 1: one policy for both
#   z11_tM   turning from z9_t4 on a mid-lift table c_K2ipM (--lift-knee 0.6 --lift-hip 0.6 --swing-h 0.025: foot lift
#            25 mm instead of 30, knee peak 66 deg instead of 75), the lift still paid at 25 mm (ref_swing_h as before)
#   z11_f0   z11_f without the anchor
#   z11_fM   forward + start/stop on c_K2ipM from z9_a5m, only if z11_tM still walks (>= 25 cm in 20 s)
cd "$(dirname "$0")/.."; source scripts/robot29_common.sh
F=hw_ank3_b150_m4_10dof
SS0='cmd_zero_prob=0.4 cmd_resample_s=[1.5,4.0]'
MID='ref_table="c_K2ipM"'
TURNS='turn_prob=0.3 turn_wz=[0.25,0.8] turn_yaw=true turn_yaw_scale=0.5'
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
L31() { b29 "$@" && ev31 $1; }
L31t() { b29 "$@" && ev31 $1 && evt31 $1; }
walked() { grep -m1 "walked" results/robot31/eval_$1.txt 2>/dev/null | grep -o "walked *[0-9.]*" | grep -o "[0-9]*" | head -1 || echo 0; }

INIT=runs/z11_f/params_0030M.pkl; L31t z11_ft 30e6 "$START $STAG $SS0 $TURNS" land_v=-100.0 $LATE --anchor 1.0 --mirror 1.0
INIT=runs/z9_t4/params_0030M.pkl; L31t z11_tM 30e6 "$START $TURNS $MID" land_v=-100.0 $LATE --anchor 1.0 --mirror 1.0
INIT=runs/z9_a5m/params_0020M.pkl; L31 z11_f0 30e6 "$START $STAG $SS0" land_v=-100.0 $LATE --mirror 1.0
[ "$(walked z11_tM)" -ge 25 ] && { INIT=runs/z9_a5m/params_0020M.pkl; L31 z11_fM 30e6 "$START $STAG $SS0 $MID" land_v=-100.0 $LATE --anchor 1.0 --mirror 1.0; }
echo "$(date) queue3 done"
