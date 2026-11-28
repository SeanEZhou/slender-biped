#!/bin/bash
# round 31 queue 2 (03:15): takes over from queue 1 after z11_f's training (queue 1's shell is stopped; z11_f's train.py
# finishes on its own and is evaluated here). The simulator doesn't reproduce the robot's falls (results/robot31/
# harsh.txt: 1-2 ticks more delay or slower servos; posture.txt: +-4 deg IMU pitch bias, +-1.5 cm centre of mass: start/
# stop 28-31 of 32, turns 81-100 % up, against the robot's ~50 %). So the changes go at what the robot shows: smaller
# turning steps (the operator's call) and lower lifts. New table c_K2ipL: c_K2ip (models/ref, round 27) rebuilt with
# --lift-knee 0.5 --lift-hip 0.5 --swing-h 0.02 (c_K2ip: 0.75, 0.75, 0.03): the foot lifts 20 mm instead of 30, knee
# peak 61 deg instead of 75, hip 45 instead of 59.
#   z11_t    turning from z9_t4, yaw rate <= 0.2 rad/s (heading_clip), anchor 1, mirror 1
#   z11_tL   the same on the low-lift table
#   z11_fL   forward + start/stop (as z11_f) on the low-lift table, from z9_a5m
#   z11_ft   turning on top of z11_f (or z11_fL if it was better at start/stop), low lift
#   z11_f0   z11_f without the anchor
cd "$(dirname "$0")/.."; source scripts/robot29_common.sh
F=hw_ank3_b150_m4_10dof
SS0='cmd_zero_prob=0.4 cmd_resample_s=[1.5,4.0]'
LOW='ref_table="c_K2ipL" ref_swing_h=0.015'
TURNS='turn_prob=0.3 turn_wz=[0.25,0.8] turn_yaw=true turn_yaw_scale=0.5 heading_clip=0.2'
ev31() { name=$1; G="scripts/gpu_python.sh scripts/gait_eval.py"; SS="scripts/gpu_python.sh scripts/robot27_analysis/startstop.py"
         { echo "== gated"; for x in 0.015 0.025; do $G $name --n 48 --vx $x --falls; done
           $G $name --n 48 --vx 0.02 --sim loose; $SS $name --n 32
           $SS $name --n 32 --set 'dr_speed=[0.6,0.8]' 'prof_acc=[15.0,40.0,40.0]'
           echo "== gate-free"; for x in 0.015 0.025; do $G $name --n 48 --vx $x --set "$NG" --falls; done
           $SS $name --n 32 --set "$NG"
         } 2>&1 | grep -vi "$FLT" > results/robot31/eval_$name.txt
         echo "$(date) evaluated $name"; }
evt31() { name=$1; TE="scripts/gpu_python.sh scripts/robot29/turn_eval.py"
          { $TE $name --n 32 --deg 45; $TE $name --n 32 --deg 90; $TE $name --n 32 --deg 45 --set "$NG"
            $TE $name --n 32 --deg 45 --set 'dr_speed=[0.6,0.8]' 'prof_acc=[15.0,40.0,40.0]'; } 2>&1 | grep -vi "$FLT" > results/robot31/turn_$name.txt
          echo "$(date) turn-evaluated $name"; }
L31() { b29 "$@" && ev31 $1; }
L31t() { b29 "$@" && ev31 $1 && evt31 $1; }
upend() { grep -m1 "at the end" results/robot31/eval_$1.txt 2>/dev/null | grep -o "end [0-9]*" | grep -o "[0-9]*" || echo 0; }

while pgrep -f '^scripts/../.venv/bin/python scripts/train.py --name z11_f ' >/dev/null; do sleep 20; done
[ -f runs/z11_f/done.json ] && ev31 z11_f
T4=runs/z9_t4/params_0030M.pkl
INIT=$T4; L31t z11_t 30e6 "$START $TURNS" land_v=-100.0 $LATE --anchor 1.0 --mirror 1.0
INIT=$T4; L31t z11_tL 30e6 "$START $TURNS $LOW" land_v=-100.0 $LATE --anchor 1.0 --mirror 1.0
INIT=runs/z9_a5m/params_0020M.pkl; L31 z11_fL 30e6 "$START $STAG $SS0 $LOW" land_v=-100.0 $LATE --anchor 1.0 --mirror 1.0
B=z11_f; [ "$(upend z11_fL)" -gt "$(upend z11_f)" ] && B=z11_fL
INIT=runs/$B/params_0030M.pkl; [ -f $INIT ] && L31t z11_ft 30e6 "$START $STAG $SS0 $TURNS $LOW" land_v=-100.0 $LATE --anchor 1.0 --mirror 1.0
INIT=runs/z9_a5m/params_0020M.pkl; L31 z11_f0 30e6 "$START $STAG $SS0" land_v=-100.0 $LATE --mirror 1.0
echo "$(date) queue2 done"
