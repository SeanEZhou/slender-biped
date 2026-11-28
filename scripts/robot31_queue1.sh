#!/bin/bash
# round 31 (2026-11-28 02:30, 8 h of GPU): the robot without the shell (operator: forget the shell for now), about
# 1.15 kg: legs and pelvis 0.9 kg + the electronics stack 0.25 kg at its centre of mass (hw_ank3_b150_m4_10dof).
# Robot 2026-11-28 01:55-02:12 (z9_a5m, z9_t4 from the phone app; scripts/robot31/analysis in NOTES):
#   - falls while stopping (FORWARD released: the walk ramps down and the robot falls settling at the rest pose), on the
#     first steps after a start or restart, and now and then mid-walk (no timing hiccup in the logs);
#   - in-place turns: 4 of 8 reached 45 deg (4-13 s); the others fell within 1-3 steps. Every in-place step lifts the
#     foot fully (knee 66 deg) with ~15 deg of hip yaw per step: too big for turning on the spot.
# Fine-tunes on the shell-less model, gated (train gated, run either way):
#   z11_f    forward + start/stop from z9_a5m: more starts and stops (40 % zero commands, resampled every 1.5-4 s),
#            staggered starting stances; anchor 1 to z9_a5m (keep its walking), mirror 1
#   z11_t    turning from z9_t4: the yaw-rate command limited to 0.2 rad/s (heading_clip, was 0.3): two thirds of the
#            rotation per step; anchor 1, mirror 1
#   z11_f0   z11_f without the anchor (free to adapt to the lighter, lower body)
#   z11_t0   turning from z9_t4, 0.15 rad/s, 40 % turns, no anchor
#   z11_ft   turning on top of z11_f (one policy for both)
cd "$(dirname "$0")/.."; source scripts/robot29_common.sh
F=hw_ank3_b150_m4_10dof
mkdir -p results/robot31
SS0='cmd_zero_prob=0.4 cmd_resample_s=[1.5,4.0]'
ev31() { name=$1; G="scripts/gpu_python.sh scripts/gait_eval.py"; SS="scripts/gpu_python.sh scripts/robot27_analysis/startstop.py"
         { echo "== gated"; for x in 0.015 0.025; do $G $name --n 48 --vx $x --falls; done
           $G $name --n 48 --vx 0.02 --sim loose; $SS $name --n 32
           echo "== gate-free"; for x in 0.015 0.025; do $G $name --n 48 --vx $x --set "$NG" --falls; done
           $SS $name --n 32 --set "$NG"
         } 2>&1 | grep -vi "$FLT" > results/robot31/eval_$name.txt
         echo "$(date) evaluated $name"; }
evt31() { name=$1; TE="scripts/gpu_python.sh scripts/robot29/turn_eval.py"
          { $TE $name --n 32 --deg 45; $TE $name --n 32 --deg 90; $TE $name --n 32 --deg 45 --set "$NG"; } 2>&1 | grep -vi "$FLT" > results/robot31/turn_$name.txt
          echo "$(date) turn-evaluated $name"; }
L31() { b29 "$@" && ev31 $1; }
L31t() { b29 "$@" && ev31 $1 && evt31 $1; }

INIT=runs/z9_a5m/params_0020M.pkl
L31 z11_f 30e6 "$START $STAG $SS0" land_v=-100.0 $LATE --anchor 1.0 --mirror 1.0
INIT=runs/z9_t4/$(ls runs/z9_t4 | grep '^params_.*M.pkl' | sort | tail -1)
L31t z11_t 30e6 "$START $TURN turn_yaw=true turn_yaw_scale=0.5 heading_clip=0.2" land_v=-100.0 $LATE --anchor 1.0 --mirror 1.0
INIT=runs/z9_a5m/params_0020M.pkl
L31 z11_f0 30e6 "$START $STAG $SS0" land_v=-100.0 $LATE --mirror 1.0
INIT=runs/z9_t4/$(ls runs/z9_t4 | grep '^params_.*M.pkl' | sort | tail -1)
L31t z11_t0 30e6 "$START turn_prob=0.4 turn_wz=[0.25,0.8] turn_yaw=true turn_yaw_scale=0.5 heading_clip=0.15" land_v=-100.0 $LATE --mirror 1.0
INIT=runs/z11_f/params_0030M.pkl
[ -f $INIT ] && L31t z11_ft 30e6 "$START $STAG $SS0 $TURN turn_yaw=true turn_yaw_scale=0.5 heading_clip=0.2" land_v=-100.0 $LATE --anchor 1.0 --mirror 1.0
echo "$(date) queue1 done"
