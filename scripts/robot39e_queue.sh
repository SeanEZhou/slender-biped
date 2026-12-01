#!/bin/bash
# robot39e_queue.sh (from ~06:50; replaces robot39d_queue.sh, z19_j stopped at its start): the same header as robot39_queue.sh / robot39_queue2.sh
# round 39 (2026-12-01 night, ~9 h of GPU): walking that holds 10+ steps when things are slightly off.
# On the robot (11-30 / 12-01, gate off) the walkers make the right steps but fall whenever a step lands not quite
# square: at the fatal landing the body already leans further (8 vs 5 deg on left landings), the foot lands short and
# no wider, so the centre of mass ends nearer the foot's outer edge (results/robot39/NOTES.md). Some trials walk 20-30
# steps, others fall at step 1-5.
# Training: small, realistic imperfections, most steps still normal:
#   step_err  30 % of the steps get an unseen hip roll / pitch target error (1.4 / 2.0 deg std) for that step
#   OFF       hidden zero errors on hip roll / ankle roll (common +-1.4 deg, per joint +-1.4 deg), the mass up to 12 mm
#             sideways and 0-12 mm forward, one side's give up to 40 % softer / stiffer
#   --anchor-calm (new, scripts/train.py): the anchor holding the start policy's walking fades out once the body tilts
#             past ~6 deg or rolls / pitches faster than ~0.6 rad/s, so the policy may learn its own response to a
#             lean while normal walking stays the start policy's (not over-conservative).
# Both families: z9_a5m (hard floors) and z17_wp (z9_a5m + mild rugs).
cd "$(dirname "$0")/.."; source scripts/robot29_common.sh
F=hw_ank3_b150_m4_10dof
FLT2="$FLT\|cuda_timer\|warp"
NG='settle_gate_u=[]'
MILD='rug=true rug_hard_prob=0.4 rug_k_rot=[4.0,40.0] rug_span_rot=[0.03,0.08] rug_k_z=[2500.0,8000.0] rug_span_z=[0.001,0.006] rug_h=0.003 rug_tilt=0.025 rug_uneven_prob=0.5'
OFF='hidden_off=[["knee",-0.09,0.0,0.015],["hip_pitch",0.0,0.0,0.015],["hip_roll",-0.025,0.025,0.025],["ankle_roll",-0.025,0.025,0.025]] dr_com_y=[-0.012,0.012] dr_com_x=[0.0,0.012] dr_flex_side=[0.7,1.4]'
ERR='step_err=[0.3,0.025,0.035]'
RB="$OFF $ERR"
CALM='--anchor-calm 0.10,0.05,0.6,0.6'
# the tests (vx 0.02 as on the robot, 24 s = ~20 steps, gate-free)
E_OFF='hidden_off=[["knee",-0.09,0.0,0.015],["hip_pitch",0.0,0.0,0.015],["hip_roll",-0.02,0.02,0.02],["ankle_roll",-0.02,0.02,0.02]] dr_com_y=[-0.01,0.01] dr_com_x=[0.0,0.01]'
E_ERR='step_err=[0.5,0.02,0.03]'
E_FIRMU='rug=true rug_hard_prob=0.0 rug_k_rot=[8.0,8.0] rug_span_rot=[0.05,0.05] rug_k_z=[4000.0,4000.0] rug_span_z=[0.003,0.003] rug_h=0.003 rug_tilt=0.025 rug_uneven_prob=1.0'
E_SOFT='rug=true rug_hard_prob=0.0 rug_k_rot=[2.5,2.5] rug_span_rot=[0.08,0.08] rug_k_z=[2000.0,2000.0] rug_span_z=[0.006,0.006]'
ev39() { name=$1; G="scripts/gpu_python.sh scripts/gait_eval.py $name --n 48 --T 24"
         [ -s results/robot39/walk_$name.txt ] && return
         { echo "== nominal vx 0.02"; $G --vx 0.02 --set $NG
           echo "== nominal vx 0.03"; $G --vx 0.03 --set $NG
           echo "== step errors 0.5 / 1.1 / 1.7 deg"; $G --vx 0.02 --set $NG $E_ERR
           echo "== offsets"; $G --vx 0.02 --set $NG $E_OFF
           echo "== robot-like: offsets + step errors 0.3 + firm uneven rug"; $G --vx 0.02 --set $NG $E_OFF 'step_err=[0.3,0.02,0.03]' $E_FIRMU
           echo "== soft rug"; $G --vx 0.02 --set $NG $E_SOFT
         } 2>&1 | grep -vi "$FLT2" > results/robot39/walk_$name.txt; echo "$(date) evaluated $name"; }
AW='--anchor-wz 0'
# 06:49: z19_i (harder imperfections, 30M) lost normal walking (nominal 92 %, 39 cm; soft rug 75 %) for no gain in the
# robot-like test (62 %, n 128). Harder isn't better; z19_j (the same from z17_wp) stopped. The useful recipe is z19_f's
# (z9_a5m, mild RB, FWD, calm anchor 2.0: 60 / 83 % at n 128, full stride). Until ~10:30:
#   z19_m  z17_wp with z19_f's recipe (+ its mild rugs): the z17 family's candidate
#   z19_f2 z19_f + 20M (more training at the same mild level, anchored to z9_a5m)
#   z19_s  z9_as5 with z19_f's recipe
FWD='tilt_lim_fwd=1.0'
M4='model="hw_ank3_b150_m4_10dof"'
ev39p() { name=$1; G="scripts/gpu_python.sh scripts/gait_eval.py $name --n 128 --T 24"; shift
          [ -s results/robot39/walkp_$name.txt ] && return
          { echo "== robot-like (n 128)"; $G --vx 0.02 --set $NG "$@" $E_OFF 'step_err=[0.3,0.02,0.03]' $E_FIRMU
            echo "== step errors 0.5 / 1.1 / 1.7 deg (n 128)"; $G --vx 0.02 --set $NG "$@" $E_ERR
          } 2>&1 | grep -vi "$FLT2" > results/robot39/walkp_$name.txt; echo "$(date) precise-evaluated $name"; }
A0=runs/z9_a5m/params_0020M.pkl
INIT=runs/z17_wp/params_0015M.pkl; b29 z19_m 20e6 "$START $MILD $RB $FWD" land_v=-100.0 $LATE --anchor 2.0 $AW $CALM --mirror 1.0 && { ev39 z19_m; ev39p z19_m; }
INIT=runs/z19_f/params_0020M.pkl; b29 z19_f2 20e6 "$START $RB $FWD" land_v=-100.0 $LATE --anchor 2.0 --anchor-params $A0 $AW $CALM --mirror 1.0 && { ev39 z19_f2; ev39p z19_f2; }
INIT=runs/z9_as5/params_0020M.pkl; b29 z19_s 20e6 "$START $RB $FWD" land_v=-100.0 $LATE --anchor 2.0 $AW $CALM --mirror 1.0 && { ev39 z19_s; ev39p z19_s; }
echo "$(date) queue 39e done"
