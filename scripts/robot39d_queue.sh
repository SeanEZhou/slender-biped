#!/bin/bash
# robot39d_queue.sh (from ~05:00; replaces robot39c_queue.sh after z19_f): the same header as robot39_queue.sh / robot39_queue2.sh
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
# 04:30: the fair baseline, z9_a5m on m4 (the shell-less model the fine-tunes train on), already reaches 62 % in the
# robot-like test and 96 % on the soft rug: most of phase 1's apparent gain was the model. z19_d (67 / 96 %) is within
# the noise of 48 robots. The mild imperfections barely shortened the training episodes (z9_a5m 490 steps, z19_* 450-
# 540), so they taught little. Now:
#   ev39p  128 robots on the two discriminating tests (robot-like, step errors), for every candidate
#   z19_k  control: z9_a5m adapted to m4 with the forward-lean term only (no imperfections)
#   z19_i  z9_a5m, harder imperfections (RB2: errors on half the steps at 2.0 / 2.9 deg, offsets +-2 deg, mass +-15 mm
#          sideways, slightly uneven hard floors) + FWD, calm anchor 1.0, 30M
#   z19_j  the same from z17_wp (its mild rugs), 30M
#   z19_d2 z19_d + 15M with larger errors
FWD='tilt_lim_fwd=1.0'
ERR3='step_err=[0.4,0.03,0.045]'
OFF2='hidden_off=[["knee",-0.09,0.0,0.015],["hip_pitch",0.0,0.0,0.015],["hip_roll",-0.035,0.035,0.035],["ankle_roll",-0.035,0.035,0.035]] dr_com_y=[-0.015,0.015] dr_com_x=[0.0,0.015] dr_flex_side=[0.6,1.6]'
UNEV='rug=true rug_hard_prob=1.0 rug_h=0.003 rug_tilt=0.025 rug_uneven_prob=0.6'
RB2="$OFF2 step_err=[0.5,0.035,0.05]"
M4='model="hw_ank3_b150_m4_10dof"'
ev39p() { name=$1; G="scripts/gpu_python.sh scripts/gait_eval.py $name --n 128 --T 24"; shift
          [ -s results/robot39/walkp_$name.txt ] && return
          { echo "== robot-like (n 128)"; $G --vx 0.02 --set $NG "$@" $E_OFF 'step_err=[0.3,0.02,0.03]' $E_FIRMU
            echo "== step errors 0.5 / 1.1 / 1.7 deg (n 128)"; $G --vx 0.02 --set $NG "$@" $E_ERR
          } 2>&1 | grep -vi "$FLT2" > results/robot39/walkp_$name.txt; echo "$(date) precise-evaluated $name"; }
while [ ! -f runs/z19_f/done.json ]; do sleep 30; done
ev39 z19_f
ev39p z9_a5m $M4; ev39p z19_d; ev39p z17_wp; ev39p z19_f; ev39p z19_e
A0=runs/z9_a5m/params_0020M.pkl
INIT=$A0; b29 z19_k 20e6 "$START $FWD" land_v=-100.0 $LATE --anchor 1.0 $AW $CALM --mirror 1.0 && { ev39 z19_k; ev39p z19_k; }
INIT=$A0; b29 z19_i 30e6 "$START $RB2 $UNEV $FWD" land_v=-100.0 $LATE --anchor 1.0 $AW $CALM --mirror 1.0 && { ev39 z19_i; ev39p z19_i; }
INIT=runs/z17_wp/params_0015M.pkl; b29 z19_j 30e6 "$START $MILD $RB2 $FWD" land_v=-100.0 $LATE --anchor 1.0 $AW $CALM --mirror 1.0 && { ev39 z19_j; ev39p z19_j; }
INIT=runs/z19_d/params_0020M.pkl; b29 z19_d2 15e6 "$START $OFF $ERR3 $FWD" land_v=-100.0 $LATE --anchor 1.0 --anchor-params $A0 $AW $CALM --mirror 1.0 && { ev39 z19_d2; ev39p z19_d2; }
echo "$(date) queue 39d done"
