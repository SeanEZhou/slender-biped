#!/bin/bash
# robot40_queue.sh: round 40 (2026-12-01, ~7 h of GPU): refine z19_f (the z9 line) against its remaining falls.
# On the robot (12-01 11:36-11:46, gate off, vx 0.02) z19_f walked 22, 5, 22 and 41 (stopped, up) steps against
# z9_a5m's 16, 18, 18. Its forward falls are gone (body pitch at right landings 4.9 vs 6.8 deg); all three of its falls
# are sideways, set off within a single step: during one swing the body rolls toward the swinging foot (to 9-12 deg
# against ~3.5 normally, 20-45 deg/s), the foot lands at the usual width, the centre of mass ends ~50 mm inside it
# (normal 68) and it goes over (results/robot40/NOTES.md). The sim's robot-like test falls the same way (34 of 54
# falls sideways).
# Levers, all from z19_f with its recipe (RB + FWD) and anchored to z19_f (calm anchor 2.0: normal walking stays):
#   RELAX  ref_relax: the reference terms (ref_q, ref_contact, late_shift) fade once the body tilts past ~6 deg or
#          rotates faster than ~0.6 rad/s, so the swing foot may go wider / land sooner than the reference to catch a lean
#   LAT    small sideways shoves while walking (0.02-0.07 m/s, 70 % pure sideways, every 3-6 s): a step's lean that
#          runs further than planned; most steps stay normal
cd "$(dirname "$0")/.."; source scripts/robot29_common.sh
F=hw_ank3_b150_m4_10dof
FLT2="$FLT\|cuda_timer\|warp"
NG='settle_gate_u=[]'
OFF='hidden_off=[["knee",-0.09,0.0,0.015],["hip_pitch",0.0,0.0,0.015],["hip_roll",-0.025,0.025,0.025],["ankle_roll",-0.025,0.025,0.025]] dr_com_y=[-0.012,0.012] dr_com_x=[0.0,0.012] dr_flex_side=[0.7,1.4]'
ERR='step_err=[0.3,0.025,0.035]'
RB="$OFF $ERR"
FWD='tilt_lim_fwd=1.0'
CALM='--anchor-calm 0.10,0.05,0.6,0.6'
AW='--anchor-wz 0'
RELAX='ref_relax=[0.10,0.07,0.6,0.5]'
LAT='push_dv=[0.02,0.07] push_dur=[0.1,0.25] push_lat=0.7 push_interval_s=[3.0,6.0] push_walk=true'
LAT2='push_dv=[0.03,0.10] push_dur=[0.1,0.25] push_lat=0.7 push_interval_s=[3.0,6.0] push_walk=true'
# tests (vx 0.02 as on the robot, 24 s = ~20 steps, gate-free)
E_OFF='hidden_off=[["knee",-0.09,0.0,0.015],["hip_pitch",0.0,0.0,0.015],["hip_roll",-0.02,0.02,0.02],["ankle_roll",-0.02,0.02,0.02]] dr_com_y=[-0.01,0.01] dr_com_x=[0.0,0.01]'
E_ERR='step_err=[0.5,0.02,0.03]'
E_FIRMU='rug=true rug_hard_prob=0.0 rug_k_rot=[8.0,8.0] rug_span_rot=[0.05,0.05] rug_k_z=[4000.0,4000.0] rug_span_z=[0.003,0.003] rug_h=0.003 rug_tilt=0.025 rug_uneven_prob=1.0'
E_SOFT='rug=true rug_hard_prob=0.0 rug_k_rot=[2.5,2.5] rug_span_rot=[0.08,0.08] rug_k_z=[2000.0,2000.0] rug_span_z=[0.006,0.006]'
E_LAT='push_dv=[0.04,0.08] push_dur=[0.15,0.15] push_lat=1.0 push_interval_s=[3.0,5.0] push_walk=true'
ev40() { name=$1; shift; G="scripts/gpu_python.sh scripts/gait_eval.py $name --T 24 --vx 0.02"
         [ -s results/robot40/walk_$name.txt ] && return
         { echo "== nominal (n 48)"; $G --n 48 --set $NG "$@"
           echo "== soft rug (n 48)"; $G --n 48 --set $NG "$@" $E_SOFT
           echo "== robot-like: offsets + step errors 0.3 + firm uneven rug (n 128)"; $G --n 128 --set $NG "$@" $E_OFF 'step_err=[0.3,0.02,0.03]' $E_FIRMU
           echo "== step errors 0.5 / 1.1 / 1.7 deg (n 128)"; $G --n 128 --set $NG "$@" $E_ERR
           echo "== sideways shoves 0.04-0.08 m/s every 3-5 s (n 128)"; $G --n 128 --set $NG "$@" $E_LAT
         } 2>&1 | grep -vi "$FLT2" > results/robot40/walk_$name.txt; echo "$(date) evaluated $name"; }
INIT=runs/z19_f/params_0020M.pkl
A="--anchor 2.0 $AW $CALM --mirror 1.0"
ev40 z19_f
ev40 z9_a5m "model=\"$F\""
b29 z20_a 20e6 "$START $RB $FWD $RELAX" land_v=-100.0 $LATE $A && ev40 z20_a
b29 z20_b 20e6 "$START $RB $FWD $LAT" land_v=-100.0 $LATE $A && ev40 z20_b
b29 z20_c 20e6 "$START $RB $FWD $RELAX $LAT" land_v=-100.0 $LATE $A && ev40 z20_c
b29 z20_d 20e6 "$START $RB $FWD $RELAX $LAT2" land_v=-100.0 $LATE $A && ev40 z20_d
echo "$(date) queue 40 done"
