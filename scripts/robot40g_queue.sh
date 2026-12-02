#!/bin/bash
# robot40g_queue.sh (after robot40f_queue.sh, the last of round 40): the same header.
# n 512 (seed 2), robot-like / weight-shift errors (% up): z19_f 60 / 72, z9_a5m 59 / 76, z20_b 65 / 73, z20_c 62 / 76,
# z20_e 63 / 71, z20_g 62 / 71, z20_h 63 / 74, z20_j 63 / 71. Every fine-tune is up 2-5 points in the robot-like test,
# the shove runs most; z9_a5m holds the hard sideways shoves (96 %) and the weight-shift errors best. The forward-lean
# hold (z19_f) may cost sideways margin, so:
#   z20_k  from z9_a5m: RB + small shoves + a half-way forward-lean hold (tilt_lim_fwd 0.75), anchored to z9_a5m
#   z20_l  z20_c's recipe (bigger shoves, from z19_f) at seed 1: is its weight-shift result (76 %) real?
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
E_LAT2='push_dv=[0.08,0.14] push_dur=[0.15,0.15] push_lat=1.0 push_interval_s=[3.0,5.0] push_walk=true'
ev40s() { name=$1; shift; [ -s results/robot40/shove_$name.txt ] && return
          { echo "== sideways shoves 0.08-0.14 m/s every 3-5 s (n 128)"
            scripts/gpu_python.sh scripts/gait_eval.py $name --T 24 --vx 0.02 --n 128 --falls --set $NG "$@" $E_LAT2
          } 2>&1 | grep -vi "$FLT2" > results/robot40/shove_$name.txt; echo "$(date) shove-evaluated $name"; }
ERRR='step_err=[0.3,0.045,0.035]'
ev40p() { name=$1; shift; G="scripts/gpu_python.sh scripts/gait_eval.py $name --T 24 --vx 0.02 --seed 2"
          [ -s results/robot40/walkp_$name.txt ] && return
          { echo "== robot-like (n 512, seed 2)"; $G --n 512 --set $NG "$@" $E_OFF 'step_err=[0.3,0.02,0.03]' $E_FIRMU
            echo "== weight-shift errors: hip roll only, 2.3 deg std on half the steps (n 512, seed 2)"; $G --n 512 --set $NG "$@" 'step_err=[0.5,0.04,0.0]'
          } 2>&1 | grep -vi "$FLT2" > results/robot40/walkp_$name.txt; echo "$(date) precise-evaluated $name"; }
while pgrep -f "^/bin/bash scripts/robot40f_queue.sh" >/dev/null; do sleep 30; done
INIT=runs/z9_a5m/params_0020M.pkl
b29 z20_k 20e6 "$START $RB tilt_lim_fwd=0.75 $LAT" land_v=-100.0 $LATE $A && { ev40 z20_k; ev40s z20_k; ev40p z20_k; }
INIT=runs/z19_f/params_0020M.pkl
b29 z20_l 20e6 "$START $RB $FWD $LAT2" land_v=-100.0 $LATE $A --seed 1 && { ev40 z20_l; ev40s z20_l; ev40p z20_l; }
echo "$(date) queue 40g done"
