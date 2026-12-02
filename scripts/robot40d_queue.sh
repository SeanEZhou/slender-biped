#!/bin/bash
# robot40d_queue.sh (after robot40c_queue.sh): the same header.
# z20_b (small shoves) gained in the robot-like test (68 vs z19_f's 59 %) but lost on step errors (78 vs 86); z20_c
# (bigger shoves) is no better (62 / 77). Both shove runs lose ~8 points on step errors, so that loss looks real.
#   retests at another seed (--seed 1) of z19_f / z20_b: robot-like and step errors, n 128
#   z20_g  LAT + step errors on half the steps (instead of 30 %): keep the shove gain, win back the step errors
#   z20_h  z20_b again at seed 1: is its gain the recipe or the seed?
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
ev40r() { name=$1; shift; G="scripts/gpu_python.sh scripts/gait_eval.py $name --T 24 --vx 0.02 --seed 1"
          [ -s results/robot40/walk1_$name.txt ] && return
          { echo "== robot-like (n 128, seed 1)"; $G --n 128 --set $NG "$@" $E_OFF 'step_err=[0.3,0.02,0.03]' $E_FIRMU
            echo "== step errors (n 128, seed 1)"; $G --n 128 --set $NG "$@" $E_ERR
          } 2>&1 | grep -vi "$FLT2" > results/robot40/walk1_$name.txt; echo "$(date) seed-1 evaluated $name"; }
ERR5='step_err=[0.5,0.025,0.035]'
while pgrep -f "^/bin/bash scripts/robot40c_queue.sh" >/dev/null; do sleep 30; done
ev40r z19_f; ev40r z20_b
b29 z20_g 20e6 "$START $OFF $ERR5 $FWD $LAT" land_v=-100.0 $LATE $A && { ev40 z20_g; ev40s z20_g; }
b29 z20_h 20e6 "$START $RB $FWD $LAT" land_v=-100.0 $LATE $A --seed 1 && { ev40 z20_h; ev40s z20_h; }
echo "$(date) queue 40d done"
