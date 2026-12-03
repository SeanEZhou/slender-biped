#!/bin/bash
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
         [ -s results/robot42/terr_$name.txt ] && return
         { echo "== nominal (n 48)"; $G --n 48 --set $NG "$@"
           echo "== soft rug (n 48)"; $G --n 48 --set $NG "$@" $E_SOFT
           echo "== robot-like: offsets + step errors 0.3 + firm uneven rug (n 128)"; $G --n 128 --set $NG "$@" $E_OFF 'step_err=[0.3,0.02,0.03]' $E_FIRMU
           echo "== step errors 0.5 / 1.1 / 1.7 deg (n 128)"; $G --n 128 --set $NG "$@" $E_ERR
           echo "== sideways shoves 0.04-0.08 m/s every 3-5 s (n 128)"; $G --n 128 --set $NG "$@" $E_LAT
         } 2>&1 | grep -vi "$FLT2" > results/robot42/terr_$name.txt; echo "$(date) evaluated $name"; }
INIT=runs/z19_f/params_0020M.pkl
A="--anchor 2.0 $AW $CALM --mirror 1.0"
E_LAT2='push_dv=[0.08,0.14] push_dur=[0.15,0.15] push_lat=1.0 push_interval_s=[3.0,5.0] push_walk=true'
ev40s() { name=$1; shift; [ -s results/robot42/shove_$name.txt ] && return
          { echo "== sideways shoves 0.08-0.14 m/s every 3-5 s (n 128)"
            scripts/gpu_python.sh scripts/gait_eval.py $name --T 24 --vx 0.02 --n 128 --falls --set $NG "$@" $E_LAT2
          } 2>&1 | grep -vi "$FLT2" > results/robot42/shove_$name.txt; echo "$(date) shove-evaluated $name"; }
ERRR='step_err=[0.3,0.045,0.035]'
TERRA='dr_friction=[0.3,1.5] rug=true rug_hard_prob=0.3 rug_k_rot=[1.5,60.0] rug_k_z=[1200.0,15000.0] rug_span_rot=[0.03,0.12] rug_span_z=[0.001,0.008] rug_h=0.005 rug_tilt=0.05 rug_uneven_prob=0.8'
E_UNEV='rug=true rug_hard_prob=1.0 rug_h=0.006 rug_tilt=0.06 rug_uneven_prob=1.0'
E_SLIP='dr_friction=[0.35,0.35]'
E_PEB='bump_prob=0.5 bump_h=0.006'
# 02:35: z21_ta (TERRA everywhere, no levels) broke normal walking: hard flat 46 % up, rug 35 %, its feet scuff (swing
# clearance p10 0 mm against z9_a5m's 19). TERRA started every env at the softest rugs / lowest friction / full
# unevenness (z9_a5m's episodes in it lasted 290 steps against 470 on flat). TERRA2: friction 0.4-1.3, rugs no softer
# than the robot's (k_rot >= 2.5, k_z >= 2000), 40 % hard floors; the per-landing unevenness and the pebbles scale with
# the level (BUMPS). z21_tc (30M, stopped at its start) restarts with TERRA2 and anchor 2.0.
TERRA2='dr_friction=[0.4,1.3] rug=true rug_hard_prob=0.4 rug_k_rot=[2.5,60.0] rug_k_z=[2000.0,15000.0] rug_span_rot=[0.03,0.10] rug_span_z=[0.001,0.006] rug_h=0.005 rug_tilt=0.05 rug_uneven_prob=1.0'
BUMPS='bump_prob=0.6 bump_h=0.008 terr_levels=10 terr_up_s=12.0 terr_flat=0.25 terr_start=3'
ev41() { name=$1; shift; G="scripts/gpu_python.sh scripts/gait_eval.py $name --T 24 --vx 0.02"
         [ -s results/robot42/terr_$name.txt ] && return
         { echo "== nominal, hard flat (n 48)"; $G --n 48 --set $NG "$@"
           echo "== soft rug, the robot's (n 48)"; $G --n 48 --set $NG "$@" $E_SOFT
           echo "== robot-like: offsets + step errors + firm uneven rug (n 128)"; $G --n 128 --set $NG "$@" $E_OFF 'step_err=[0.3,0.02,0.03]' $E_FIRMU
           echo "== hard uneven: each landing +-6 mm, +-3.4 deg (n 128)"; $G --n 128 --set $NG "$@" $E_UNEV
           echo "== slippery: friction 0.35 (n 128)"; $G --n 128 --set $NG "$@" $E_SLIP
           echo "== step errors (n 128)"; $G --n 128 --set $NG "$@" $E_ERR
           echo "== pebbles / ridges under half the landings, up to 6 mm, hard floor (n 128)"; $G --n 128 --set $NG "$@" $E_PEB
         } 2>&1 | grep -vi "$FLT2" > results/robot42/terr_$name.txt; echo "$(date) evaluated $name"; }
SOFT='rug_soft_k=0.25 rug_soft_prob=0.5 rug_soft_span=0.5 rug_patch_prob=0.6'
LV='terr_up_every=true terr_up_s=8.0 terr_down_p=0.5'
SOFT2a="$SOFT rug_soft_min=0.5 $LV"
SOFT2b="$SOFT rug_soft_min=1.0 $LV"
E_SOFTER='rug=true rug_hard_prob=0.0 rug_k_rot=[1.5,1.5] rug_span_rot=[0.10,0.10] rug_k_z=[1500.0,1500.0] rug_span_z=[0.007,0.007]'
E_SOFTEST='rug=true rug_hard_prob=0.0 rug_k_rot=[1.0,1.0] rug_span_rot=[0.12,0.12] rug_k_z=[1000.0,1000.0] rug_span_z=[0.008,0.008]'
E_EDGE='rug=true rug_hard_prob=0.0 rug_k_rot=[1.2,1.2] rug_span_rot=[0.11,0.11] rug_k_z=[1200.0,1200.0] rug_span_z=[0.0075,0.0075] rug_edge_s=5.5 rug_edge=[8.0,4000.0,0.05,0.003]'
E_PATCH='rug=true rug_hard_prob=0.3 rug_k_rot=[2.5,20.0] rug_k_z=[2000.0,8000.0] rug_span_rot=[0.05,0.10] rug_span_z=[0.003,0.006] rug_soft_k=0.4 rug_soft_prob=0.5 rug_soft_span=0.3 rug_patch_prob=0.5 rug_h=0.004 rug_tilt=0.035 rug_uneven_prob=1.0'
# ev42s: the soft tests (vx 0.02, 24 s, gate-free); ev42: ev41's seven + these four
ev42s() { name=$1; shift; G="scripts/gpu_python.sh scripts/gait_eval.py $name --T 24 --vx 0.02"
          [ -s results/robot42/softer_$name.txt ] && return
          { echo "== softer rug k_rot 1.5, k_z 1500 (n 128)"; $G --n 128 --set $NG "$@" $E_SOFTER
            echo "== softest rug k_rot 1.0, k_z 1000 (n 128)"; $G --n 128 --set $NG "$@" $E_SOFTEST
            echo "== very soft rug (1.2 / 1200), firm rug from 5.5 s (n 128)"; $G --n 128 --set $NG "$@" $E_EDGE
            echo "== patches: hard / rug / soft (to 0.4x) per landing, +-4 mm, +-2 deg (n 128)"; $G --n 128 --set $NG "$@" $E_PATCH
          } 2>&1 | grep -vi "$FLT2" > results/robot42/softer_$name.txt; echo "$(date) soft-evaluated $name"; }
# robot42d (from ~17:15, after robot42c's evaluations). The soft band made soft rugs worse (z22_e: softer 20 % vs z21_tc
# 38), and the recovering rug (rug_recover_tau, a lifted foot's rug springs back) barely changes the tests (z21_tc 44 %,
# z22_e 15 %, n 48). Last run: no band below 1.5, a rug mix leaning soft instead (z9_a5m, best on soft, trained without
# the rug model; z21_tc on 40 % hard floors and rugs 2.5-60), round 41's levels, patches, the recovering rug.
TERRA3='dr_friction=[0.4,1.3] rug=true rug_hard_prob=0.3 rug_k_rot=[1.5,30.0] rug_k_z=[1500.0,10000.0] rug_span_rot=[0.03,0.12] rug_span_z=[0.001,0.007] rug_h=0.005 rug_tilt=0.05 rug_uneven_prob=1.0'
P3='rug_patch_prob=0.3 rug_recover_tau=0.03'
while pgrep -f "^/bin/bash scripts/robot42c" >/dev/null; do sleep 20; done
INIT=runs/z9_a5m/params_0020M.pkl
b29 z22_h 25e6 "$START $RB $FWD $TERRA3 $BUMPS $P3 $NG" land_v=-100.0 $LATE $A && { ev42s z22_h; ev41 z22_h; }
echo "$(date) queue 42d done"
