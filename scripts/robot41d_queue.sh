#!/bin/bash
# robot41d_queue.sh (from 05:20; replaces robot41c_queue.sh): z21_s1 (scratch, 40M) never learned to walk: episodes
# 84 -> 144 steps (a3s_b150, the lineage's root, walked at 10M: 943), so z21_s2 on top would be wasted. Instead, after
# z21_td, z21_s1b: scratch in a gentler env (no hidden joint give, always walking: no start / stop commands), the same
# imitation terms, 40M; then z21_s2b (20M, the terrain recipe) only if z21_s1b's episodes pass 600 steps.
# (robot41c_queue.sh, from 04:40; replaces robot41b_queue.sh while z21_s1 trains): the same header.
# z21_tc (TERRA2 + pebbles + levels) mean 88 % against z9_a5m's 76 (robot-like 77 vs 58, uneven 89 vs 30, pebbles 94 vs
# 63; flat 94, rug 90, step errors 77). Priority 1 gets more: z21_td = z21_tc + 20M on the same recipe, anchored to
# z21_tc. The scratch stage 2 shortens to 30M so all ends by ~08:50.
# robot41b_queue.sh (after robot41_queue.sh): the same header. Phase A: terrain variation with the existing floor
# model (no new code), gate-free, from z9_a5m:
#   TERRA  friction 0.3-1.5 (per env); floors: 30 % hard, else rugs from much stiffer to softer than the robot's rug;
#          on 80 % of episodes each landing spot is up to +-5 mm higher / lower and tilted up to +-3 deg (pitch / roll)
#   z21_ta  z9_a5m + RB + forward-lean hold + TERRA, anchor 2.0 (calm)
#   z21_tb  the same, anchor 0.5: more room to change how it walks
# Phase B (slender_biped/terrain.py, mjx_env bump_* / terr_*): a pebble (3 x 3 cm box) or a ridge (a cable, a rug's
# fold) under the next landing, up to 8 mm high, and difficulty levels as legged_gym's terrain curriculum (10 levels,
# up after 12 s without a fall, down at a fall; the per-landing unevenness and pebbles scale with the level; 25 % of the
# envs stay flat and even):
#   z21_tc  z9_a5m + RB + forward-lean hold + TERRA + pebbles + levels, anchor 1.0, 30M
# From scratch, with the reference imitation terms (ref_q / ref_contact / ref_swing, the in-place table c_K2ip),
# gate-free, in two stages:
#   z21_s1  40M: flat floors, the base rewards without the big landing / late-shift / scuff penalties
#   z21_s2  40M from z21_s1: the full recipe + RB + forward-lean hold + TERRA + pebbles + levels, no anchor
# ev41: the mixed-terrain test (gate-free, vx 0.02, 24 s); the score is the mean over its terrains.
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
         [ -s results/robot41/terr_$name.txt ] && return
         { echo "== nominal (n 48)"; $G --n 48 --set $NG "$@"
           echo "== soft rug (n 48)"; $G --n 48 --set $NG "$@" $E_SOFT
           echo "== robot-like: offsets + step errors 0.3 + firm uneven rug (n 128)"; $G --n 128 --set $NG "$@" $E_OFF 'step_err=[0.3,0.02,0.03]' $E_FIRMU
           echo "== step errors 0.5 / 1.1 / 1.7 deg (n 128)"; $G --n 128 --set $NG "$@" $E_ERR
           echo "== sideways shoves 0.04-0.08 m/s every 3-5 s (n 128)"; $G --n 128 --set $NG "$@" $E_LAT
         } 2>&1 | grep -vi "$FLT2" > results/robot41/terr_$name.txt; echo "$(date) evaluated $name"; }
INIT=runs/z19_f/params_0020M.pkl
A="--anchor 2.0 $AW $CALM --mirror 1.0"
E_LAT2='push_dv=[0.08,0.14] push_dur=[0.15,0.15] push_lat=1.0 push_interval_s=[3.0,5.0] push_walk=true'
ev40s() { name=$1; shift; [ -s results/robot41/shove_$name.txt ] && return
          { echo "== sideways shoves 0.08-0.14 m/s every 3-5 s (n 128)"
            scripts/gpu_python.sh scripts/gait_eval.py $name --T 24 --vx 0.02 --n 128 --falls --set $NG "$@" $E_LAT2
          } 2>&1 | grep -vi "$FLT2" > results/robot41/shove_$name.txt; echo "$(date) shove-evaluated $name"; }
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
         [ -s results/robot41/terr_$name.txt ] && return
         { echo "== nominal, hard flat (n 48)"; $G --n 48 --set $NG "$@"
           echo "== soft rug, the robot's (n 48)"; $G --n 48 --set $NG "$@" $E_SOFT
           echo "== robot-like: offsets + step errors + firm uneven rug (n 128)"; $G --n 128 --set $NG "$@" $E_OFF 'step_err=[0.3,0.02,0.03]' $E_FIRMU
           echo "== hard uneven: each landing +-6 mm, +-3.4 deg (n 128)"; $G --n 128 --set $NG "$@" $E_UNEV
           echo "== slippery: friction 0.35 (n 128)"; $G --n 128 --set $NG "$@" $E_SLIP
           echo "== step errors (n 128)"; $G --n 128 --set $NG "$@" $E_ERR
           echo "== pebbles / ridges under half the landings, up to 6 mm, hard floor (n 128)"; $G --n 128 --set $NG "$@" $E_PEB
         } 2>&1 | grep -vi "$FLT2" > results/robot41/terr_$name.txt; echo "$(date) evaluated $name"; }
# scratch: as b17 / b29 but without --init
bs() { name=$1; S=$2; extra=$3; shift 3; [ -f runs/$name/done.json ] && return; echo "$(date) start $name $S (scratch)"
       run $name $F $S "$T12 $W $LEAN $SER $HIGH2 $ATT $extra" "$@"; echo "$(date) end $name rc=$?"; }
INIT=runs/z21_tc/params.pkl
b29 z21_td 20e6 "$START $RB $FWD $TERRA2 $BUMPS $NG" land_v=-100.0 $LATE $A && ev41 z21_td
EASY='hidden_flex=[] flex_series=false cmd_zero_prob=0.0 cmd_vx=[0.015,0.04]'
bs z21_s1b 40e6 "$START $EASY $NG" --rw $STEP scuff=-20.0 foot_tilt=-10.0 ang_vel_xy=-1.0 ang_acc=-0.006 action_rate=-0.1 action_acc=-0.1 clear=-2.0 tilt_lim=-0.05 slip=-50.0 --mirror 1.0
len=$(.venv/bin/python -c "import json; L=[json.loads(l) for l in open('runs/z21_s1b/progress.jsonl')]; print(int([x for x in L if 'eval/avg_episode_length' in x][-1]['eval/avg_episode_length']))" 2>/dev/null || echo 0)
echo "$(date) z21_s1b final episode length $len"
if [ "$len" -gt 600 ]; then
  ev41 z21_s1b
  INIT=runs/z21_s1b/params.pkl
  b29 z21_s2b 20e6 "$START $RB $FWD $TERRA2 $BUMPS $NG" land_v=-100.0 $LATE --mirror 1.0 && ev41 z21_s2b
fi
echo "$(date) queue 41d done"
