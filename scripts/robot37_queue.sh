#!/bin/bash
# round 37 (2026-11-30, ~9 h of GPU overnight): walking and turning on soft rugs and slightly uneven floors.
# The robot walks well on hard floors and firm rugs but tips on soft rugs (the rug gives under the stance toe: the whole
# robot rotates 5-7 deg past what its joints say, results/robot36/NOTES.md), and a slight bump is enough to tip it.
# New in the sim (slender_biped/rug.py, mjx_env rug*): each sole on three sprung, unpowered joints (sink, pitch, roll);
# per episode a hard floor or a rug (stiffness, travel before it bottoms out), and under each foot, redrawn as it lifts
# off, the floor a little higher / lower / tilted where it lands next. The policies' inputs don't change.
# Curriculum: fine-tunes of good policies, a mild mix first, then the full range; hard floors stay in every stage so
# the walking stays confident (and the anchor loss keeps the walker's steps on z9_a5m's while it walks).
#   walker  z9_a5m -> z17_w1 (mild, 15M) -> z17_w2 (full, 20M) -> z17_w3 (harder, 15M);  z17_wd: full from z9_a5m, 30M
#           (no curriculum: the control)
#   turner  z16_f (z14_p with the forward lean held down, round 36) -> z17_t1 (mild, 15M) -> z17_t2 (full, 20M) -> z17_t3
cd "$(dirname "$0")/.."; source scripts/robot29_common.sh
F=hw_ank3_b150_m4_10dof
PAIR='turn_prob=1.0 turn_wz=[0.07,0.13] turn_ref2=true cmd_zero_prob=0.3 cmd_resample_s=[3.0,8.0] ref_yaw_weight=1.0'
MILD='rug=true rug_hard_prob=0.5 rug_k_rot=[4.0,40.0] rug_span_rot=[0.02,0.06] rug_k_z=[3000.0,8000.0] rug_span_z=[0.001,0.004] rug_h=0.002 rug_tilt=0.015 rug_uneven_prob=0.5'
FULL='rug=true rug_hard_prob=0.35 rug_k_rot=[1.5,40.0] rug_span_rot=[0.03,0.10] rug_k_z=[1500.0,8000.0] rug_span_z=[0.002,0.008] rug_h=0.004 rug_tilt=0.035 rug_uneven_prob=0.6'
HARD='rug=true rug_hard_prob=0.3 rug_k_rot=[1.2,40.0] rug_span_rot=[0.04,0.12] rug_k_z=[1200.0,8000.0] rug_span_z=[0.002,0.010] rug_h=0.006 rug_tilt=0.05 rug_uneven_prob=0.7'
FLT2="$FLT\|cuda_timer\|warp"
NG='settle_gate_u=[]'
# the test floors (fixed, gate-free)
E_MILD='rug=true rug_hard_prob=0.0 rug_k_rot=[8.0,8.0] rug_span_rot=[0.05,0.05] rug_k_z=[4000.0,4000.0] rug_span_z=[0.003,0.003]'
E_SOFT='rug=true rug_hard_prob=0.0 rug_k_rot=[2.5,2.5] rug_span_rot=[0.08,0.08] rug_k_z=[2000.0,2000.0] rug_span_z=[0.006,0.006]'
E_UNEV='rug=true rug_hard_prob=1.0 rug_h=0.004 rug_tilt=0.035 rug_uneven_prob=1.0'
E_SOFTU="$E_SOFT rug_h=0.004 rug_tilt=0.035 rug_uneven_prob=1.0"
mkdir -p results/robot37
ev37w() { name=$1; G="scripts/gpu_python.sh scripts/gait_eval.py $name --n 48"
          { for x in 0.015 0.025 0.035; do echo "== hard floor vx $x"; $G --vx $x --set $NG; done
            echo "== firm rug"; $G --vx 0.025 --set $NG $E_MILD
            echo "== soft rug"; $G --vx 0.025 --set $NG $E_SOFT
            echo "== hard floor, uneven"; $G --vx 0.025 --set $NG $E_UNEV
            echo "== soft rug, uneven"; $G --vx 0.025 --set $NG $E_SOFTU
          } 2>&1 | grep -vi "$FLT2" > results/robot37/walk_$name.txt; echo "$(date) evaluated $name"; }
ev37t() { name=$1; TE="scripts/gpu_python.sh scripts/robot29/turn_eval.py $name --n 32 --vx 0 --deg 12"; O="--t1 2 --t2 12 --T 15"
          OB="--t1 0.1 --t2 10 --T 13"; BK='reset_bank="stops35" reset_bank_prob=1.0'
          { echo "== hard floor"; $TE $O --set $NG
            echo "== firm rug"; $TE $O --set $NG $E_MILD
            echo "== soft rug"; $TE $O --set $NG $E_SOFT
            echo "== hard floor, uneven"; $TE $O --set $NG $E_UNEV
            echo "== soft rug, uneven"; $TE $O --set $NG $E_SOFTU
            echo "== from walk stops, soft rug"; $TE $OB --set $NG $BK $E_SOFT
          } 2>&1 | grep -vi "$FLT2" > results/robot37/turn_$name.txt; echo "$(date) turn-evaluated $name"; }
# wait for round 36 to finish (one lane)
while pgrep -f "^/bin/bash scripts/robot36_queue.sh" >/dev/null; do sleep 30; done
[ -f results/robot37/walk_z9_a5m.txt ] || ev37w z9_a5m
[ -f results/robot37/turn_z16_f.txt ] || ev37t z16_f
INIT=runs/z9_a5m/params_0020M.pkl; b29 z17_w1 15e6 "$START $MILD" land_v=-100.0 $LATE --anchor 2.0 --mirror 1.0 && ev37w z17_w1
INIT=runs/z16_f/params_0020M.pkl; b29 z17_t1 15e6 "$START $PAIR tilt_lim_fwd=1.0 $MILD" land_v=-100.0 $LATE --mirror 1.0 && ev37t z17_t1
INIT=runs/z17_w1/params_0015M.pkl; b29 z17_w2 20e6 "$START $FULL" land_v=-100.0 $LATE --anchor 1.0 --mirror 1.0 && ev37w z17_w2
INIT=runs/z17_t1/params_0015M.pkl; b29 z17_t2 20e6 "$START $PAIR tilt_lim_fwd=1.0 $FULL" land_v=-100.0 $LATE --mirror 1.0 && ev37t z17_t2
INIT=runs/z9_a5m/params_0020M.pkl; b29 z17_wd 30e6 "$START $FULL" land_v=-100.0 $LATE --anchor 1.0 --mirror 1.0 && ev37w z17_wd
INIT=runs/z17_w2/params_0020M.pkl; b29 z17_w3 15e6 "$START $HARD" land_v=-100.0 $LATE --anchor 0.5 --mirror 1.0 && ev37w z17_w3
INIT=runs/z17_t2/params_0020M.pkl; b29 z17_t3 15e6 "$START $PAIR tilt_lim_fwd=1.0 $HARD" land_v=-100.0 $LATE --mirror 1.0 && ev37t z17_t3
echo "$(date) queue done"
