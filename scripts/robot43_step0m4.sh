#!/bin/bash
# Round 43 step 0: can z9_a5m still walk on rugs that are softer sideways (gate-free, vx 0.02, 24 s, n 48)?
cd "$(dirname "$0")/.."
FLT='warning\|^ *warnings\.\|^W[0-9]\|warp\|nanmean\|nanmedian\|nanpercentile\|return np\|cuda_timer'
NG='settle_gate_u=[]'
RUG='rug=true rug_hard_prob=0.0 rug_k_rot=[2.5,2.5] rug_span_rot=[0.08,0.08] rug_k_z=[2000.0,2000.0] rug_span_z=[0.006,0.006] rug_recover_tau=0.03'
SOFTR='rug=true rug_hard_prob=0.0 rug_k_rot=[1.5,1.5] rug_span_rot=[0.10,0.10] rug_k_z=[1500.0,1500.0] rug_span_z=[0.007,0.007] rug_recover_tau=0.03'
G="scripts/gpu_python.sh scripts/gait_eval.py z9_a5m --T 24 --vx 0.02 --n 48 --falls"; M4='model="hw_ank3_b150_m4_10dof"'
O=results/robot43/step0m4_z9_a5m.txt
{ echo "== hard flat";                                   $G --set $NG $M4
  echo "== robot's rug (2.5), sideways = forward";       $G --set $NG $M4 $RUG
  echo "== robot's rug, sideways 1/2, travel x1";        $G --set $NG $M4 $RUG 'rug_roll_k=[0.5,0.5]' 'rug_roll_span=[1.0,1.0]'
  echo "== robot's rug, sideways 1/6, travel x1.75";     $G --set $NG $M4 $RUG 'rug_roll_k=[0.1667,0.1667]' 'rug_roll_span=[1.75,1.75]'
  echo "== robot's rug, sideways 1/12, travel x2.5";     $G --set $NG $M4 $RUG 'rug_roll_k=[0.0833,0.0833]' 'rug_roll_span=[2.5,2.5]'
  echo "== softer rug (1.5), sideways 1/12, travel x2.5"; $G --set $NG $M4 $SOFTR 'rug_roll_k=[0.0833,0.0833]' 'rug_roll_span=[2.5,2.5]'
} 2>&1 | grep -vi "$FLT" > $O
echo "$(date) step0m4 done" >> results/robot43/queue.log
