#!/bin/bash
# Round 43: the sideways-soft tests at n 128 for the robot candidates (m4, gate-free, vx 0.02, 24 s)
cd "$(dirname "$0")/.."
FLT='warning\|^ *warnings\.\|^W[0-9]\|warp\|nanmean\|nanmedian\|nanpercentile\|return np\|cuda_timer'
RUG='rug=true rug_hard_prob=0.0 rug_k_rot=[2.5,2.5] rug_span_rot=[0.08,0.08] rug_k_z=[2000.0,2000.0] rug_span_z=[0.006,0.006] rug_recover_tau=0.03'
for r in z9_a5m z23_r0 z23_r0s1 z23_r1; do
  G="scripts/gpu_python.sh scripts/gait_eval.py $r --T 24 --vx 0.02 --n 128 --set settle_gate_u=[] model=\"hw_ank3_b150_m4_10dof\""
  { echo "== $r sideways 1/6, travel x1.75"; $G $RUG 'rug_roll_k=[0.1667,0.1667]' 'rug_roll_span=[1.75,1.75]'
    echo "== $r sideways 1/12, travel x2.5"; $G $RUG 'rug_roll_k=[0.0833,0.0833]' 'rug_roll_span=[2.5,2.5]'; } 2>&1 | grep -vi "$FLT" | grep -E "^==|^  up "
done > results/robot43/big_n128.txt
echo "$(date) big n128 done" >> results/robot43/queue.log
