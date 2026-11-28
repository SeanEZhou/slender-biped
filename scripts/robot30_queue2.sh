#!/bin/bash
# round 30 queue 2 (2026-11-28 02:10): z10_z (z0 straight onto the 1.5 kg model with the pelvis mass offset forward up
# to 2 cm) got worse in training (episodes 239 -> 173 steps; 0-6 % up against z0's 44 %). A mass curriculum instead,
# no mass offset: z0_y2c stays up 81 % on a 1.35 kg model (hw_ank3_b150_m3h_10dof), 44 % on 1.5 kg.
#   z10_c1   from z0_y2c on 1.35 kg, z0's recipe
#   z10_c2   from z10_c1 on 1.5 kg, z0's recipe
cd "$(dirname "$0")/.."; source scripts/robot29_common.sh
mkdir -p results/robot30
Z0="$LANDV ref_table=\"c_K2gr\""       # z0_y2c's sets after the shared base (runs/z0_y2c/config.json)
ev30() { name=$1; G="scripts/gpu_python.sh scripts/gait_eval.py"
         { echo "== gated"; for x in 0.015 0.025; do $G $name --n 48 --vx $x --falls; done
           echo "== gate-free"; for x in 0.015 0.025; do $G $name --n 48 --vx $x --set "$NG" --falls; done
           echo "== on the other body"; $G $name --n 48 --vx 0.02 --set "$NG" "model=\"$2\""
         } 2>&1 | grep -vi "$FLT" > results/robot30/eval_$name.txt
         echo "$(date) evaluated $name"; }
F=hw_ank3_b150_m3h_10dof; INIT=runs/z0_y2c/params_0020M.pkl
b29 z10_c1 30e6 "$Z0" land_v=-100.0 $LATE && ev30 z10_c1 hw_ank3_b150_m3_10dof
F=hw_ank3_b150_m3_10dof; INIT=runs/z10_c1/params_0030M.pkl
[ -f $INIT ] && b29 z10_c2 30e6 "$Z0" land_v=-100.0 $LATE && ev30 z10_c2 hw_ank3_b150_m2_10dof
echo "$(date) queue2 done"
