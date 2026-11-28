#!/bin/bash
# round 30 queue 1 (2026-11-28): the robot weighs 1.5 kg with the electronics stack and the T1 torso (the z line trained
# on 1.2 kg). Robot logs 2026-11-28: every trial tips 8-12 deg forward at the first steps and falls forward after a
# landing; z0_y2c on the re-massed model (hw_ank3_b150_m3_10dof, scripts/make_mass_model.py) stays up 44 % against
# 96 % (results/robot30/z0_on_m3.txt). On the robot z0_y2c walks a few steps (pitch trim -1); z9_as5 / z9_a5m fall
# within seconds, so start from z0_y2c on z0's own recipe (no start/stop), on the 1.5 kg model, with the pelvis mass
# offset forward up to 2 cm (the real centre of mass is not measured):
#   z10_z    z0's recipe on the 1.5 kg model
#   z10_zm   + the mirror loss (round 29: left/right symmetry on the mean action)
# (01:18 z10_s, the same from z9_as5, stopped after 5 min: runs/z10_s_stopped)
cd "$(dirname "$0")/.."; source scripts/robot29_common.sh
F=hw_ank3_b150_m3_10dof
INIT=runs/z0_y2c/params_0020M.pkl
COM='dr_com_x=[-0.005,0.02]'
Z0="$LANDV ref_table=\"c_K2gr\""       # z0_y2c's sets after the shared base (runs/z0_y2c/config.json)
mkdir -p results/robot30
ev30() { name=$1; G="scripts/gpu_python.sh scripts/gait_eval.py"
         { echo "== gated"; for x in 0.015 0.025; do $G $name --n 48 --vx $x --falls; done
           $G $name --n 48 --vx 0.02 --set 'dr_com_x=[0.015,0.015]' --falls
           echo "== gate-free"; for x in 0.015 0.025; do $G $name --n 48 --vx $x --set "$NG" --falls; done
           $G $name --n 48 --vx 0.02 --set "$NG" 'dr_com_x=[0.015,0.015]' --falls
         } 2>&1 | grep -vi "$FLT" > results/robot30/eval_$name.txt
         echo "$(date) evaluated $name"; }
L30() { b29 "$@" && ev30 $1; }
L30 z10_z 30e6 "$Z0 $COM" land_v=-100.0 $LATE
L30 z10_zm 30e6 "$Z0 $COM" land_v=-100.0 $LATE --mirror 1.0
echo "$(date) queue1 done"
