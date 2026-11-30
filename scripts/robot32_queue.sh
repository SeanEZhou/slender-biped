#!/bin/bash
# round 32 (2026-11-28 ~14:30, 90 min of GPU): a separate turning policy; z9_a5m / z9_as5 keep straight walking. The
# operator: learn turning like walking, a policy on top of a reference; on one leg the hip turns the body and carries the
# other leg over; start with small turns (10-15 deg). New reference (mjx_env turn_ref, "the pivot turn"): in-place steps
# with per-leg hip-yaw offsets; at each lift-off the stance hip takes the remaining turn (<= 15 deg), turned during
# the swing so the lifted leg comes around with the pelvis; the next step unwinds the twisted leg. Turn-only commands:
# a new heading 8-15 deg away (heading_cmd: 2 x turn_wz), 30 % standing, resampled every 3-5 s; shell-less model m4.
#   z12_p    from z9_a5m, c_K2ip (z9's in-place steps), trained with the settle gate
#   z12_pM   from z9_a5m, c_K2ipM (foot lift 25 mm instead of 30, knee peak 66 deg instead of 75), trained gate-free
cd "$(dirname "$0")/.."; source scripts/robot29_common.sh
F=hw_ank3_b150_m4_10dof
PIV='turn_prob=1.0 turn_wz=[0.07,0.13] turn_ref=true cmd_zero_prob=0.3 cmd_resample_s=[3.0,5.0]'
ev32() { name=$1; TE="scripts/gpu_python.sh scripts/robot29/turn_eval.py"; O="--vx 0 --t1 2 --t2 9 --T 11"
         { echo "== gated"; $TE $name --n 32 $O --deg 12; $TE $name --n 32 $O --deg 15; $TE $name --n 32 $O --deg 30
           $TE $name --n 32 $O --deg 12 --set 'dr_speed=[0.6,0.8]' 'prof_acc=[15.0,40.0,40.0]'
           echo "== gate-free"; $TE $name --n 32 $O --deg 12 --set "$NG"; $TE $name --n 32 $O --deg 30 --set "$NG"
         } 2>&1 | grep -vi "$FLT" > results/robot32/turn_$name.txt
         echo "$(date) evaluated $name"; }
INIT=runs/z9_a5m/params_0020M.pkl; b29 z12_p 30e6 "$START $PIV" land_v=-100.0 $LATE --mirror 1.0 && ev32 z12_p
INIT=runs/z9_a5m/params_0020M.pkl; b29 z12_pM 30e6 "$START $PIV $NG ref_table=\"c_K2ipM\"" land_v=-100.0 $LATE --mirror 1.0 && ev32 z12_pM
echo "$(date) queue done"
