#!/bin/bash
# Round 43 (results/robot43/NOTES.md): z9_a5m fine-tuned in its own env + rugs softer sideways (R1) or not (R0).
cd "$(dirname "$0")/.."
# step 0: train on the robot's body (m4); on z9_a5m's m2 even sideways 1/2 keeps only 42 % up (m4: 85 %)
export MODEL=hw_ank3_b150_m4_10dof
FLT='warning\|^ *warnings\.\|^W[0-9]\|warp\|nanmean\|nanmedian\|nanpercentile\|return np\|cuda_timer'
NG='settle_gate_u=[]'
S=${STEPS:-40e6}
ROLLK=${ROLLK:-[0.0833,0.5]}; ROLLS=${ROLLS:-[1.0,2.5]}
RUGS='rug=true rug_hard_prob=0.3 rug_k_rot=[1.5,30.0] rug_k_z=[1500.0,10000.0] rug_span_rot=[0.03,0.12] rug_span_z=[0.001,0.007] rug_recover_tau=0.03 rug_redraw=true'
LV='terr_levels=10 terr_up_every=true terr_up_s=8.0 terr_down_p=0.5 terr_flat=0.25 terr_start=3'
SIDE="rug_roll_lvl=true rug_roll_k=$ROLLK rug_roll_span=$ROLLS"
RUG='rug=true rug_hard_prob=0.0 rug_k_rot=[2.5,2.5] rug_span_rot=[0.08,0.08] rug_k_z=[2000.0,2000.0] rug_span_z=[0.006,0.006] rug_recover_tau=0.03'
SOFTR='rug=true rug_hard_prob=0.0 rug_k_rot=[1.5,1.5] rug_span_rot=[0.10,0.10] rug_k_z=[1500.0,1500.0] rug_span_z=[0.007,0.007] rug_recover_tau=0.03'
log() { echo "$(date) $*" >> results/robot43/queue.log; }
tr() { name=$1; shift; [ -f runs/$name/done.json ] && return 0; log "start $name $S seed ${SEED:-0}"
       python3 scripts/robot43_run.py $name $S "$@" > /dev/null; rc=$?; log "end $name rc=$rc"; return $rc; }
ev() { name=$1; O=results/robot43/eval_$name.txt; [ -s $O ] && return; G="scripts/gpu_python.sh scripts/gait_eval.py $name --T 24 --vx 0.02 --n 48 --falls"; M4='model="hw_ank3_b150_m4_10dof"'
       { echo "== hard flat"; $G --set $NG $M4
         echo "== robot's rug (2.5), sideways = forward"; $G --set $NG $M4 $RUG
         echo "== robot's rug, sideways 1/2, travel x1"; $G --set $NG $M4 $RUG 'rug_roll_k=[0.5,0.5]' 'rug_roll_span=[1.0,1.0]'
         echo "== robot's rug, sideways 1/6, travel x1.75"; $G --set $NG $M4 $RUG 'rug_roll_k=[0.1667,0.1667]' 'rug_roll_span=[1.75,1.75]'
         echo "== robot's rug, sideways 1/12, travel x2.5"; $G --set $NG $M4 $RUG 'rug_roll_k=[0.0833,0.0833]' 'rug_roll_span=[2.5,2.5]'
         echo "== softer rug (1.5), sideways 1/12, travel x2.5"; $G --set $NG $M4 $SOFTR 'rug_roll_k=[0.0833,0.0833]' 'rug_roll_span=[2.5,2.5]'
       } 2>&1 | grep -vi "$FLT" > $O; log "evaluated $name"; }
tr z23_r1 $RUGS $LV $SIDE && ev z23_r1
tr z23_r0 $RUGS $LV && ev z23_r0
SEED=1 tr z23_r1s1 $RUGS $LV $SIDE && ev z23_r1s1
SEED=1 tr z23_r0s1 $RUGS $LV && ev z23_r0s1
log "queue 43 done"
