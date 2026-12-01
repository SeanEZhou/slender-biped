#!/bin/bash
# round 35, after the queue (one lane): the fair turn evaluations. turn_eval.py builds each run's env from its own
# config, so z15_*'s training randomization (per-side give, centre-of-mass offsets, 40 % bank starts) was on in
# robot35_queue.sh's ev35 tests; here it is off (NEUT), as for z14_p. Also the walk-stop starts, which ev35 passed as
# one argument (they did not run): 12 deg pair turns started right away (t1 0.1 s) from walk-stop states.
cd "$(dirname "$0")/.."
until grep -q "queue done" results/robot35/queue.log 2>/dev/null; do sleep 60; done
FLT='warning\|^ *warnings\.\|^W[0-9]\|warp\|nanmean\|nanmedian\|nanpercentile\|return np\|cuda_timer'
NEUT='dr_flex_side=[1.0,1.0] dr_com_x=[0.0,0.0] dr_com_y=[0.0,0.0] reset_bank_prob=0.0'
BK='reset_bank="stops35" reset_bank_prob=1.0'
for name in z14_p z15_a z15_g; do
  [ $name = z14_p ] || [ -f runs/$name/done.json ] || continue
  G='settle_gate_u=[]'; [ $name = z15_g ] && G='settle_gate_att=[0.087,0.26]'
  TE="scripts/gpu_python.sh scripts/robot29/turn_eval.py $name --n 32 --vx 0 --deg 12"
  O="--t1 2 --t2 12 --T 15"; OB="--t1 0.1 --t2 10 --T 13"
  { if [ $name != z14_p ]; then
      echo "== nominal"; $TE $O --set $G $NEUT
      echo "== soft right side (flex_side_scale 1, 0.5)"; $TE $O --set $G $NEUT 'flex_side_scale=[1.0,0.5]'
      echo "== soft left side (0.5, 1)"; $TE $O --set $G $NEUT 'flex_side_scale=[0.5,1.0]'
      echo "== centre of mass 15 mm forward, soft right side"; $TE $O --set $G $NEUT 'dr_com_x=[0.015,0.015]' 'flex_side_scale=[1.0,0.5]'
    fi
    echo "== from walk stops"; $TE $OB --set $G $NEUT $BK
    echo "== from walk stops, soft right side"; $TE $OB --set $G $NEUT $BK 'flex_side_scale=[1.0,0.5]'
  } 2>&1 | grep -vi "$FLT" > results/robot35/fair_$name.txt
  echo "$(date) fair-evaluated $name" >> results/robot35/queue.log
done
