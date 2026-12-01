#!/bin/bash
# round 37f (2026-11-30 ~07:05): the night's candidates on a bigger sample (gait_eval n 96; turn_eval n 96 = 48 per
# direction), gate-free. Runs after round 37e.
cd "$(dirname "$0")/.."; source scripts/robot29_common.sh
eval "$(sed -n '/^E_SOFT=/p;/^E_UNEV=/p;/^E_SOFTU=/p;/^FLT2=/p;/^NG=/p' scripts/robot37_queue.sh)"
while pgrep -f "^/bin/bash scripts/robot37e_queue.sh" >/dev/null; do sleep 30; done
for w in z17_wp z9_a5m z17_wu0 z17_w1 z17_wk; do [ -f runs/$w/done.json ] || [ $w = z9_a5m ] || continue
  G="scripts/gpu_python.sh scripts/gait_eval.py $w --n 96 --vx 0.025"
  { echo "== hard floor"; $G --set $NG; echo "== soft rug"; $G --set $NG $E_SOFT
    echo "== hard floor, uneven"; $G --set $NG $E_UNEV; echo "== soft rug, uneven"; $G --set $NG $E_SOFTU
  } 2>&1 | grep -vi "$FLT2" > results/robot37/big_walk_$w.txt; echo "$(date) big-evaluated $w"; done
for t in z16_f z17_tp z17_tm z17_t2; do [ -f runs/$t/done.json ] || continue
  TE="scripts/gpu_python.sh scripts/robot29/turn_eval.py $t --n 96 --vx 0 --deg 12"; O="--t1 2 --t2 12 --T 15"
  { echo "== hard floor"; $TE $O --set $NG; echo "== soft rug"; $TE $O --set $NG $E_SOFT
    echo "== soft rug, uneven"; $TE $O --set $NG $E_SOFTU
    echo "== from walk stops, soft rug"; $TE --t1 0.1 --t2 10 --T 13 --set $NG 'reset_bank="stops35"' reset_bank_prob=1.0 $E_SOFT
  } 2>&1 | grep -vi "$FLT2" > results/robot37/big_turn_$t.txt; echo "$(date) big-evaluated $t"; done
echo "$(date) queue done"
