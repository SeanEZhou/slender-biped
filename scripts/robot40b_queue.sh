#!/bin/bash
# robot40b_queue.sh (after robot40_queue.sh): z19_f stays up 95 % under round 40's 0.04-0.08 m/s sideways shoves, too
# easy to tell policies apart; a harder shove test (0.08-0.14 m/s, every 3-5 s, n 128) for all of round 40.
cd "$(dirname "$0")/.."; source scripts/robot29_common.sh
F=hw_ank3_b150_m4_10dof
FLT2="$FLT\|cuda_timer\|warp"
NG='settle_gate_u=[]'
E_LAT2='push_dv=[0.08,0.14] push_dur=[0.15,0.15] push_lat=1.0 push_interval_s=[3.0,5.0] push_walk=true'
ev40s() { name=$1; shift; [ -s results/robot40/shove_$name.txt ] && return
          { echo "== sideways shoves 0.08-0.14 m/s every 3-5 s (n 128)"
            scripts/gpu_python.sh scripts/gait_eval.py $name --T 24 --vx 0.02 --n 128 --falls --set $NG "$@" $E_LAT2
          } 2>&1 | grep -vi "$FLT2" > results/robot40/shove_$name.txt; echo "$(date) shove-evaluated $name"; }
while pgrep -f "^/bin/bash scripts/robot40_queue.sh" >/dev/null; do sleep 30; done
ev40s z19_f; ev40s z9_a5m "model=\"$F\""
for r in z20_a z20_b z20_c z20_d; do [ -f runs/$r/done.json ] && ev40s $r; done
echo "$(date) queue 40b done"
