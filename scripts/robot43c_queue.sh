#!/bin/bash
# Round 43c: after robot43b, z23_r0's recipe at seed 1 (R0 was the best of the round; is its gain real?).
cd "$(dirname "$0")/.."
while ! grep -q "queue 43b done" results/robot43/queue.log; do sleep 30; done
# reuse robot43b's settings and functions without re-running its queue: take the lines up to the first run
eval "$(sed -n '/^export MODEL/,/^       } 2>&1/p' scripts/robot43b_queue.sh)"
SEED=1 tr z23_r0s1 $RUGS $LV && ev z23_r0s1
log "queue 43c done"
