#!/bin/bash
# Round 44b (results/robot44/NOTES.md): is the anchor what keeps every fine-tune at z9_a5m? The oracle and the
# control (z23_r1's recipe) again with ANCHOR=0 (mirror loss kept).
cd "$(dirname "$0")/.."
source <(sed -n '/^export MODEL/,/^big()/p' scripts/robot44_queue.sh; sed -n '/^big()/,/log "big-tested/p' scripts/robot44_queue.sh | tail -n +2)
export ANCHOR=0
tr z24_or_na 40e6 $RUGS $LV $SIDE obs_rug=true && ev z24_or_na && big z24_or_na
tr z24_r1_na 40e6 $RUGS $LV $SIDE && ev z24_r1_na && big z24_r1_na
log "queue 44b done"
