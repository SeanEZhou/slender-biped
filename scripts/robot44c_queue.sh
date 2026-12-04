#!/bin/bash
# Round 44c (results/robot44/NOTES.md): anchor 0.5 (a quarter of the usual 2.0). Without the anchor the oracle fine-tune
# stopped walking (z24_or_na: up 85-94 % on the soft rugs but 4 cm in 24 s). Oracle, control, then memory (40M each).
cd "$(dirname "$0")/.."
source <(sed -n '/^export MODEL/,/^big()/p' scripts/robot44_queue.sh; sed -n '/^big()/,/log "big-tested/p' scripts/robot44_queue.sh | tail -n +2)
export ANCHOR=0.5
tr z24_or_a05 40e6 $RUGS $LV $SIDE obs_rug=true && ev z24_or_a05 && big z24_or_a05
tr z24_r1_a05 40e6 $RUGS $LV $SIDE && ev z24_r1_a05 && big z24_r1_a05
tr z24_h8_a05 40e6 $RUGS $LV $SIDE obs_hist=8 && ev z24_h8_a05 && big z24_h8_a05
log "queue 44c done"
