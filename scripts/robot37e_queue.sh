#!/bin/bash
# round 37e (2026-11-30 ~06:05): z17_wmt (MEDIUM with the floor contact narrowed) walks z9_a5m's pace but falls more
# (soft rug 52 %, soft uneven 8 %): the contact stacking wasn't it. What MEDIUM / FULL add over MILD is rug tilt
# stiffness below 4 N*m/rad; with ~1.15 kg at ~0.28 m on one foot (m g h ~3.2 N*m/rad) the sim robot can't stand on one
# foot on such a rug: those episodes are lost causes. And every fine-tune past z17_w1 drifted toward shuffling, so the
# new runs start from z9_a5m / z16_f again (15M, as z17_w1). MILD+ = stiffness >= 4 everywhere, more travel and bumps:
#   z17_wp   z9_a5m + MILD+, 15M, anchor 2.0
#   z17_tp   z16_f + MILD+, 15M (turner)
#   z17_wu0  z9_a5m + MILD's softness, FULL's unevenness (+-4 mm / 2 deg), 15M, anchor 2.0
# (z17_tm, z16_f + MEDIUM 25M, was already training: evaluated here.) Then a bigger test of the candidates.
cd "$(dirname "$0")/.."; source scripts/robot29_common.sh
F=hw_ank3_b150_m4_10dof
PAIR='turn_prob=1.0 turn_wz=[0.07,0.13] turn_ref2=true cmd_zero_prob=0.3 cmd_resample_s=[3.0,8.0] ref_yaw_weight=1.0'
eval "$(sed -n '/^MILD=/p;/^E_MILD=/p;/^E_SOFT=/p;/^E_UNEV=/p;/^E_SOFTU=/p;/^FLT2=/p;/^NG=/p' scripts/robot37_queue.sh)"
eval "$(sed -n '/^ev37w()/,/evaluated \$name"; }$/p;/^ev37t()/,/turn-evaluated \$name"; }$/p' scripts/robot37_queue.sh)"
MILDP='rug=true rug_hard_prob=0.4 rug_k_rot=[4.0,40.0] rug_span_rot=[0.03,0.08] rug_k_z=[2500.0,8000.0] rug_span_z=[0.001,0.006] rug_h=0.003 rug_tilt=0.025 rug_uneven_prob=0.5'
UNEVONLY='rug=true rug_hard_prob=0.5 rug_k_rot=[4.0,40.0] rug_span_rot=[0.02,0.06] rug_k_z=[3000.0,8000.0] rug_span_z=[0.001,0.004] rug_h=0.004 rug_tilt=0.035 rug_uneven_prob=0.6'
while pgrep -f "train.py --name z17_tm" >/dev/null; do sleep 20; done
echo "$(date) end z17_tm"; [ -f runs/z17_tm/done.json ] && ev37t z17_tm
INIT=runs/z9_a5m/params_0020M.pkl; b29 z17_wp 15e6 "$START $MILDP" land_v=-100.0 $LATE --anchor 2.0 --mirror 1.0 && ev37w z17_wp
INIT=runs/z16_f/params_0020M.pkl; b29 z17_tp 15e6 "$START $PAIR tilt_lim_fwd=1.0 $MILDP" land_v=-100.0 $LATE --mirror 1.0 && ev37t z17_tp
INIT=runs/z9_a5m/params_0020M.pkl; b29 z17_wu0 15e6 "$START $UNEVONLY" land_v=-100.0 $LATE --anchor 2.0 --mirror 1.0 && ev37w z17_wu0
echo "$(date) queue done"
