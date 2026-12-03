# Round 42: softer and patchy floors (2026-12-02 afternoon, 6 h of GPU)

## Why
On the robot (results/robot41/NOTES.md, late morning) z21_tc / z21_te walked about twice as far as z9_a5m on the hard
rug (19-26 steps against 9-14) but fell at 3-5 steps on a very soft mat: a sideways sway growing from the 2nd step.
The mat is softer than any rug z21 trained on (TERRA2: k_rot >= 2.5, k_z >= 2000). The sim agrees:

| rug | z9_a5m | z21_tc | z21_te |
|---|---|---|---|
| k_rot 1.5, k_z 1500 | 69 % | 38 % | 33 % |
| k_rot 1.0, k_z 1000 | 25 % | 10 % | 10 % |

The user's rug has patches of different softness with small height differences on top, so one foot can stand on softer
and lower ground than the other.

## What's new (mjx_env rug_soft_* / rug_patch_prob / rug_edge*)
- **The soft band, by level.** With prob rug_soft_prob a rug's stiffnesses are both the softest TERRA2 rug times
  rug_soft_k ** d, d uniform in 0..level / 9: at level 0 the robot's rug; at the top 1/4 of it (k_rot 0.6, k_z 500),
  softer than the sim's softest test and, by the robot trials, than the user's mat. Travel grows by up to rug_soft_span.
- **A new floor each episode.** brax keeps info across episodes, so until now each env kept one floor for the whole run.
- **Patches.** At each lift-off, with prob rug_patch_prob x level / 9, that foot's next floor is a fresh draw (hard, a
  rug or a soft patch): one foot on each, on top of the per-landing height and tilt (rug_h, rug_tilt).
- **rug_edge_s** (tests): from that time each landing is on a firm rug: location 1's soft-to-firm edge.
- CPU check through brax's wrappers: half the rugs from the soft band, redrawn each episode, patches under one foot.

## Runs (scripts/robot42_queue.sh; gate-free; SOFT = rug_soft_k 0.25, rug_soft_prob 0.5, rug_soft_span 0.5, patch 0.6)

| run | from | recipe |
|---|---|---|
| z22_a | z21_tc | z21_tc's recipe + SOFT, anchor 2.0, 30M |
| z22_b | z9_a5m | the same |
| z22_c | the better | seed 1 |

## Tests
ev41's seven (results/robot42/terr_*.txt) plus softer_*.txt (n 128 each): softer rug (1.5 / 1500), softest (1.0 / 1000),
very soft (1.2 / 1200) with a firm rug from 5.5 s, patches (hard / rug / soft to 0.4x per landing, +-4 mm, +-2 deg).
A winner must beat z9_a5m on the soft tests and keep z21_tc's scores elsewhere.

## Results
- **z22_a (z21_tc + SOFT, 30M) failed** (results/robot42/softer_z22_a.txt, terr_z22_a.txt):
  - soft tests: softer rug 37 % (z21_tc 38), softest 9 % (10), soft-to-firm edge 36 %, patches 85 %;
  - and it drifted elsewhere: hard flat 85 (z21_tc 94), the robot's rug 75 (90), robot-like 72 (77), step errors 59
    (77); uneven 88, slippery 91 about the same.
- **Why: the levels never climbed.** Rolling z22_a's own training env with its policy (512 → 256 envs, 22 s): levels
  mean 0.4, none above 4. Envs fall every few seconds there, and each fall cost a level, while a level needed 12 s
  without one. So the soft band stayed within ~20 % of the softest TERRA2 rug, and patches were rare. z21_tc's levels
  were as low: its gains came from the low levels' mild unevenness and pebbles.
- **More training on z21_tc drifts** (z21_td, z22_a): start from z9_a5m again.
- **From 14:55 (scripts/robot42b_queue.sh):**
  - softness grows with training time instead: rug_soft_min, the band's depth at any level. Stage 1 reaches 0.5
    (k_rot 1.25, k_z 1000), stage 2 1.0 (k_rot 0.6, k_z 500);
  - levels: up after each further 8 s without a fall, down at a fall only half the time. The same probe with these
    rules: up to level 6 in 22 s, mean 1.3;
  - z22_d (z9_a5m, stage 1, 15M) → z22_e (stage 2, 15M); then the same at seed 1 (z22_f → z22_g) if time allows.
- **z22_e (z22_d + soft band to 0.25x) is worse on soft rugs:** softer 20 %, softest 5 %, soft-to-firm edge 23 %,
  patches 77 % (z22_a: 37 / 9 / 36 / 85). Training on very soft rugs didn't teach it to walk on them. The seed-1 runs
  were dropped (robot42b stopped 16:49).
- **The sim's rug model had a flaw:** the sole hangs from the foot on the rug joints, overdamped, so a soft rug's tilt
  stayed on the sole through the swing (k_rot 0.6 with damping 0.2: 0.33 s). New rug_recover_tau: a lifted foot's rug
  returns to its rest with that time constant. It barely changes the softer-rug test (n 48, tau 0.03): z21_tc 44 %
  (38 without), z22_e 15 % (20). So it isn't why soft rugs are hard.
- **From ~17:15 (robot42c, robot42d):** the soft tests for z22_d, z21_tc and z9_a5m (n 128); then z22_h: z9_a5m + a
  rug mix leaning soft (TERRA3: 30 % hard, rugs k_rot 1.5-30, k_z 1500-10000) + pebbles + round 41's levels + patches
  (0.3) + the recovering rug, 25M.
- **z22_d (stage 1 alone) is also worse on soft:** softer 22 %, softest 7 %, edge 27 %, patches 86 %. Everything trained
  with the new floor code (z22_a, d, e) got worse on soft rugs, whatever the band's depth. Suspect: a patch switching
  a foot's floor at lift-off snapped the still-compressed sole into the new floor's range (soft to hard: rest ± 0.3 mm),
  a jolt at every such lift-off. Fixed before z22_h (with rug_recover_tau > 0): a lifted foot's rug range widens to
  where its sole is, and the sole springs back to rest during the swing.
- **The soft tests (n 128, results/robot42/softer_*.txt):**

  | run | softer 1.5 / 1500 | softest 1.0 / 1000 | very soft, firm from 5.5 s | patches |
  |---|---|---|---|---|
  | z9_a5m | **68** | **23** | **56** | 32 |
  | z21_tc | 34 | 10 | 34 | 84 |
  | z22_a | 37 | 9 | 36 | 85 |
  | z22_d | 22 | 7 | 27 | 86 |
  | z22_e | 20 | 5 | 23 | 77 |

  The edge test agrees with location 1 on the robot: z9_a5m 56 % against z21_tc 34. On patches with ±4 mm z9_a5m is weak
  (32 %), as on the uneven tests: z21_tc's gain there holds.
- **z22_h started 17:18** (25M, the jolt fix in): tests ~19:00.
- **z22_h (z9_a5m + TERRA3 + pebbles + patches + the recovering rug, 25M):** soft tests 38 / 9 / 40 / 84 (about
  z21_tc's 34 / 10 / 34 / 84); the mixed-terrain test: flat 79, rug 83, robot-like 77, uneven 90, slippery 90, step
  errors 73, pebbles 88, mean 82.9 (z21_tc 88.0, z9_a5m 75.7). No better than z21_tc, and worse on hard flat.

## Conclusions (GPU work ended 19:05)
- **Nothing this round beats z9_a5m on soft rugs or z21_tc elsewhere.** Training on rugs softer than TERRA2's made the
  soft tests worse (z22_d 22 %, z22_e 20 % on the softer rug, against z21_tc 34 and z9_a5m 68).
- **The sim agrees with the robot:** on the soft-to-firm test z9_a5m stays up 56 % against z21_tc's 34, as at location
  1; on the patchy, uneven floor it's 32 against 84, as on the hard rug.
- **Fixed in the env (on only with the new settings; old runs and tests unchanged):** levels that never climbed
  (terr_up_every, terr_down_p); one floor per env for the whole run (now redrawn each episode); a soft rug's tilt hanging
  on the sole through the swing (rug_recover_tau); a lift-off jolt when a patch switched the floor (the range widens for
  lifted feet).
- **Next:** z9_a5m trained without the rug model, on MuJoCo's soft contact (dr_floor_tc up to 0.8 s). Check which soft
  model matches the user's mat (the robot logs' pitch at mid-swing on the soft mat, as in round 36, against each model)
  before more soft-rug training. Then try z21_tc's recipe with the soft contact mixed in, rather than softer rugs.
- **For the robot:** z9_a5m on soft mats, z21_tc on the hard rug. No round 42 policy is worth a robot test.
