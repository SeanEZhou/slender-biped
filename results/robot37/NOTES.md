# Round 37: soft rugs and slightly uneven floors (2026-11-30, overnight, ~9 h of GPU)

**The goal (the operator):**
- Every floor in the house is rug, of varying softness. The robot does well on hard floors and firm rugs, but fails on
  soft rugs, and a slight unevenness tips it.
- Train walking and turning to cope with that: careful when it starts to tip, confident otherwise. No rough terrain
  (that would need vision), only what the IMU can handle.
- Start from good policies, with a curriculum mixing easy hard floors and hard soft rugs.

## The sim's new floor (slender_biped/rug.py; mjx_env `rug*`)
**Why it was needed.** On the soft rug the stance toe sinks, and the whole robot tips 5-7° past what its joints say
(round 36). MuJoCo's soft contact only sinks the pad evenly (results/robot36/NOTES.md, "The rug").

**What it is.** Each foot's sole primitives are now on their own body at the sole centre, with three unpowered joints:
sink (slide z), pitch and roll. The environment sets their spring each step:

| setting | what it does |
|---|---|
| `rug_hard_prob` | the share of episodes on a hard floor: the joints locked within `rug_lock` (0.3 mm / 0.17°) of their rest |
| `rug_k_rot`, `rug_k_z` | on a rug: the stiffness (log-uniform, N·m/rad and N/m) |
| `rug_span_rot`, `rug_span_z` | the travel before the rug bottoms out on its backing (uniform) |
| `rug_h`, `rug_tilt` | the rest, redrawn under each foot as it lifts off: within ±`rug_h` and ±`rug_tilt`, in episodes drawn with prob `rug_uneven_prob`. The floor is a little higher, lower or tilted where that foot lands next. |

The policies' inputs and the robot runner don't change. Episodes start on a flat spot.

**Checks:**
- With the rug model locked hard, z9_a5m walks as on the plain floor: 94 % up, 39 cm vs 94 %, 36 cm. Before the rug
  joints' limits were given the floor contact's stiffness (solref 0.004), it walked 45 cm.
- turn_eval without the rug gives the old numbers (57.6-57.8° vs 58.6°, run-to-run noise).
- The joints are now read by address (env.qj / env.vj, env.qa / env.va). The plain model still uses the old slices.
  turn_eval, gait_eval, startstop and robot36/sim_turn_rec use the helpers.

**Calibration (z14_p, pair turns, rug at the sole centre; phasic give / % up L R):**

| rug | result |
|---|---|
| k 2 N·m/rad, no travel limit | 5.1° / 6 25: the robot-like give, but it falls |
| k 4 | 0.5° / 94 100 |
| k 8 | -0.1° / 100 100 |
| k 2, travel 0.06 rad | 94 94 |
| k 2, travel 0.10 rad | 62 38 |
| k 3, travel 0.10 rad | 94 88 |

On these rugs z15_n is not worse than z14_p (100 / 100 at k 2, travel 0.06), unlike on the robot. A real rug lets
the robot tip over the toe (rotation about the toe edge, not the sole centre), so the model is a range to train over,
not a fit.

## The runs (scripts/robot37_queue.sh)
**Training floors:**

| set | hard floors | rug k_rot | rug travel | unevenness |
|---|---|---|---|---|
| MILD | 50 % | 4-40 | 0.02-0.06 rad | ±2 mm, ±0.9°, in half the episodes |
| FULL | 35 % | 1.5-40 | 0.03-0.10 rad | ±4 mm, ±2°, in 60 % |
| HARD | 30 % | 1.2-40 | 0.04-0.12 rad | ±6 mm, ±2.9°, in 70 % |

**Walking policies** (the anchor loss holds the walking steps near z9_a5m's; it eases with each stage):

| run | from | floors | length | anchor |
|---|---|---|---|---|
| z17_w1 | z9_a5m | MILD | 15M | 2.0 |
| z17_w2 | z17_w1 | FULL | 20M | 1.0 |
| z17_w3 | z17_w2 | HARD | 15M | 0.5 |
| z17_wd | z9_a5m | FULL | 30M | 1.0 (no curriculum: the control) |

**Turning policies** (from z16_f, keeping `tilt_lim_fwd` 1.0):

| run | from | floors | length |
|---|---|---|---|
| z17_t1 | z16_f | MILD | 15M |
| z17_t2 | z17_t1 | FULL | 20M |
| z17_t3 | z17_t2 | HARD | 15M |

**Tests** (gate-free):

| test | settings |
|---|---|
| hard floor | the plain model; walkers at 3 speeds, for "still confident" |
| firm rug | k 8, travel 0.05 rad, k_z 4000, 3 mm |
| soft rug | k 2.5, travel 0.08 rad, k_z 2000, 6 mm |
| hard floor, uneven | ±4 mm / ±2° |
| soft rug, uneven | the soft rug with ±4 mm / ±2° |
| from walk stops, soft rug | turners only |

z9_a5m on the soft uneven rug (8 robots): **0 % up**, falling within about 4 steps.

## Results
**The starting policies** (results/robot37/walk_z9_a5m.txt, turn_z16_f.txt). They match the operator's experience:
fine on hard floors and firm rugs, unreliable on soft rugs and slight unevenness.

| floor | z9_a5m walking, % up (walked cm) | z16_f turning, % up L / R |
|---|---|---|
| hard, 0.015 / 0.025 / 0.035 m/s | 96 / 96 / 94 (34 / 38 / 40) | 100 / 94 |
| firm rug | 94 (48) | 100 / 100 |
| soft rug | **50** (48) | 81 / 88 |
| hard, uneven | **48** (37) | 100 / 100 |
| soft rug, uneven | **4** (49) | **50 / 56** |
| from walk stops, soft rug | - | 81 / 100 |

The walker covers more ground on the rugs (48 cm vs 38) in the 20 s.

**z17_w1** (z9_a5m + MILD, 15M; anchor 2.0; 17k steps/s, about 15 min). % up, walked cm:

| floor | z9_a5m | z17_w1 |
|---|---|---|
| hard 0.015 / 0.025 / 0.035 | 96 / 96 / 94 (34 / 38 / 40) | **100 / 100 / 100** (31 / 34 / 36) |
| firm rug | 94 (48) | **100** (37) |
| soft rug | 50 (48) | **94** (38) |
| hard, uneven | 48 (37) | **94** (33) |
| soft rug, uneven | 4 (49) | **62** (38) |

**It got more cautious too** (hard floor, 0.025 m/s):

| | z9_a5m | z17_w1 |
|---|---|---|
| foot clearance p50 | 30 mm | **19 mm** (p10 22 → 12) |
| both feet down | 73 % of the time | 80 % |
| jolt after touchdown p50 | 15 | 27 |
| mid-swing wobble | 6.1 | 10.6 |
| ground covered | | -11 % |

The lower foot lift is a risk on real rug pile (toe catching), so watch for it on the robot.

**z17_t1** (z16_f + MILD, 15M). Turning: % up L / R and held turn rate (°/s):

| floor | z16_f | z17_t1 |
|---|---|---|
| hard | 100 / 94 · 5.1 / 3.9 | 100 / 100 · 4.4 / 4.5 |
| firm rug | 100 / 100 | 100 / 94 |
| soft rug | 81 / 88 | **75 / 62** |
| hard, uneven | 100 / 100 | 100 / 94 |
| soft rug, uneven | 50 / 56 | **31 / 25** |
| from walk stops, soft rug | 81 / 100 | 81 / 81 |

Worse on soft rugs, the turns more even left / right. The mild set has no soft rugs (k_rot ≥ 4, travel ≤ 0.06 rad),
so the soft tests are outside it. With 16 robots per direction, one robot is 6 %. The full range (z17_t2) is the test.

**z17_w2** (z17_w1 + FULL, 20M, anchor 1.0) shuffled. % up (walked cm):

| floor | z17_w1 | z17_w2 |
|---|---|---|
| hard 0.015 / 0.025 / 0.035 | 100 / 100 / 100 (31 / 34 / 36) | 94 / **90 / 81** (20 / 23 / 30) |
| firm rug | 100 | 94 |
| soft rug | 94 | **67** |
| hard, uneven | 94 | 94 |
| soft rug, uneven | 62 | 54 |

On a hard floor at 0.025 m/s: foot clearance p50 10 mm (p10 0: feet dragging), both feet down 86 % of the time.
The soft end of FULL (k_rot 1.5, travel 0.10 rad, ±4 mm / 2°), with the anchor eased to 1.0, taught it to shuffle.

**Changes to the queue (02:45):**
- **Skipped:** z17_wd (FULL from z9_a5m, 30M) and z17_w3 (HARD from z17_w2). z17_t3 is on hold until z17_t2's
  results. Each has a `done.json` saying so.
- **Queued after round 37** (scripts/robot37b_queue.sh): z17_wk (z9_a5m + MILD, anchor 5.0 and clear -6.0, which keep
  the steps and the foot lift), then z17_wk2 (the same + FULL).
- **Then** (scripts/robot37c_queue.sh): z17_wm (z17_w1 + MEDIUM: k_rot 2.5-40, travel 0.03-0.08 rad, ±3 mm / 1.4°,
  hard 40 %; anchor 2.0, clear -6.0) and z17_w1b (z17_w1 + 15M more MILD).

**z17_t2** (z17_t1 + FULL, 20M). % up L / R:

| floor | z16_f | z17_t1 | z17_t2 |
|---|---|---|---|
| hard | 100 / 94 | 100 / 100 | 94 / 100 |
| firm rug | 100 / 100 | 100 / 94 | 100 / **69** |
| soft rug | 81 / 88 | 75 / 62 | 81 / 69 |
| hard, uneven | 100 / 100 | 100 / 94 | 88 / 100 |
| soft rug, uneven | 50 / 56 | 31 / 25 | **69 / 62** |
| walk stops, soft rug | 81 / 100 | 81 / 81 | 81 / 81 |

Turn rates are 3.8-5.6°/s throughout. Mixed: better on the soft uneven rug, worse on right turns on rugs. These
differences are near the noise of 16 robots per direction.

**Changes to the queue (03:25):** z17_t3 is dropped. Queued instead (scripts/robot37d_queue.sh, after 37c):
- z17_tm: z16_f + MEDIUM, 25M.
- z17_t2b: z17_t2 + MEDIUM, 15M.
- A bigger test of the candidates follows.

**z17_wk** (z9_a5m + MILD, 15M, anchor 5.0, clear -6.0). % up (walked cm):

| floor | z9_a5m | z17_w1 | z17_wk |
|---|---|---|---|
| hard 0.015 / 0.025 / 0.035 | 96 / 96 / 94 (34 / 38 / 40) | 100 / 100 / 100 (31 / 34 / 36) | 100 / 100 / 98 (**37 / 39 / 41**) |
| firm rug | 94 (48) | 100 (37) | 100 (44) |
| soft rug | 50 | 94 | 83 |
| hard, uneven | 48 | 94 | 83 |
| soft rug, uneven | 4 | 62 | 46 |

Gait on a hard floor at 0.025 m/s:

| | z9_a5m | z17_w1 | z17_wk |
|---|---|---|---|
| clearance p50 (p10) | 30 (22) mm | 19 (12) mm | 21 (14) mm |
| both feet down | 73 % | 80 % | 78 % |
| jolt after touchdown p50 | 15 | 27 | 24 |

The stronger anchor keeps the pace: z17_wk walks as far as z9_a5m on the hard floor. It keeps only some of the
robustness, and the foot lift still drops even with clear tripled. Lifting less is what the rugs reward.

**z17_wk2** (z17_wk + FULL, 20M, anchor 5.0, clear -6.0) fell back again. % up:

| floor | z17_wk | z17_wk2 |
|---|---|---|
| hard 0.015 / 0.025 / 0.035 | 100 / 100 / 98 | 96 / 83 / 69 |
| firm rug | 100 | 69 |
| soft rug | 83 | 33 |
| hard, uneven | 83 | 94 |
| soft rug, uneven | 46 | 19 |

Clearance p10 dropped to 0 mm, and both feet are down 82 % of the time.

**FULL hurts both walkers, whatever the anchor; MILD helps both.** FULL differs from MILD in softness (k_rot down to
1.5, k_z to 1500, travel to 0.10 rad / 8 mm) and in unevenness (±4 mm / 2° in 60 % of episodes, against ±2 mm / 0.9°
in 50 %). Round 37e separates the two.

**z17_wm** (z17_w1 + MEDIUM, 15M, anchor 2.0, clear -6.0) is worse too. % up (walked cm):

| floor | z17_w1 | z17_wm |
|---|---|---|
| hard 0.015 / 0.025 / 0.035 | 100 / 100 / 100 (31 / 34 / 36) | 96 / 96 / 81 (24 / 25 / 25) |
| firm rug | 100 | 83 |
| soft rug | 94 | **54** |
| hard, uneven | 94 | 88 |
| soft rug, uneven | 62 | **12** |

Clearance p50 12 mm (p10 3), both feet down 84 % of the time.

**Training on the soft rug makes the walker worse on that same rug.** MEDIUM contains the test's soft rug (k_rot 2.5,
travel 0.08); MILD doesn't, yet MILD made the walker better on it.

**The reward terms look normal** (scripts/robot37/reward_terms.py; z17_w1, weighted terms per step while up, hard /
soft rug / hard uneven). Most terms are about equal across floors. The soft rug pays a little more: heading 2.7 vs
1.9, track_ang 1.5 vs 1.1. The clear penalty is -1.6 vs -1.1. So no term breaks on rugs. The difference is the falls.

**Suspect: two softness models stacked.**
- Training keeps the old randomization of floor-contact softness, dr_floor_tc 0.02-0.8: up to ~5 mm of even sinking.
  It is applied on top of the rug joints.
- The tests use 0.02.
- At MEDIUM and FULL's soft end the training floors are far softer than any test floor, and much softer than a real
  rug.
- **Round 37d (rewritten, 05:10):** with the rug on, the contact softness goes to 0.02-0.05 ("T").

| run | from | floors | length |
|---|---|---|---|
| z17_wmt | z17_w1 | MEDIUM + T (= z17_wm with the contact narrowed) | 15M |
| z17_tm | z16_f | MEDIUM + T | 25M |
| z17_t2b | z17_t2 | MEDIUM + T | 15M |
| z17_ws | z17_w1 | FULL's softness + T | 15M |
| z17_wu | z17_w1 | FULL's unevenness + T | 15M |

**z17_w1b** (z17_w1 + 15M more MILD, anchor 2.0). It drifts the same way, only less. % up (walked cm):

| floor | z17_w1 | z17_w1b |
|---|---|---|
| hard 0.015 / 0.025 / 0.035 | 100 / 100 / 100 (31 / 34 / 36) | 100 / 100 / 94 (27 / 29 / 33) |
| firm rug | 100 | 100 |
| soft rug | 94 | 92 |
| hard, uneven | 94 | 85 |
| soft rug, uneven | 62 | 54 |

Clearance p50 15 mm (p10 8), both feet down 82 % of the time, jolt 29.

**Every fine-tune past z17_w1 drifts toward shuffling, whatever its floors.** Feet lift less, both feet stay down
more, and less ground is covered. Round 28 saw the same: fine-tunes drift by themselves. The rug gains came in
z17_w1's first 15M. The stronger anchor (5.0, z17_wk) held the pace but not the foot lift.

z17_wmt (MEDIUM with the contact narrowed) is compared with z17_wm (MEDIUM with the old contact range) and with
z17_w1b (MILD, the same length of further training).

**z17_wmt** (= z17_wm with the floor contact narrowed to 0.02-0.05). % up (walked cm):

| floor | z17_wm | z17_wmt |
|---|---|---|
| hard 0.015 / 0.025 / 0.035 | 96 / 96 / 81 (24 / 25 / 25) | 98 / 92 / **71** (**39 / 39 / 40**) |
| firm rug | 83 | 90 |
| soft rug | 54 | 52 |
| hard, uneven | 88 | 71 |
| soft rug, uneven | 12 | 8 |

Clearance p50 14 mm. It keeps z9_a5m's pace, but falls as much or more.

**So the stacked contact softness was not the cause.** MEDIUM and FULL both add something MILD lacks: rug tilt
stiffness below 4 N·m/rad. With about 1.15 kg about 0.28 m above one foot, mass × gravity × height is about
3.2 N·m/rad. Below that, the sim robot cannot stand on one foot on the rug at all. Those episodes are lost causes,
and training on them degrades the policy. The working range is stiffness ≥ 4 (MILD's). On top of that, every
fine-tune past 15M drifts toward shuffling.

**Round 37e (06:05; scripts/robot37e_queue.sh).** The rest of 37d is replaced; z17_tm, already training, is
evaluated there. MILD+ keeps stiffness ≥ 4 everywhere and adds travel to 0.08 rad / 6 mm and ±3 mm / 1.4° bumps.
All runs are fresh 15M fine-tunes:

| run | from | floors | anchor |
|---|---|---|---|
| z17_wp | z9_a5m | MILD+ | 2.0 |
| z17_tp | z16_f | MILD+ | - |
| z17_wu0 | z9_a5m | MILD's softness with FULL's bumps (±4 mm / 2°) | 2.0 |

**z17_tm** (z16_f + MEDIUM, 25M; old contact range; trained before 37e). % up L / R:

| floor | z16_f | z17_t2 | z17_tm |
|---|---|---|---|
| hard | 100 / 94 | 94 / 100 | 100 / 100 |
| firm rug | 100 / 100 | 100 / 69 | 94 / 100 |
| soft rug | 81 / 88 | 81 / 69 | 88 / 75 |
| hard, uneven | 100 / 100 | 88 / 100 | 81 / 94 |
| soft rug, uneven | 50 / 56 | 69 / 62 | 44 / 50 |
| walk stops, soft rug | 81 / 100 | 81 / 81 | 88 / 81 |

Turn rate 3.9-5.1°/s. Within noise of z16_f. **The turners haven't clearly gained from rug training so far.** z16_f
already does fairly well on rugs in the sim. The bigger test (n 96) decides.

**z17_wp** (z9_a5m + MILD+, 15M, anchor 2.0) is **the best walker so far**. % up (walked cm):

| floor | z9_a5m | z17_w1 | z17_wk | **z17_wp** |
|---|---|---|---|---|
| hard 0.015 / 0.025 / 0.035 | 96 / 96 / 94 (34 / 38 / 40) | 100 ×3 (31 / 34 / 36) | 100 / 100 / 98 (37 / 39 / 41) | **100 ×3 (37 / 39 / 41)** |
| firm rug | 94 | 100 | 100 | 100 |
| soft rug | 50 | 94 | 83 | **94** |
| hard, uneven | 48 | 94 | 83 | **100** |
| soft rug, uneven | 4 | 62 | 46 | 54 |

On a hard floor at 0.025 m/s: clearance p50 19 mm (p10 11), both feet down 79 % of the time, jolt 26.

It has z9_a5m's pace with z17_w1's robustness. **This supports the explanation:** more travel and bumps help when
the tilt stiffness stays ≥ 4. Its foot lift is still lower than z9_a5m's (19 mm vs 30).

**z17_tp** (z16_f + MILD+, 15M) is worse than z16_f. % up L / R:

| floor | z16_f | z17_tp |
|---|---|---|
| hard | 100 / 94 | 81 / 100 |
| firm rug | 100 / 100 | 88 / 100 |
| soft rug | 81 / 88 | 75 / 69 |
| hard, uneven | 100 / 100 | 75 / 100 |
| soft rug, uneven | 50 / 56 | 31 / 31 |
| walk stops, soft rug | 81 / 100 | 50 / 81 |

**No turner fine-tune tonight (MILD, FULL, MEDIUM, MILD+) has clearly beaten z16_f on rugs.** The same mix made the
walkers much better. Turning in place keeps both feet near the ground, so z16_f may already have what the rug asks
for; a further 15-25M of fine-tuning from z16_f adds drift.

**z17_wu0** (z9_a5m + MILD's softness with FULL's bumps, ±4 mm / 2° in 60 %; 15M, anchor 2.0) is worse than z17_wp.
% up:

| floor | z17_wp | z17_wu0 |
|---|---|---|
| hard 0.015 / 0.025 / 0.035 | 100 / 100 / 100 | 98 / 94 / 94 |
| firm rug | 100 | 96 |
| soft rug | 94 | **67** |
| hard, uneven | 100 | 94 |
| soft rug, uneven | 54 | 46 |

Clearance p10 0 mm. **So FULL's bumps hurt as well as its softness:** ±3 mm / 1.4° (MILD+) helps, ±4 mm / 2° is
too much. The robot's real bumps are probably within ±3 mm.

## The bigger test (results/robot37/big_*.txt; n 96, gate-free; 08:00-08:40)
**Walking at 0.025 m/s, % up (walked cm):**

| | hard | soft rug | hard, uneven | soft rug, uneven |
|---|---|---|---|---|
| z9_a5m | 96 (36) | 46 | 52 | 5 |
| z17_w1 | **100** (34) | **95** | **93** | **58** |
| z17_wk | **100** (39) | 89 | 84 | 47 |
| **z17_wp** | 98 (**38**) | 93 | **93** | 52 |
| z17_wu0 | 92 (36) | 73 | 93 | 48 |

**Turning, % up at the end of the turn L / R (held turn rate °/s):**

| | hard | soft rug | soft rug, uneven | walk stops, soft rug |
|---|---|---|---|---|
| **z16_f** | **100 / 98** (5.7 / 4.7) | 77 / **85** | 54 / 38 | 79 / **85** |
| z17_tm | 98 / **100** | **81 / 85** | 42 / 60 | **81** / 73 |
| **z17_t2** | 92 / 94 | 77 / 71 | **67 / 62** | 77 / **85** |
| z17_tp | 92 / 100 | 62 / 81 | 31 / 48 | 60 / 71 |

## Conclusions
1. **Rug training works for walking, in the right range.** One 15M fine-tune of z9_a5m with:
   - rug tilt stiffness ≥ 4 N·m/rad;
   - travel ≤ 0.06-0.08 rad;
   - bumps within ±3 mm / 1.4°;
   - 40-50 % hard floors.

   This lifts the soft rug from 46 to 93-95 % up and the uneven hard floor from 52 to 93 %, at z9_a5m's pace (z17_wp).
2. **Too soft or too bumpy hurts.**
   - Rugs below ~4 N·m/rad: the sim robot can't stand on one foot.
   - Bumps of ±4 mm / 2°.
   - Either one makes the walker shuffle and fall more, even on the floors it trained on (z17_w2, z17_wk2, z17_wm,
     z17_wmt, z17_wu0).
3. **Train once, briefly, from the good policy.** Every further fine-tune (stage 2 of the curriculum, or 15M more of
   the same mix) drifted toward shuffling: lower foot lift, more double support, less ground covered. The gradual
   curriculum as run here didn't pay off; a single mild stage did.
4. **The walkers still lift their feet less than z9_a5m:** 19-21 mm vs 30 at p50. On real rug pile, check for toe
   catching. The stronger anchor (z17_wk) keeps the pace but gives up some of the robustness.
5. **Turning hasn't gained:** z16_f, from round 36, is as good on rugs as any rug-trained turner. z17_t2 is better on
   the soft uneven rug (67 / 62 vs 54 / 38) and a little worse on hard floors.

## For the robot
**Walking** (gate off):

| order | policy | what it tests |
|---|---|---|
| 1 | z17_wp | the best balance: z9_a5m's pace, much steadier on rugs and bumps |
| 2 | z17_w1 | the steadiest, slower and with lower steps |
| 3 | z17_wk | the most confident steps, the least added robustness |

z9_a5m is the reference.

**Turning:**

| order | policy | what it tests |
|---|---|---|
| 1 | z16_f | z14_p with the forward lean held down (round 36) |
| 2 | z17_t2 | the rug-trained turner, best on soft uneven rugs |
| 3 | z16_c | leans the least, turns slower |

z14_p is the reference.
