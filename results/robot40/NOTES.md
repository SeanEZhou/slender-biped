# Round 40: z19_f on the robot, and refining it (2026-12-01)

## On the robot (12-01, 11:36-11:46; 9 logs, settle gate off, vx 0.02, the same spot)
Scripts: scripts/robot38/day_summary.py, falls.py; scripts/robot39/landing.py, land_stats.py (FK on m4);
scripts/robot40/fall_trace.py.

| policy | walks: steps, how it ended |
|---|---|
| z19_f | 22 (fell left), 5 (fell right), 22 (fell left), 41 (stopped, up) |
| z9_a5m | 16 (forward), 18 (right-forward), 18 (right-forward) |
| z17_wp | 5 (forward) |
| z19_m | 5 (left-forward) |

- **z19_f walks further than z9_a5m:** median 22 steps against 18, and one walk of 41 steps that ended standing. The sample is
  small: 4 walks against 3, and z19_f also had a 5-step fall.
- **The forward falls are gone, as the sim predicted.** None of z19_f's falls is forward; all three of z9_a5m's are forward or
  right-forward.

  | | z19_f | z9_a5m |
  |---|---|---|
  | body pitch at right landings (median) | 4.9° | 6.8° |
  | peak pitch in the 0.5 s after a right landing | 6.3° | 10.4° |

  The sway is unchanged (roll sd 3.3-4.6° in both).
- **The z9 line stays, as you asked.** z17_wp and z19_m each fell forward within 5 steps.

### Where z19_f still falls: one bad sideways step
All three falls come suddenly, out of a steady sway. The roll extremes per step stay around +6/-6° up to the step before,
then a single swing goes wrong (fall_trace.py):

1. **During the swing, the body rolls toward the swinging foot.** It reaches 9-12° at the landing, against about 3.5° in normal
   steps, and is still rolling outward at 20-45°/s. In 113645 the body was already rolling left before the left foot lifted:
   the weight hadn't gone over onto the right foot.
2. **The foot lands at the usual width** (135 mm; once 150) and at the usual time.
3. **The landing foot can't catch the body.** The centre of mass sits only 48-51 mm inside the foot (normal 68-70), the sole
   lands on its outer edge (+2.5 to +3.7°), and the body goes over that edge within 0.3 s. The inner foot lifts as the body
   tips; it isn't a commanded step.

| fatal landing | body roll toward the landing side | roll rate outward | CoM inside the foot | sole outer edge down |
|---|---|---|---|---|
| 113645 L (22 steps) | 9.0° | 20°/s | 51 mm | +2.5° |
| 114317 L (22 steps) | 11.4° | 43°/s | 49 mm | +3.7° |
| 114253 R (5 steps) | 7.1° | 43°/s | 61 mm | +1.0° |
| normal L / R landings (median) | 3.9 / 2.7° | | 68 / 81 mm | -0.3 / -2.2° |

- **Servo tracking looks normal before the falls:** the same swing-phase lag as in good steps, and no stuck joint.
- **The sim falls the same way.** In the robot-like test (n 128, `gait_eval --falls`), z19_f has 54 falls: 17 left, 17 right,
  19 forward with both feet down, and 1 back. Most sideways falls come with the other foot up.
- **What would save these steps** is a quicker, wider placement of the landing foot, or a stronger push from the stance leg once
  the lean runs past normal. Two things in z19_f's training hold it to its normal step:
  - the reference terms (ref_q 3.0, ref_contact, late_shift), at full weight even when the body leans;
  - the steps it trains on rarely go far wrong.

## Round 40 (scripts/robot40_queue.sh, about 7 h of GPU from 12:10)
All runs start from z19_f with its recipe: RB (small hidden offsets and step errors) plus FWD (the forward-lean hold).
Each is anchored to z19_f (calm anchor 2.0, with the wz cut-off off), so normal walking stays z19_f's. Each run is 20M
steps.

| run | adds |
|---|---|
| z20_a | RELAX: the reference terms fade once the body tilts past ~6° or rotates faster than ~0.6 rad/s (`ref_relax=[0.10,0.07,0.6,0.5]`) |
| z20_b | LAT: small sideways shoves while walking, 0.02-0.07 m/s, 70 % pure sideways, every 3-6 s; most steps stay normal |
| z20_c | RELAX + LAT |
| z20_d | RELAX + bigger shoves, 0.03-0.10 m/s |

Tests (results/robot40/walk_*.txt; vx 0.02, 24 s ≈ 20 steps, gate-free):

| test | robots |
|---|---|
| nominal | 48 |
| soft rug | 48 |
| robot-like (hidden offsets + step errors + firm uneven rug) | 128 |
| step errors | 128 |
| sideways shoves, 0.04-0.08 m/s every 3-5 s (new) | 128 |

The references are z19_f and z9_a5m on m4.

## Results (results/robot40/walk_*.txt; % still up after 24 s, cm walked by the robots still up)

| run | nominal (48) | soft rug (48) | robot-like (128) | step errors (128) | shoves 0.04-0.08 (128) |
|---|---|---|---|---|---|
| z9_a5m (m4) | 98 / 44 | 96 / 48 | 58 / 49 | 85 / 44 | 98 / 44 |
| z19_f | 96 / 45 | 92 / 53 | 59 / 57 | 86 / 46 | 95 / 46 |
| z20_a (RELAX) | 96 / 50 | 90 / 58 | 49 / 61 | 79 / 50 | 95 / 51 |
| z20_b (LAT shoves 0.02-0.07) | 96 / 44 | 92 / 56 | **68** / 56 | 78 / 45 | 96 / 45 |
| z20_c (shoves 0.03-0.10) | 94 / 46 | 90 / 55 | 62 / 57 | 77 / 46 | 93 / 46 |
| z20_e (hip-roll step errors 2.6°) | 96 / 45 | 92 / 53 | 63 / 56 | 79 / 45 | 91 / 45 |
| z20_g (small shoves + step errors on 50 % of steps) | 96 / 48 | 92 / 60 | 57 / 61 | 82 / 48 | 93 / 48 |
| z20_h (z20_b's recipe, seed 1) | 94 / 45 | 90 / 55 | 59 / 58 | 80 / 45 | 94 / 46 |
| z20_j (small shoves + hip-roll errors, anchor 1.0) | 98 / 44 | 96 / 52 | 65 / 57 | 79 / 45 | 95 / 45 |
| z20_k (from z9_a5m: RB + small shoves + forward-lean hold 0.75) | 100 / 45 | 88 / 55 | 52 / 55 | 84 / 46 | 95 / 46 |
| z20_l (z20_c's recipe, seed 1) | 94 / 47 | 88 / 61 | 56 / 62 | 77 / 49 | 95 / 49 |

- **The sim doesn't separate z19_f from z9_a5m,** although the robot does (no forward falls). The shove test at 0.04-0.08 m/s
  is too easy, so a harder one (0.08-0.14 m/s) was added.
- **RELAX makes things worse.** Freed from the reference when it leans, z20_a takes longer strides and falls more in the
  robot-like test (49 against 59 %) and with step errors. RELAX was dropped from the rest of the round:
  scripts/robot40c_queue.sh replaces z20_c and z20_d with these:

  | run | adds |
  |---|---|
  | z20_c | bigger shoves, no RELAX |
  | z20_e | bigger hip-roll step errors (2.6° std on 30 % of steps) |
- **z20_b (small sideways shoves) is the first clear gain in the robot-like test:** 68 against 59 % (n 128; one run's
  standard error is ~4.4 points, a difference's ~6). It keeps z19_f's stride and does no worse on nominal or the soft rug.
  It loses on step errors (78 against 86 %), which needs a retest with another seed.
- **z20_c (bigger shoves) is no better than z20_b:** robot-like 62 %, step errors 77 %. Both shove runs lose about 8 points on
  step errors, so that loss looks real. Next (scripts/robot40d_queue.sh):
  - retests of z19_f and z20_b at seed 1;
  - z20_g: small shoves plus step errors on half the steps;
  - z20_h: z20_b's recipe at seed 1.
- **z20_e (bigger hip-roll step errors) gets 63 % robot-like and 79 % on step errors.** It trained on bigger step errors yet
  still loses on the step-error test, as every z19_f fine-tune does (77-79 against 86 %). Either z19_f's 86 % was a lucky draw
  or fine-tuning from it loses something. The seed-1 retest decides.
- **The harder shove test (0.08-0.14 m/s):** z19_f stays up 88 %. Its falls are 10 left and 5 right, mostly with the other foot
  up.

### Harder shoves and seed-1 retests
**Harder sideways shoves (0.08-0.14 m/s every 3-5 s, n 128; results/robot40/shove_*.txt):**

| run | still up | falls (left / right / forward) |
|---|---|---|
| z9_a5m | 96 % | 2 / 2 / 1 |
| z19_f | 88 % | 10 / 5 / 0 |
| z20_a | 87 % | 10 / 5 / 2 |
| z20_b | 91 % | 9 / 2 / 0 |
| z20_c | 90 % | 7 / 6 / 0 |
| z20_e | 89 % | 9 / 5 / 0 |

- **z9_a5m resists sideways shoves best.** z19_f's forward-lean hold may have cost some sideways margin. On the robot z19_f's
  falls are sideways, where z9_a5m's are forward.

**Retests at seed 1 (n 128; results/robot40/walk1_*.txt):**

| run | robot-like | step errors |
|---|---|---|
| z19_f | 63 % | 79 % |
| z20_b | 62 % | 78 % |

- **z20_b's gain was noise.** Pooled over both seeds (n 256), robot-like is 61 % for z19_f and 65 % for z20_b; step errors are
  82.5 and 78 %.
- **The z19_f fine-tunes don't move these sim tests measurably.**
- **Next (scripts/robot40e_queue.sh):**
  - z20_j: small shoves plus hip-roll step errors, anchor 1.0;
  - precise tests at n 512, seed 2, to rank the candidates: robot-like, and a test of the robot's own failure (hip-roll
    errors of 2.3° std on half the steps).
- **z20_g (small shoves plus step errors on half the steps) is no better either.** Robot-like 57 %, step errors 82 %, harder
  shoves 84 %. It takes a slightly longer stride (48 cm against 45).
- **z20_h (z20_b's recipe trained again at seed 1) gets 59 % robot-like and 89 % under the harder shoves.** That confirms
  z20_b's 68 % was a lucky draw.

### Precise tests (n 512, seed 2; results/robot40/walkp_*.txt)
One run's standard error is ~2.2 points, a difference's ~3.1. "Weight-shift errors" adds hip-roll errors of 2.3° std on half
the steps, to copy the robot's own failure.

| run | robot-like | weight-shift errors | harder shoves (n 128) |
|---|---|---|---|
| z9_a5m | 59 | **76** | **96** |
| z19_f | 60 | 72 | 88 |
| z20_b (small shoves) | **65** | 73 | 91 |
| z20_c (bigger shoves) | 62 | **76** | 90 |
| z20_e (hip-roll errors) | 63 | 71 | 89 |
| z20_g (shoves + step errors on 50 % of steps) | 62 | 71 | 84 |
| z20_h (z20_b's recipe, seed 1) | 63 | 74 | 89 |
| z20_j (shoves + hip-roll errors, anchor 1.0) | 63 | 71 | 88 |
| z19_d (round 39: z9_a5m + RB + forward-lean hold, plain anchor) | 64 | 74 | 93 |
| z19_k (round 39: forward-lean hold only) | 56 | 76 | 94 |
| z20_k (from z9_a5m, half-way forward-lean hold + shoves) | 57 | 74 | 88 |
| z20_l (z20_c's recipe, seed 1) | 59 | 70 | 87 |

- **Every z19_f fine-tune gains 2-5 points in the robot-like test.** The shove runs gain most: z20_b and z20_h together (from
  two seeds) average 64 % against 60. Pooled over all seeds (n 768), z20_b leads z19_f 65 to 60, about 2 standard errors.
- **Nothing beats z9_a5m on sideways disturbances.** The forward-lean hold that z19_f added seems to cost sideways margin.
- **z19_d and z19_k (round 39's other forward-lean-hold runs) keep more sideways margin than z19_f:** 93-94 % under the harder
  shoves. z19_d is also as good as the best z20 runs in the robot-like test (64 %).
- **Last runs (scripts/robot40g_queue.sh):**
  - z20_k: from z9_a5m, with RB, small shoves and a half-way forward-lean hold (0.75);
  - z20_l: z20_c's recipe at seed 1.

## Conclusions (round 40 GPU work finished 17:45)
- **No recipe moved the sim tests by more than a few points.** The robot-like test (n 512) spans 56-65 % across every z19_f
  fine-tune and every z9-line policy. Seed-to-seed scatter is about as large as the differences between recipes:
  - z20_b 65 against z20_h 63 (the same recipe);
  - z20_c 62 against z20_l 59 (the same recipe);
  - z20_c's 76 % on weight-shift errors didn't hold at the other seed (70 %).
- **What helped a little:** small sideways shoves (z20_b / z20_h) give about 3-5 points in the robot-like test over z19_f. That
  is about 2 standard errors pooled.
- **What didn't help:**
  - relaxing the reference on a lean (z20_a, worse);
  - bigger shoves (z20_c / z20_l);
  - more frequent step errors (z20_g);
  - bigger hip-roll errors (z20_e);
  - a weaker anchor (z20_j);
  - starting again from z9_a5m with a half-way forward-lean hold (z20_k).
- **Sideways margin:** z9_a5m resists hard sideways shoves best (96 %), then z19_d / z19_k (93-94), then z19_f and the z20 runs
  (84-91). The forward-lean hold costs some sideways margin, and z19_f's recipe more than z19_d's.
- **The sim no longer ranks these policies the way the robot does.** It doesn't separate z19_f from z9_a5m at all, while the
  robot does. The next real information has to come from robot trials.

**For the robot, against z19_f (gate off, vx 0.02, same spot, ~5 walks each, steps to a fall):**
1. **z20_b:** z19_f plus small sideways shoves; best robot-like score, z19_f's stride.
2. **z19_d:** more sideways margin than z19_f (93 against 88 % under hard shoves) and 64 % robot-like.

If neither does better than z19_f on the robot, the sim isn't capturing what tips the robot sideways. The next step would then
be measuring it on the robot rather than more training: the ankle-roll give under load, and the feet's contact with the rug.
