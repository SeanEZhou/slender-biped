# Round 43: a rug that gives more sideways than forward (2026-12-03 night, 8 h of GPU)

## Why
- On a hard floor the robot walks 30+ steps per trial consistently (the 3D-printed feet slip). On the house's soft rugs
  most walks fall **sideways** within ~10 steps (results/robot42: 2026-12-02 21:20-21:36, 13 walks: falls after 2-6
  gait cycles, roll steady at +-5-7 deg, then 20+ deg within one or two half-cycles). So the floor, not the walking
  itself, is what makes it fall.
- **The sim's rug gives the same both ways.** The rug model (slender_biped/rug.py, round 37) hangs each sole on three
  sprung joints: sink, pitch, roll. Pitch and roll got the same stiffness k_rot and travel span_rot, fitted from the
  robot's forward tip (round 36). The pads are 150 x 50 mm: tipping sideways, the pile squashed is at most 25 mm from
  the tipping line instead of 75 mm, so on a uniform pile the roll stiffness is ~(50/150)^2 = 1/9 of pitch, and an
  edge reaches the backing at ~3x the tilt.
- The fitted numbers agree: k_z 1500-2000 N/m over 75 cm^2 gives a pitch stiffness of 2.8-3.8 N m/rad (fitted: ~2.5)
  and a roll stiffness of 0.3-0.4. Gravity's toppling stiffness for the robot is m g h ~ 3.4 N m/rad (1.15 kg, 0.30 m),
  so sideways the rug holds back about a tenth of what it would take to stand passively on one foot.
- The policies never trained on that sideways give; the sim's "robot's rug" test says 90-96 % up after 24 s where the
  robot gets ~10 steps.

## The question (one variable)
Does fine-tuning z9_a5m on rugs that are softer sideways than forward make it walk further on the real rug than z9_a5m?

## What's new (mjx_env rug_roll_*)
- `rug_roll_k` (lo, hi): the roll joint's stiffness = k_rot x a factor; `rug_roll_span` (lo, hi): its travel =
  span_rot x a factor. (1, 1) = the old rug, so old runs and tests are unchanged.
- `rug_roll_lvl`: the factors follow the difficulty level (round 41's terr_levels, round 42's climbing rules): d uniform
  in 0..level / 9; stiffness factor rug_roll_k[1] x (rug_roll_k[0] / rug_roll_k[1]) ** d, travel factor
  rug_roll_span[0] + d (rug_roll_span[1] - rug_roll_span[0]). Robots that walk get the softer sideways rugs.
- `rug_redraw`: a new floor (and factors) at each episode's start (brax keeps info across episodes).
- scripts/robot43_run.py: z9_a5m's own training settings (model m2, settle gate on, its rewards and randomization),
  from its 20M checkpoint, anchor 2.0 calm-only as z22_h, plus the round's settings.

## Plan
| step | what | why |
|---|---|---|
| 0 | z9_a5m in the sim: hard floor; the robot's rug as before; sideways 1/2, 1/6, 1/12 (travel x1, x1.75, x2.5) | the soft end must stay walkable (round 41-42: training mostly on falls made policies worse); and does the sideways-soft rug reproduce the robot's sideways falls? |
| R1 | z9_a5m env + rugs (30 % hard, k_rot 1.5-30 forward), sideways 1/2 -> 1/12 by level | the treatment |
| R0 | the same, sideways = forward (levels on, but they change nothing) | control: is it rugs at all, or the sideways give? |
| evals | hard flat, robot's rug old / sideways-soft, gate-free | |

## For the robot (gate off, vx 0.02, same rug spot, alternating, 6-8 walks each, stop at 40 steps)
R1 against z9_a5m. If R1 is better, R0 too. Also the block test: a 150 x 50 mm block with ~1.1 kg on the rug, a small
weight at a known distance sideways, then lengthwise; the tilt gives each stiffness.

## Status
### Step 0 (z9_a5m, gate-free, vx 0.02, 24 s, n 48; results/robot43/step0*_z9_a5m.txt), % still up

| floor | m4 (the robot's body) | m2 (z9_a5m's training body) |
|---|---|---|
| hard flat | 98 | 96 |
| the robot's rug (k_rot 2.5), sideways = forward | 96 | 46 |
| sideways 1/2, travel x1 | 85 | 42 |
| sideways 1/6, travel x1.75 | 40 | 6 |
| sideways 1/12, travel x2.5 | 23 | 4 |
| softer rug (1.5), sideways 1/12, travel x2.5 | 6 | 0 |

- **On m4 the sideways give alone takes z9_a5m from 96 % to 23-40 %**, and its falls turn sideways (1/6: 25 of 29
  falls left / right, most of them to the right). The old rug test said 96 %; the robot falls on its rug in ~10 steps.
  This is the first sim floor that fails the way the robot does. (In the sim the falls come early, ~2 s in.)
- **Changed from the plan: R1 and R0 train on m4, not m2.** On m2 (1.2 kg, centre of mass ~150 mm above the hips) even
  the mildest level (sideways 1/2) keeps only 42 % up, so training would be mostly falls (rounds 41-42). R1 vs R0 is
  still one variable; against z9_a5m on the robot they also differ in the training body (m4 is the robot's).
- Range kept: sideways 1/2 (level 0) to 1/12 (level 9), travel x1 to x2.5. All tests on m4 from here.

### Runs (scripts/robot43_queue.sh, 40M each, model m4, settle gate on in training as z9_a5m; tests gate-free)
| run | rugs | sideways |
|---|---|---|
| z23_r1 | 30 % hard, k_rot 1.5-30, k_z 1500-10000, redrawn per episode, rug_recover_tau 0.03 | 1/2 -> 1/12 by level |
| z23_r0 | the same | = forward |
| z23_r1s1, z23_r0s1 | the same, seed 1 | |

- 01:20 z23_r1 started (a first launch at 01:19 picked m2 by mistake and was killed after 3 s).
- 02:04 z23_r1 done (40M, 49 min, ~14k steps/s, 3.9 GB). **R1 is no better than z9_a5m** (m4, gate-free, n 48; ±7 points
  is one standard error):

  | floor | z9_a5m | z23_r1 |
  |---|---|---|
  | hard flat | 98 | 94 |
  | robot's rug as before | 96 | 88 |
  | sideways 1/2 | 85 | 92 |
  | sideways 1/6 | 40 | 44 |
  | sideways 1/12 | 23 | 27 |
  | softer rug, sideways 1/12 | 6 | 2 |

  Falls on the sideways-soft rugs still come early (tilt past 10° at ~2 s) and sideways, most to the right.
- **Why it may not have learned, two guesses:** (1) the settle gate was on in training (z9_a5m's env); it holds the clock
  while the body wobbles, so the sideways wobble may never have been stepped through, while the tests and the robot are
  gate-free; (2) the levels barely climbed (round 42's problem), so few robots saw the soft end.
- **So the seed repeats are dropped for a 2x2 around R1 (scripts/robot43b_queue.sh, after R0 and its tests):**
  z23_r4 gate-free + levels spread 0-9 from the start (terr_start 9; most likely to help, so first); z23_r2 gate-free
  only; z23_r3 spread only. Plus a diagnostic: how often the gate holds for R1 on the 1/6 rug (gate_z23_r1.txt).
- 03:10 z23_r0 (control: rugs, sideways = forward) tested. % up, m4, gate-free, n 48:

  | floor | z9_a5m | z23_r1 | z23_r0 |
  |---|---|---|---|
  | hard flat | 98 | 94 | 100 |
  | robot's rug as before | 96 | 88 | 96 |
  | sideways 1/2 | 85 | 92 | 94 |
  | sideways 1/6 | 40 | 44 | 52 |
  | sideways 1/12 | 23 | 27 | 40 |
  | softer rug, sideways 1/12 | 6 | 2 | 10 |

  **The control did at least as well as R1**, and on the softest sideways rugs better than z9_a5m (40 against 23 %,
  ~2 standard errors). So far, training on rugs (redrawn each episode) helps a little; making them softer sideways in
  training, gated and with levels that barely climb, did not add to it.
- Gate diagnostic (gate_z23_r1.txt): R1 with the gate on, as trained, on the 1/6 rug: 38 % up (gate-free 44 %); the
  gate holds the clock only 1.9 % of the walking time. **So the gate hardly masks the sideways wobble**: the gate-free
  half of the 2x2 (z23_r4, z23_r2) is less likely to matter than the levels spread (z23_r4, z23_r3).
- 03:12 z23_r4 (gate-free + levels 0-9 from the start) started.
- 04:09 z23_r4 (gate-free + levels 0-9 from the start) tested: **worse** — hard flat 88, robot's rug 71, sideways 1/2
  83, 1/6 42, 1/12 29, softer 1/12 4. Harder rugs from the start cost normal walking (rounds 41-42 again), with no gain
  on the soft-sideways rugs. Not a robot candidate.
- Added scripts/robot43c_queue.sh: after z23_r2 and z23_r3, z23_r0's recipe at seed 1 (z23_r0s1), to see whether R0's
  gain is real before the robot.
- 05:06 z23_r2 (R1 gate-free) tested: hard flat 94, robot's rug 81, sideways 1/2 85, 1/6 40, 1/12 21, softer 1/12 6.
  No better than R1 or z9_a5m; gate-free training costs a little on the robot's rug (as z21_g0 in round 41).
- 06:04 z23_r3 (R1 + levels 0-9 from the start, gate on) tested: hard flat 90, robot's rug 79, sideways 1/2 92, 1/6 40,
  1/12 31, softer 1/12 6. Like R4: the spread start costs normal walking and gains nothing on the soft-sideways rugs.
- 06:04 z23_r0s1 (R0 at seed 1) started; tests ~07:00.
- 07:01 z23_r0s1 (R0 at seed 1): hard flat 100, robot's rug 96, sideways 1/2 88, 1/6 40, 1/12 31, softer 1/12 8.
- 07:20 the soft-sideways tests at n 128 (results/robot43/big_n128.txt; one standard error ~4 points):

  | sideways | z9_a5m | z23_r0 | z23_r0s1 | z23_r1 |
  |---|---|---|---|---|
  | 1/6, travel x1.75 | 41 | **55** | 43 | 45 |
  | 1/12, travel x2.5 | 20 | **31** | 23 | 24 |

## Conclusions (GPU work ended 07:20)
- **The sim's rug was the gap, sideways.** Giving the rug its sideways softness (1/6-1/12 of forward, as the 150 x 50 mm
  pads predict) takes z9_a5m from 96 % to 20-40 % on the robot's rug, with sideways falls: the first sim floor that
  fails the way the robot does. Every later test should use it (m4, the robot's body).
- **Training on it didn't fix it.** Nothing this round walks reliably on the sideways-soft rug:
  - z23_r1 (sideways softness by level) = z9_a5m; so do the gate-free (z23_r2) and the levels-spread (z23_r3, z23_r4)
    variants, and the spread start costs normal walking (robot's rug 71-79 %).
  - The best, z23_r0 (rugs at all, redrawn each episode, sideways = forward), gains 11-14 points at one seed
    (~2.5 standard errors) and not at the other (z23_r0s1).
  - The gate is not why (it holds 1.9 % of the time).
- **What this rules out:** "the policy never saw the sideways give" as the main reason the fine-tunes don't help. Shown
  the give, z9_a5m's fine-tunes still fall on the first steps (tilt past 10 deg at ~2 s), sideways. The limit is now
  more likely the policy's means: a single-frame actor that can't tell how soft the floor is, a fixed clock and a
  reference that leave few ways to catch a sideways tip (the round-43 hypotheses H2-H4), or the stance itself
  (k_roll << m g h: wider pads).

## For the robot (gate off, vx 0.02, same rug spot, alternating, 6-8 walks each, stop at 40 steps)
1. z23_r0 against z9_a5m (`scripts/pi_sync.sh z23_r0`; the Pi was off at 07:00).
2. If z23_r0 is clearly better, z23_r0s1 too (is it the seed?).
3. The block test on the rug (sideways vs lengthwise stiffness): it checks the 1/9 the sim now relies on.

## On the robot (2026-12-03 morning)
z23_r0, z23_r0s1 and z23_r1 were no better than z9_a5m on the rug, as the sideways-soft sim rug predicted (z23_r0's
one-seed gain didn't show). Next: the stance itself (outer half-circle pads against outward tips) and the policy's means
(memory, clock, reference).
