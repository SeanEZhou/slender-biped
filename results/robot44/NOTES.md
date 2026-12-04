# Round 44: does memory help on soft rugs? (2026-12-03 afternoon, 7 h of GPU)

## Why
Round 43: the sim's rug, made softer sideways than forward (1/6-1/12, as 150 x 50 mm pads predict), reproduces the
robot's sideways falls (z9_a5m 96 % -> 20-40 % up), but fine-tuning on it didn't fix them (z23_r1 = z9_a5m; z23_r0's
gain didn't repeat at seed 1). On the robot (12-03 morning) z23_r0, z23_r0s1 and z23_r1 were no better than z9_a5m,
as the sim said.

One reason it may not learn: the actor sees a single frame (gravity, gyro, joints, last action, command, clock), so it
can't tell how soft the floor under it is (round-43 hypothesis H2). The open-source walkers that go on rough ground keep
memory: humanoid-gym stacks 15 frames, unitree's G1 has an LSTM, Open Duck keeps its last 3 actions.

## The experiment (two runs, opposite sides)
| run | the actor also gets | tells us |
|---|---|---|
| z24_h8 (H8, 60M) | the last 8 frames (160 ms) of gravity, gyro, joints, joint speeds, actions | can memory help in practice (runs on the robot: policy_stand stacks the same frames) |
| z24_or (oracle, 40M) | the floor under each foot: hard?, log stiffness pitch / roll / sink, travel | the most memory could give (sim only) |

Everything else is z23_r1 (the control): z9_a5m's own training settings from its 20M checkpoint, model m4, anchor 2.0
calm-only, mirror loss, rugs (30 % hard, redrawn each episode) softer sideways by difficulty level. The new inputs
start at zero weight (train.py widen), so both runs start as z9_a5m. H8 trains longer (60M) since round 27's z7_hist
(8 frames, 25M) was judged to need a longer run.

- Oracle doesn't beat z23_r1 -> not knowing the floor isn't the limit: memory ruled out; the clock / stance next
  (the half-ellipse feet).
- Oracle helps, H8 doesn't -> memory worth more work (a longer window, longer runs).
- H8 helps -> seed 1 of it and of the control (z23_r1s1) before calling it; then the robot.

Tests (as round 43, m4, gate-free, vx 0.02, 24 s): hard flat; robot's rug; sideways 1/2, 1/6, 1/12; softer rug 1/12
(n 48); sideways 1/6 and 1/12 at n 128 (one standard error ~4 points). z23_r1 at n 128: 45 / 24 %; z9_a5m 41 / 20.

## Code
- mjx_env `obs_rug` (the oracle; `_rug_obs`, 2 x 7 inputs in front, feet swap in the mirror).
- train.py `mirror_map(env)`: the mirror loss now covers history frames and the oracle (each past frame mirrors as
  the current one); the anchor's tilt / gyro / command indices follow the current frame. CPU check: the mirror map of
  an observation equals the observation of the mirrored state exactly (2 frames + oracle, 8 frames, oracle alone).
- scripts/robot44_queue.sh: H8, then the oracle, each with the tests.

## Status
- 12:04 z24_h8 started (60M). Step 0 = z23_r1's step 0 (reward 3613 vs 3631, length 439 vs 437): the zero-weight history
  inputs leave z9_a5m's behaviour unchanged at the start, as intended.
- 13:15 z24_h8 done (60M, 71 min). Tests (m4, gate-free, vx 0.02, 24 s; % up; n 48, one standard error ~7 points):

  | floor | z9_a5m | z23_r1 (control) | z24_h8 (memory) |
  |---|---|---|---|
  | hard flat | 98 | 94 | 98 |
  | robot's rug as before | 96 | 88 | 88 |
  | sideways 1/2 | 85 | 92 | 92 |
  | sideways 1/6 | 40 | 44 | 50 |
  | sideways 1/12 | 23 | 27 | 33 |
  | softer rug, sideways 1/12 | 6 | 2 | 10 |

  n 128 (one standard error ~4 points; a difference needs ~12 to count): sideways 1/6 **52** (z23_r1 45, z9_a5m 41,
  z23_r0 55); sideways 1/12 **26** (z23_r1 24, z9_a5m 20, z23_r0 31). **Memory gains little or nothing**: +7 and +2
  over its control, within noise; falls still come early (tilt past 10 deg at ~2 s) and sideways, most to the right
  (1/6: 13 right, 6 left, 3 forward, 2 back), at the gait phase of a touchdown (u ~0 and ~0.5).
- 13:27 z24_or (the oracle) started (40M).
- 14:16 z24_or done (40M); tests by 14:28:

  | floor | z23_r1 (control) | z24_h8 (memory) | z24_or (oracle) |
  |---|---|---|---|
  | hard flat | 94 | 98 | 94 |
  | robot's rug as before | 88 | 88 | 90 |
  | sideways 1/2 | 92 | 92 | 92 |
  | sideways 1/6 | 44 | 50 | 44 |
  | sideways 1/12 | 27 | 33 | 38 |
  | softer rug, sideways 1/12 | 2 | 10 | 10 |
  | **n 128: sideways 1/6** | **45** | **52** | **47** |
  | **n 128: sideways 1/12** | **24** | **26** | **28** |

  **The oracle is no better than the control**: told exactly how soft the floor is under each foot, the fine-tune
  still falls as often. So not knowing the floor is not what limits these fine-tunes, and memory (which can at best
  infer it) can't be the fix either, as H8 showed. **With one caveat**: every fine-tune since round 39 keeps the anchor
  (2.0, calm-only), which pins the policy to z9_a5m's actions whenever it walks calmly (tilt < 0.1 rad, gyro small).
  The falls start from calm walking (steady, then past 10 deg within a half-cycle), so the anchor may be what stops
  any of them from learning a different way to stand on a soft rug (a slower weight shift, a wider stance).
- **The falls tip outward over the standing foot.** In all three, the sideways falls that start in single support all
  go toward the standing foot's side: right with the left foot up (standing on the right), left with the right foot up
  (sideways 1/6: z9_a5m 11 + 4 of 15; z24_h8 9 + 3; z24_or 10 + 5); about a third start with both feet down. They come
  near the end of single support (gait phase u ~0.9-1.0 and ~0.4-0.5): as the body should move toward the swinging
  foot, the rug under the standing foot's outer edge gives and it rolls out over it. That edge is exactly where the
  half-ellipse feet (hardware/ankle_p1/cad/build_foot_disc.py) add pile.
- **Next (scripts/robot44b_queue.sh): the anchor.** z24_or_na (oracle, anchor 0) and z24_r1_na (control, anchor 0),
  40M each, mirror loss kept. If the free oracle improves and the free control doesn't: floor knowledge matters once
  the policy may change its calm walking (then H8 free). If both improve: the anchor was the limit. If neither: the
  limit is the stance / gait itself, for these fine-tunes; the feet are the next test.
- 14:29 z24_or_na started.
- 15:18 z24_or_na (oracle, no anchor) done; tests by 15:30 (% up / median walked in 24 s; the others walk ~48 cm):

  | floor | z24_or (anchor 2) | z24_or_na (no anchor) |
  |---|---|---|
  | hard flat | 94 / 49 cm | 75 / 7 cm |
  | robot's rug | 90 / 48 | 98 / 4 |
  | sideways 1/6 (n 128) | 47 / 48 | 94 / 4 |
  | sideways 1/12 (n 128) | 28 / 48 | 91 / 4 |
  | softer rug, 1/12 | 10 / 38 | 56 / 4 |

  **Without the anchor it stopped walking**: it stays up on the soft rugs by hardly stepping (a third of the
  touchdowns, 4 cm in 24 s), and on a hard floor it falls forward (8 of 12 falls). In training its reward and episode
  length rose (4500, 590 steps against ~3700, 450): staying in place pays more than walking on these rugs under
  z9_a5m's rewards. So the anchor is what keeps the fine-tunes walking, and "% up" alone can't judge a fine-tune:
  walked distance (or steps) has to be read next to it (the user's goal is 30+ steps).
- z24_r1_na (control, no anchor) stopped after a minute (15:30): it would almost surely stop walking too, and the
  hour is better spent on a middle anchor.
- **Next (scripts/robot44c_queue.sh): anchor 0.5**, a quarter of the usual: free enough to change its calm walking,
  maybe tied enough to keep walking. z24_or_a05 (oracle), z24_r1_a05 (control), z24_h8_a05 (memory), 40M each.
- 15:30 z24_or_a05 started.
- 16:19 z24_or_a05 (oracle, anchor 0.5) done; tests by 16:31. % up / median walked in 24 s:

  | floor | z23_r1 (control, anchor 2) | z24_or (oracle, anchor 2) | **z24_or_a05 (oracle, anchor 0.5)** | z24_or_na (no anchor) |
  |---|---|---|---|---|
  | hard flat | 94 / 48 cm | 94 / 49 | **98 / 41** | 75 / 7 |
  | robot's rug | 88 / 52 | 90 / 48 | **96 / 43** | 98 / 4 |
  | sideways 1/2 | 92 / 51 | 92 / 48 | **98 / 44** | 98 / 3 |
  | sideways 1/6 (n 128) | 45 / 50 | 47 / 48 | **73 / 45** | 94 / 4 |
  | sideways 1/12 (n 128) | 24 / 51 | 28 / 48 | **51 / 45** | 91 / 4 |
  | softer rug, 1/12 (n 48) | 2 / 53 | 10 / 38 | **21 / 41** | 56 / 4 |

  **The first real gain on the sideways-soft rugs**: +26 and +23 points over its anchor-2 twin at n 128 (~5 standard
  errors), still walking (41-45 cm against ~48: a little slower; as many touchdowns on hard floor, 894 vs 867-893),
  and no worse on the hard floor or the robot's rug (98 / 96 %). Its falls are still sideways and early. Open: is it
  the looser anchor alone, or the looser anchor plus knowing the floor? z24_r1_a05 (control, anchor 0.5) answers that;
  z24_h8_a05 (memory, anchor 0.5) is the deployable version.
- 16:31 z24_r1_a05 started.
- 17:20 z24_r1_a05 (control, anchor 0.5) done; tests by 17:31. % up / median walked in 24 s:

  | floor | control, anchor 2 (z23_r1) | control, anchor 0.5 (z24_r1_a05) | oracle, anchor 0.5 (z24_or_a05) |
  |---|---|---|---|
  | hard flat | 94 / 48 cm | 98 / 46 | 98 / 41 |
  | robot's rug | 88 / 52 | 96 / 51 | 96 / 43 |
  | sideways 1/2 | 92 / 51 | 98 / 51 | 98 / 44 |
  | sideways 1/6 (n 128) | 45 / 50 | **59** / 51 | **73** / 45 |
  | sideways 1/12 (n 128) | 24 / 51 | **25** / 52 | **51** / 45 |
  | softer rug, 1/12 (n 48) | 2 / 53 | 4 / 53 | 21 / 41 |

  **Both halves matter.** The looser anchor alone: +14 on sideways 1/6 (~2.5 standard errors), nothing on 1/12, and
  better on the robot's rug (96 vs 88). Knowing the floor on top of it: another +14 on 1/6 and +26 on 1/12 (~5
  standard errors). So floor knowledge does help once the policy may change its calm walking; with the anchor at 2 it
  had no room to use it (z24_or = z23_r1). The oracle policy also walks slower everywhere (41-45 cm against 46-52):
  plausibly shorter or more careful steps where it knows the floor is soft. One seed each (round 43: a one-seed gain
  didn't repeat), but +26 at n 128 is large.
- 17:31 z24_h8_a05 (memory, anchor 0.5) started: does 160 ms of memory recover part of the oracle's gain?
- 18:20 z24_h8_a05 (memory, anchor 0.5) done; tests by 18:33:

  | floor | control, anchor 0.5 (z24_r1_a05) | memory, anchor 0.5 (z24_h8_a05) | oracle, anchor 0.5 (z24_or_a05) |
  |---|---|---|---|
  | hard flat | 98 / 46 cm | 98 / 39 | 98 / 41 |
  | robot's rug | 96 / 51 | 85 / 42 | 96 / 43 |
  | sideways 1/2 | 98 / 51 | 90 / 42 | 98 / 44 |
  | sideways 1/6 (n 128) | 59 / 51 | 58 / 45 | 73 / 45 |
  | sideways 1/12 (n 128) | 25 / 52 | 31 / 46 | 51 / 45 |
  | softer rug, 1/12 (n 48) | 4 / 53 | 12 / 45 | 21 / 41 |

  **8 frames of memory recover little of the oracle's gain** (+6 on 1/12, within noise; -1 on 1/6) and cost on the
  robot's rug (85 vs 96). Its falls are still sideways and outward over the standing foot (1/12: 13 right with the
  left foot up, 8 left with the right foot up).

## Conclusions (GPU work ended 18:33, 6.5 h)
1. **Knowing the floor helps, but only when the policy is free to change how it walks.** With the usual anchor (2.0)
   neither the oracle nor memory beat the control (z24_or 47 / 28, z24_h8 52 / 26 vs z23_r1 45 / 24 at n 128). At
   anchor 0.5 the oracle reaches 73 / 51 against its control's 59 / 25, walking a little slower, no worse on hard
   floor. This is the first fine-tune that clearly does better on the sideways-soft rugs.
2. **The anchor is two-edged.** At 2.0 it pins calm walking to z9_a5m, so nothing learned changes it; at 0 the
   policy stops walking (stays up by standing: 4 cm in 24 s). At 0.5 it walks and adapts. "% up" must be read with
   walked distance (or steps) from now on.
3. **Memory as tried here (8 frames, 160 ms, zero-weight start, 40-60M) doesn't infer the floor.** The oracle shows
   the information is worth a lot; plain history doesn't deliver it in this budget. The standard way to get it
   (RMA, Kumar et al. 2021; humanoid-gym's and many quadruped pipelines' teacher-student): keep the oracle policy as
   the teacher and train a small estimator from history to the floor values (supervised, in sim, where the truth is
   known), then run the teacher on the estimates. We now have the teacher (z24_or_a05).
4. **The falls tip outward over the standing foot** near the end of single support, in every policy: what the
   half-ellipse feet add support against.
5. One seed each; a one-seed gain didn't repeat in round 43.

## For the robot (gate off, vx 0.02, same rug spot, alternating, 6-8 walks each, stop at 40 steps)
1. **z24_r1_a05 against z9_a5m.** The deployable one that gained: anchor 0.5, no history, no oracle; sim 59 / 25 at
   n 128 vs z9_a5m's 41 / 20, 96 % on the robot's rug, 98 % hard floor, walks a normal distance.
   `scripts/pi_sync.sh z24_r1_a05` (needs the Pi on).
2. z24_h8_a05 only if there is time (memory; worse on the robot's rug in sim).
3. The oracle policies can't run on the robot (they need the true floor).

## Next (proposals)
- Seed 1 of z24_or_a05 and z24_r1_a05 (does the gain repeat?).
- Teacher-student: an estimator from history to the floor values feeding z24_or_a05 (the direction change).
- The half-ellipse feet in the sim (they need the rug model's roll stiffness from the foot's shape), and on the robot.

## Robot, 12-03 evening: the half-ellipse soles (A02e) fix the sideways falls on rugs
The robot now wears the A02e soles (hardware/ankle_p1/cad/build_foot_disc.py): the A02 board without its upturned ends,
plus a half ellipse along the whole outer edge (75 mm along the foot, 30 or 40 mm out), with outward spars. Gate off,
vx 0.02, the same home rug as in the morning, policies alternated (z9_a5m and z23_r0 both before and after the others).

**z9_a5m and z23_r0 walk 40+ steps on the rug without falling** (the user: no falls in 10+ walks; the logs hold 7 and 5).
They still veer left sometimes (z9_a5m: heading change +86 to -43 deg per walk, mostly left). Every other policy fell
within its first 3 walks. Steps below are 2 x gait cycles from the log's phase; a walk ends when it falls or is
stopped, and the log alone can't tell which (both end near 24 deg tilt), so falls are the user's report.

| policy | walks | steps per walk (log) | falls |
|---|---|---|---|
| z9_a5m | 7 | 72, 74, 86, 78, 78, 26, 84 | none |
| z23_r0 | 5 | 46, 64, 88, 36, 86 | none |
| z23_r1 | 2 | 18, 44 | fell within 3 walks |
| z22_h | 2 | 22, 32 | fell within 3 walks |
| z21_tc | 2 | 8, 30 | fell within 3 walks |
| z24_r1_a05 | 4 | 8, 26, 10, (didn't start) | fell within 3 walks |

The morning, same rug, old A02 soles: z9_a5m 2-10 steps, z23_r0 6-26, z23_r1 2-16, nearly every walk tipping
sideways (roll 16-25 deg).

What it says:
- The sideways falls were the foot's physical sideways support on pile, which no policy for the 50 mm foot could make
  up. With pile under the whole sole, the new sole's sideways-to-forward tipping stiffness goes from ~1/9 to ~1/3
  (30 mm) or ~1/2 (40 mm), and its outer edge from 25 to 55-65 mm from the ankle line. The rounds 43-44 rugs
  (sideways 1/6-1/12) no longer describe the robot.
- Lopsided as it is (0/7 against 3/3 falls: Fisher p ~0.01), the ranking is clear: the two policies closest to z9_a5m
  (z9_a5m itself; z23_r0, anchor 2 on a rug as soft sideways as forward, no bumps) walk, every policy changed further
  (sideways-soft rugs, bumps and tilt, anchor 0.5) falls. Their calm gaits are the same as z9_a5m's (stance, step
  size, knee bend, lean within ~1 deg; the anchor pins them), so what differs is how they react when disturbed.
  On the old soles their reactions didn't help either: whatever the sim taught them beyond z9_a5m fits the sim's
  floors, not the real rug.
- Next: the A02e soles in the sim. If the sim then puts z9_a5m and z23_r0 well ahead of the others, as the robot does,
  it can be trusted for the next round; if not, the gap is in how learned reactions transfer.
