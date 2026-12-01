# Round 39: walking that holds 10+ steps when things are slightly off (2026-12-01 night)

## The robot, 11-30 23:45 to 12-01 00:53 (42 logs, gate off, vx 0.02; scripts/robot38/*.py, scripts/robot39/*.py)
Operator: the robot makes the right steps but falls whenever a step doesn't land square. z17 is hard on the left step
and leans left; z9 tilts forward a bit. Good trials walk 10+ steps, others fall after 3.

**Walks:**

| policy | steps before each fall |
|---|---|
| z9_a5m | 1, 3, 5, 7, 9, 22, 28 |
| z9_as5 | 4, 9, 9 |
| z17_wp | 4, 4, 4, 5, 6, 17, 23 |
| z17_wk | 5, 5, 5, 15 |
| z17_w1 | 1, 1, 4, 4 |

- **Fall directions:** about 20 of the ~30 walking falls go left, about 6 forward (mostly z9) and 3 right.
- **When the short falls come:** ten end at 4.2-4.6 steps after the start, almost all to the left.

**Every landing, from forward kinematics (scripts/robot39/landing.py, land_stats.py):**
- Each landing is computed from the joint angles and the IMU, assuming a flat floor.
- 368 landings, 259 of them normal.
- **The last landing before a left fall (16), against a normal left landing:**
  - body already leaning 8.0° left, against 4.7°;
  - the foot lands level with the other one instead of 12 mm ahead (a short step), and no wider (137 against 134 mm);
  - the centre of mass ends up 51 mm inside the foot, against 63 mm;
  - the sole lands slightly outer-edge-down (+1.4° against -0.1°).
  - So the body is already falling when the foot arrives, and the step doesn't widen to catch it.
- **The last landing before a forward fall (9, right foot):** the body is already pitched 14° forward, against 6.5°.
- **Every walk, falls or not:**
  - The centre of mass sits 63 mm inside the left foot at left landings and 82 mm inside the right foot at right
    landings: a lean to the left of about 1.5°.
  - Right steps land 34 mm ahead of the left foot, left steps 12 mm ahead of the right one.
- **Standing (stance_check.py, every day since 11-20):**
  - Roll is +0.4 to +1.1° and the centre of mass 2-8 mm left of the feet's midpoint.
  - The joint angles put the two soles 3.5-5° apart in roll, although both are flat on the floor: the legs give under
    load or have small zero errors.
  - This hasn't changed since 11-20, so it isn't the P04 repair.

## Training (scripts/robot39_queue.sh)
In the sim, z9_a5m at vx 0.02 for 24 s, gate off, stays up 94 % of the time. With 50 % of the steps getting a small
hip-target error it stays up 81 %, and with small hidden offsets 83 %: one slightly-off step and it falls.

**Recipe (RB), fine-tunes of z9_a5m and z17_wp:**
- **Per-step errors:** 30 % of the steps get an unseen hip roll / pitch target error (1.4 / 2.0° std) for that step.
- **Hidden offsets:** zero errors on hip roll and ankle roll (common ±1.4° plus per joint ±1.4°); the mass up to 12 mm
  sideways and 0-12 mm forward; one side's give 0.7-1.4×.
- **Calm anchor (`--anchor-calm`, new in scripts/train.py):** the anchor holds the start policy's actions only while
  the body is calm. It fades past a tilt of ~6° or roll / pitch rates above ~0.6 rad/s, so in a lean the policy is free
  to learn its own response, and normal walking stays the start policy's.

**Tests (gate-free, vx 0.02, 24 s ≈ 20 steps, 48 sim robots):**
- nominal at 0.02 and 0.03 (confidence, pace);
- step errors 0.5 / 1.1 / 1.7°;
- offsets;
- robot-like: offsets + 30 % step errors + a firm uneven rug;
- soft rug.

**Phase 1:**

| run | from | change |
|---|---|---|
| z19_a | z9_a5m | RB, calm anchor |
| z19_c | z17_wp | RB + mild rugs, calm anchor |
| z19_b | z9_a5m | RB, plain anchor (the control for the calm anchor) |
| z19_d | z9_a5m | RB, calm anchor, forward lean held down (`tilt_lim_fwd 1.0`, as z16_f) |

### 02:05: the anchor was nearly off (also in rounds 29-38)
z19_a's training logged an average anchor weight of 0.005. The calm gate keeps ~69 % of the sim's normal walking samples,
so that isn't the cause. The cause is the anchor's "not while turning" cut-off: it was off whenever |wz input| > 0.02,
and in the walkers' training (heading_cmd, cmd_wz ±0.2) the wz input is the heading correction (p50 0.15). So the
anchor held only ~1 % of the walking samples in every walker fine-tune since round 29. That may be why round 37's
fine-tunes drifted toward shuffling.
- `--anchor-wz` (scripts/train.py) now sets the cut-off; 0 = none, for the walkers.
- z19_a finishes as the effectively anchor-free run.
- The rest (scripts/robot39_queue2.sh) use a working anchor at 1.0:

| run | from | change |
|---|---|---|
| z19_e | z9_a5m | RB, calm anchor (the main run) |
| z19_c | z17_wp | RB + mild rugs, calm anchor |
| z19_b | z9_a5m | RB, plain anchor |
| z19_d | z9_a5m | RB, calm anchor, `tilt_lim_fwd 1.0` |

## Results (results/robot39/walk_*.txt; % up after 24 s, cm walked by those up)
| run | nominal 0.02 | nominal 0.03 | step errors | offsets | robot-like | soft rug |
|---|---|---|---|---|---|---|
| z9_a5m (its own model, m2) | 94 / 42 | 94 / 47 | 73 / 41 | 85 / 40 | 17 / 45 | 50 / 55 |
| z17_wp | 100 / 46 | 98 / 49 | 77 / 46 | 90 / 45 | 52 / 44 | 92 / 49 |
| z19_a (z9_a5m, RB, anchor effectively off) | 100 / 34 | 100 / 36 | 81 / 33 | 94 / 36 | 62 / 38 | 85 / 40 |
| z19_e (z9_a5m, RB, calm anchor 1.0 that works) | 96 / 40 | 98 / 41 | 77 / 39 | 88 / 41 | 58 / 48 | 88 / 47 |
| z19_c (z17_wp, RB + mild rugs, calm anchor) | 98 / 36 | 90 / 42 | 71 / 34 | 92 / 37 | 60 / 37 | 56 / 41 |
| z19_b (z9_a5m, RB, plain anchor 1.0) | 96 / 40 | 98 / 41 | 81 / 38 | 92 / 42 | 54 / 44 | 85 / 50 |
| **z19_d** (z9_a5m, RB, calm anchor, tilt_lim_fwd 1.0) | 96 / 42 | 98 / 43 | 73 / 41 | 92 / 44 | **67** / 51 | **96** / 55 |
| z9_a5m on m4 (the fair baseline) | 98 / 44 | 96 / 45 | 85 / 44 | 90 / 41 | 62 / 49 | 96 / 48 |
| z19_f (z9_a5m, RB, FWD, calm anchor 2.0) | 100 / 45 | 100 / 45 | 83 / 43 | 90 / 47 | 67 / 55 | 92 / 54 |
| z19_k (z9_a5m on m4, FWD only: the control) | 96 / 49 | 94 / 48 | 71 / 48 | 92 / 46 | 62 / 54 | 94 / 54 |
| z19_i (z9_a5m, harder RB2 + uneven floors, FWD, 30M) | 92 / 39 | 94 / 42 | 71 / 38 | 83 / 42 | 60 / 46 | 75 / 47 |
| z19_m (z17_wp, mild RB + its rugs, FWD, calm anchor 2.0) | 98 / 49 | 98 / 54 | 60 / 46 | 85 / 52 | 58 / 53 | 81 / 58 |
| z19_f2 (z19_f + 20M) | 96 / 43 | 98 / 45 | 79 / 42 | 98 / 46 | 65 / 52 | 90 / 56 |
| z19_s (z9_as5, z19_f's recipe) | 96 / 42 | 100 / 43 | 81 / 43 | 92 / 42 | 58 / 48 | 88 / 51 |
| z19_n (z17_wp, mild RB on hard floors, FWD, calm anchor 2.0) | 100 / 41 | 100 / 42 | 69 / 41 | 94 / 44 | 60 / 46 | 88 / 49 |

- **The robot-like test** (offsets + 30 % step errors + firm uneven rug) is hard enough to separate the runs: 17 % for
  z9_a5m.
- **z19_a got steadier by getting slower.** Without a working anchor it reaches 62 % in the robot-like test, but
  it walks 20 % less far (34 against 42-46 cm): the drift toward shuffling seen in round 37. Not a candidate on its own.
- **z19_e: with a working anchor nearly the same gain, keeping more of the stride.** The anchor held on 19 % of
  the training samples (z19_a: 0.5 %). Robot-like 58 % (z19_a 62 %, z9_a5m 17 %), soft rug 88 %. At 0.02 it walks
  40 cm (z9_a5m 42, z19_a 34), but at 0.03 only 41 against 47.
- **z19_c (z17 family) lost more than it gained.** Robot-like 60 % (z17_wp 52 %), but it walks 21 % less far (36
  against 46 cm) and the soft rug fell from 92 to 56 %. Not a candidate.
- **z19_b (plain anchor) is about the same as z19_e (calm anchor).** The differences are within the noise of 48
  robots (±7 points).
- **Phase 2 (scripts/robot39b_queue.sh), after z19_d:**
  - z9_a5m on m4 first: the fair baseline;
  - z19_f: z9_a5m, RB, calm anchor 2.0, to keep more of the stride;
  - z19_g: z17_wp, gentler (errors on 20 % of the steps), calm anchor 2.0;
  - z19_h: z9_a5m, RB + mild rugs;
  - z19_e2: z19_e + 15M with larger errors.
- **z19_d is the best of phase 1.** Holding the forward lean down (as for z16_f) gives 67 % in the robot-like test,
  96 % on the soft rug, and keeps the stride (42 / 43 cm).
  - Phase 2 was rewritten before it trained anything (scripts/robot39c_queue.sh): every run also holds the forward
    lean down. z19_f, z19_g, z19_h as planned, z19_d2 (z19_d + 15M with larger errors) instead of z19_e2, and z19_s
    (z9_as5 with z19_d's recipe).
- **Done in phase 2:** z9_a5m on m4 (`model="hw_ank3_b150_m4_10dof"`), the shell-less model the fine-tunes train on,
  for a fair baseline.

### 04:49: the fair baseline undoes most of phase 1's gain
- **z9_a5m on m4** (the shell-less model the fine-tunes train on) already reaches 62 % in the robot-like test and 96 %
  on the soft rug. Its m2 numbers (17 / 50 %) were the model, not the policy.
- **Against it**, z19_d (67 / 96 %) is within the noise of 48 robots. Every phase-1 run, z19_d included, walks a little
  less far and does no better with step errors (73-81 against 85 %).
- **The mild imperfections were too easy to teach much.** Training episodes: z9_a5m 490 steps, the z19 runs 450-540.
- **Phase 2 reorganized (scripts/robot39d_queue.sh; z19_g, z19_h, z19_s dropped):**
  - 128-robot retests of the two discriminating tests (robot-like, step errors) for z9_a5m on m4, z17_wp, z19_d,
    z19_e and z19_f;
  - z19_k: control, z9_a5m adapted to m4 with the forward-lean term only;
  - z19_i: z9_a5m with harder imperfections (RB2: errors on half the steps at 2.0 / 2.9°, offsets ±2°, the mass ±15 mm
    sideways, slightly uneven hard floors) + FWD, 30M;
  - z19_j: the same from z17_wp, 30M;
  - z19_d2: z19_d + 15M with larger errors.

### 128-robot retests (results/robot39/walkp_*.txt; robot-like / step errors, % up)

| run | robot-like | step errors |
|---|---|---|
| z9_a5m on m4 | 56 | 85 |
| z17_wp | 47 | 77 |
| z19_d | 62 | 83 |
| z19_e | 55 | 78 |
| z19_f | 60 | 83 |
| z19_k (FWD only) | 61 | 70 |
| z19_i (harder) | 62 | 73 |
| z19_m (z17 family) | 59 | 66 |
| z19_f2 | 59 | 79 |
| z19_s | 60 | 79 |
| z19_n (z17 family) | 58 | 70 |

The standard error is about ±4.4 points for each run, about ±6 for the difference.

- **The FWD runs (z19_d, z19_f) are the only ones ahead of z9_a5m**, by 4-6 points: suggestive, within about one
  standard error. z19_e (no FWD) is level with it, and z17_wp is behind both in the sim.
- **z19_f keeps all of z9_a5m's stride** (45 cm at both speeds) with the stronger anchor, at 67 % robot-like in the
  48-robot test.
- **z19_k (the control, FWD only) gets the same robot-like gain** (61 %) and a longer stride (48 cm), but loses
  robustness to step errors (70 against 85 %). So:
  - holding the forward lean down is what helps in the robot-like test;
  - the imperfection training (RB) is what keeps the step-error robustness while the policy changes.
  - z19_d / z19_f have both (60-62 / 83 %).
- **z19_i: harder imperfections hurt.** It lost normal walking (92 %, 39 cm), the soft rug (75 %) and the step errors
  (73 %), for no gain in the robot-like test (62 %).
- **06:50, z19_j stopped at its start** (the same recipe from z17_wp). The final queue, scripts/robot39e_queue.sh,
  uses z19_f's mild recipe:
  - z19_m: z17_wp with z19_f's recipe (+ its mild rugs);
  - z19_f2: z19_f + 20M;
  - z19_s: z9_as5 with z19_f's recipe.
- **z19_m, the z17 family's candidate: mixed.**
  - Against z17_wp: robot-like 59 % against 47 % (n 128, a clear gain) and a longer stride (49 / 54 cm against
    46 / 49).
  - It loses on step errors (66 against 77 %) and on the soft rug (81 against 92 %).
- **z19_f2 (20M more) is no better than z19_f** (59 / 79 against 60 / 83 %): the recipe has plateaued.
- **Last run (scripts/robot39f_queue.sh):** z19_n, z17_wp with z19_f's recipe on hard floors only.
- **z19_s (z9_as5 with z19_f's recipe) lands where z19_f does** (60 / 79 %, 42 / 43 cm).
- **z19_n (z17_wp on hard floors):** 58 / 70 % (z17_wp 47 / 77), soft rug 88 %, but a shorter stride (41 / 42 cm against
  z17_wp's 46 / 49).

## Conclusions (GPU done 09:06)
1. **Most of the apparent gain was the model.**
   - On the shell-less model (m4), z9_a5m already reaches 56 % in the robot-like test (n 128).
   - Against that, the best fine-tunes gain 4-6 points (z19_d 62 %, z19_f 60 %), about one standard error.
   - The z17 family gains more (z17_wp 47 % → z19_m 59 %, z19_n 58 %).
2. **What helps is holding the forward lean down** (`tilt_lim_fwd 1.0`). That matches the operator's "z9 tilts forward".
   - z19_k (FWD only) gets the same robot-like gain but loses step-error robustness (70 against 85 %).
   - The mild imperfection training is what keeps that robustness.
3. **Harder imperfections (z19_i) and longer training (z19_f2) didn't help.** Harder only cost normal walking.
4. **The anchor's turning cut-off had switched it off in walker fine-tunes since round 29.** It's fixed with
   `--anchor-wz 0`. With it working and at 2.0, the fine-tunes keep the start policy's stride (z19_f: 45 cm, as
   z9_a5m on m4).
5. **The sim may still miss what tips the robot.** The robot falls before 20 steps in about half its walks. The sim's
   robot-like test needs offsets, step errors and an uneven rug together to reach that rate.

**Candidates for the robot (gate off, vx 0.02):**

| family | run | why |
|---|---|---|
| z9 | **z19_f** | best balance: 60 / 83 % (n 128), full stride, soft rug 92 % |
| z9 | z19_d | 62 / 83 %, soft rug 96 %, slightly shorter stride |
| z9 | z19_k | forward-lean hold only: does that alone help on the robot? |
| z17 | **z19_m** | 59 / 66 %, the longest stride (49 / 54 cm), the most confident; weaker on step errors / soft rug |
| z17 | z19_n | 58 / 70 %, soft rug 88 %, a shorter stride |

The references are z9_a5m and z17_wp.

**Suggested test:** alternate z9_a5m and z19_f on the same spot, about 5 walks each, counting the steps to a fall. Then
z17_wp against z19_m.
