# Round 41: terrain variety, gate-free (2026-12-02 night, 8 h of GPU)

## Why
- **The idea (the user's PhD friend):** the robot falls whenever reality differs a little from the one floor the sim was
  tuned to (the user's rug). A policy that walks on many terrains should transfer better than one that walks very well
  on one.
- **Common practice agrees:**
  - legged_gym's terrain curriculum: slopes, rough slopes, stairs and obstacles, at 10 difficulty levels; each robot is
    promoted when it walks well and demoted when it falls;
  - wide friction randomization, e.g. 0.2-1.7 (CTS);
  - small low-cost humanoids train on rough, boxed, sloped and uneven terrain.
- **The settle gate:** the robot runs gate-off, but z9_a5m and every fine-tune since trained with it. The gate holds the
  clock in exactly the states that fell on the robot: lift-off while the body leans toward the swing foot. So everything
  this round trains gate-free.

## What's new
### Phase A (existing floor model, wider ranges)
TERRA, in scripts/robot41b_queue.sh:
- friction 0.3-1.5;
- 30 % hard floors, else rugs from much stiffer to softer than the robot's;
- on 80 % of episodes, each landing spot up to ±5 mm higher or lower and tilted up to ±3°.

### Phase B (slender_biped/terrain.py; mjx_env bump_* / terr_*)
- **Pebbles and ridges.** Each foot gets a pebble (a 3 × 3 cm box) and a ridge (a 2 cm-radius capsule lying flat: a cable,
  a rug's fold). Both are world-fixed. At each of that foot's lift-offs one of them, with probability bump_prob, is moved
  to near where the foot lands next: -3 to +11 cm ahead and ±3 cm sideways, at any yaw. Its top stands up to bump_h
  above the floor. Each collides only with its own foot's soles. Standing on one counts as foot contact.
- **Why not a true heightfield:** MJX does collide boxes with a heightfield, but it tests each sole box against every cell
  under it (~300 prisms per box at 1 cm cells, every substep): far too slow.
- **Difficulty levels (terr_levels):** each env has a level kept across its episodes. The per-landing unevenness (rug
  height and tilt, pebble probability and height) scales with level / 9. A level goes up after 12 s without a fall and
  down at a fall. 25 % of envs stay at level 0 (flat and even), so normal walking stays in the mix. Levels start at 0-3.
- **Tested on the CPU:** z9_a5m with a pebble under every landing at full height keeps 1 robot of 4 up. Through brax's
  training wrappers, levels go up after the set time and down at a fall.

### Runs (gate-free; scripts/robot41_queue.sh, robot41b_queue.sh)

| run | from | recipe |
|---|---|---|
| z21_g0 | z9_a5m | control: z19_f's recipe (RB + forward-lean hold), flat floors, anchor 2.0 |
| z21_ta | z9_a5m | + TERRA, anchor 2.0 |
| z21_tc | z9_a5m | + TERRA + pebbles + levels, anchor 1.0, 30M |
| z21_s1 | scratch | 40M with the imitation terms, flat floors, gentler penalties (scuff -20, slip -50, no land_v / late_shift) |
| z21_s2 | z21_s1 | 40M: the full recipe + TERRA + pebbles + levels, no anchor |
| z21_tb | z9_a5m | as z21_ta, anchor 0.5 |

### The mixed-terrain test (results/robot41/terr_*.txt)
Gate-free, vx 0.02, 24 s:

| test | n |
|---|---|
| hard flat | 48 |
| the robot's soft rug | 48 |
| robot-like | 128 |
| hard uneven (±6 mm, ±3.4° per landing) | 128 |
| slippery (friction 0.35) | 128 |
| step errors | 128 |
| pebbles / ridges under half the landings, up to 6 mm | 128 |

The score is the mean over the tests.

## Results
Mixed-terrain test, % still up after 24 s:

| run | flat | rug | robot-like | uneven ±6 mm | slippery | step err | pebbles | mean |
|---|---|---|---|---|---|---|---|---|
| z9_a5m | 98 | 96 | 58 | 30 | 100 | 85 | 63 | 75.7 |
| z21_g0 (gate-free control) | 94 | 96 | 53 | 24 | 100 | 77 | 55 | 71.3 |
| z21_ta (TERRA, no levels) | 46 | 35 | 59 | 23 | 61 | 34 | 16 | 39.1 |
| **z21_tc** (TERRA2 + pebbles + levels, 30M) | 94 | 90 | **77** | **89** | 95 | 77 | **94** | **88.0** |
| z21_td (z21_tc + 20M) | 92 | 85 | 77 | 88 | 97 | 71 | 94 | 86.3 |
| z21_te (z21_tc's recipe, seed 1) | 92 | 83 | 79 | 93 | 95 | 73 | 92 | 86.7 |

- **Training gate-free alone doesn't help the gate-free tests.** z21_g0 is a little worse than z9_a5m everywhere: 5-8
  points, each about one standard error.
- **Uneven landings are the hardest test:** 24-30 % at ±6 mm and ±3.4° per landing, on hard floors. A slippery floor
  (friction 0.35) is no problem at this speed.
- **z21_ta (TERRA everywhere, no levels) broke normal walking.**
  - It stays up on hard flat ground only 46 % of the time, and on the robot's rug 35 %.
  - Its feet scuff: swing clearance p10 is 0 mm, against z9_a5m's 19.
  - TERRA put every env on the softest rugs, the lowest friction and full unevenness at once. z9_a5m's episodes in it
    lasted 290 steps against 470 on flat, so the policy learned from falling more than from walking. This is the
    failure legged_gym's levels prevent.
- **The fix, from 02:35.** z21_tc was stopped at its start and restarted with:
  - TERRA2: friction 0.4-1.3, rugs no softer than the robot's, 40 % hard floors;
  - the per-landing unevenness and the pebbles scaled by the level;
  - anchor 2.0.

  z21_tb (TERRA, anchor 0.5) is dropped, and z21_s2 also uses TERRA2.
- **z21_tc (TERRA2 + pebbles + levels, from z9_a5m) is the first big gain: mean 88 % against 76.**
  - Robot-like (a firm uneven rug, hidden offsets and step errors; not the training mix): 77 against 58 %.
  - Hard uneven landings: 89 against 30 %. Pebbles: 94 against 63 %.
  - It loses a little: hard flat 94 against 98 %, the robot's rug 90 against 96, step errors 77 against 85.
  - It keeps z9_a5m's stride (45.5 cm on flat). Its swing clearance p10 is 10.6 mm against z9_a5m's 19, lower but not
    scuffing as z21_ta did.
  - Training ran at ~7,200 steps/s against ~20,000 on flat floors: the 36 pebble contact slots.
- **Next (scripts/robot41c_queue.sh):**
  - z21_td: z21_tc + 20M on the same recipe;
  - the scratch stage 2 shortened to 30M.
- **z21_s1 (scratch, 40M) never learned to walk.** Its episodes grew only from 84 to 144 steps. The lineage's root,
  a3s_b150, walked by 10M (943 steps), but it trained in a much gentler env. Tonight's has the full servo model, the
  hidden joint give, latency and start / stop commands, and a random policy falls within 1.7 s. z21_s2 on top would have
  been wasted.
- **From 05:20 (scripts/robot41d_queue.sh):**
  - z21_td: z21_tc + 20M, the top priority;
  - z21_s1b: scratch in a gentler env (no hidden joint give, always walking), 40M;
  - z21_s2b: the terrain recipe on z21_s1b, 20M, only if z21_s1b's episodes pass 600 steps.
- **z21_td (z21_tc + 20M more) is no better:** mean 86.3. It loses a little on the rug and on step errors. More
  training on the same mix doesn't help, as in rounds 39-40.
- **z21_s1b (gentler scratch) is no better than z21_s1:** 86 steps at 10M, against 95. Stopped at 06:57.
- **Scratch doesn't work in this env.** A random policy falls within ~1.7 s here, against ~7.7 s in a3s_b150's env, so
  PPO rarely sees a step. A scratch policy would first need a stage that's far gentler than the robot model: stiff
  ideal servos, no latency, an assisted pelvis. That's more than one night.
- **From 06:57 (scripts/robot41e_queue.sh):** z21_te, z21_tc's recipe from z9_a5m at seed 1, 30M, to confirm the main
  result.

## Conclusions (GPU work ended 08:48)
- **Terrain variety with difficulty levels works in the sim, and it replicates.**
  - z21_tc's recipe gives means of 88.0 and 86.7 at two seeds, against z9_a5m's 75.7 and the gate-free control's 71.3.
  - The gains: robot-like 77-79 against 58 %; hard uneven landings 89-93 against 30 %; pebbles 92-94 against 63 %.
  - The cost: 4-6 points on hard flat ground, 6-13 on the robot's rug, 8-12 on step errors.
  - Both seeds keep z9_a5m's stride (46 cm).
- **The difficulty levels are essential.** The same idea without them (z21_ta) broke normal walking (mean 39 %).
- **Gate-free training alone doesn't help the sim tests** (z21_g0). It is still the right match for the robot, which runs
  gate-off.
- **More training on the same mix doesn't add** (z21_td).
- **Scratch didn't learn to walk** in this env in 40M steps (z21_s1, z21_s1b). It needs a much gentler first stage.
- **Caveat:** the uneven and pebble tests are close to what z21_tc trained on. The robot-like test isn't: there the gain
  is 19-21 points, ~3 standard errors. As always, the robot decides.

**For the robot (gate off, vx 0.02, the same spot):** z21_tc against z9_a5m, ~5 walks each, steps to a fall. Then
z21_te (the other seed) if z21_tc does well. Sync: `scripts/pi_sync.sh z21_tc z21_te`.

## Robot, 2026-12-02 late morning (gate off, vx 0.02, 3 walks each per location; steps to a fall)

| | z9_a5m | z21_tc | z21_te |
|---|---|---|---|
| location 1: very soft rug, harder after 4-5 steps | 10, 28, 9 | 4, 3, 4 (logs: 5 short falls, all 4-5 steps) | 3, 4, 37 |
| location 2: hard rug | 9, 14, 11 | 23, 26, 3 | 25, 19, 4 |

- **z21's short falls are one failure:** a side-to-side sway that grows from the 2nd step (roll ±8-9°) and tips it
  sideways at step 3-5. z9_a5m sways ±5-7° in those steps and never fell before step 9. When z21 gets past step 5 it
  sways less than z9_a5m and walks about twice as far (19-37 steps against 9-14).
- No sideways lean bias: mean roll while walking within ±1.4° for every walk.
- **The very soft rug is outside z21's training.** TERRA2's softest rug is k_rot 2.5 / k_z 2000, the sim's "robot's rug",
  and z21_tc was already 6 points worse than z9_a5m there. The sim reproduces it on softer rugs (results/robot42/soft_*.txt):

  | rug | z9_a5m | z21_tc | z21_te |
  |---|---|---|---|
  | k_rot 1.5, k_z 1500 | 69 % | 38 % | 33 % |
  | k_rot 1.0, k_z 1000 | 25 % | 10 % | 10 % |

  z21_tc's swing clearance p10 drops to 5 mm on the softer rug (z9_a5m 14).
